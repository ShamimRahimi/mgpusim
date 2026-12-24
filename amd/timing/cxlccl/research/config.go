// Package research provides an architecture-level, event-driven CXL-CCL
// experiment on MGPUSim's pinned Akita API. It reuses the existing collective
// placement and sparse-storage models. It does not simulate H100 instructions.
package research

import (
	"fmt"
	"math"

	bench "github.com/sarchlab/mgpusim/v5/amd/benchmarks/cxlccl"
)

// Config uses byte sizes, bytes/second, and integer nanoseconds. Eager is the
// paper-style baseline; bounded_eager uses the same staging budget as lookahead.
// Demand is a diagnostic policy and must not be labeled the original baseline.
// Tiering selects how received chunks use HBM: stage always copies to HBM,
// direct never allocates HBM, reuse copies low-reuse chunks directly and stages
// high-reuse chunks, promote starts direct then promotes to HBM after
// PromotionThreshold accesses, and oracle uses known reuse to serve one-shot
// chunks directly and stage the rest. ReuseCount is the number of compute
// accesses to each received chunk in this model; it is not a hardware measurement.
type Config struct {
	Workload              string   `json:"workload"`
	Policy                string   `json:"policy"`
	Tiering               string   `json:"tiering"`
	Reduction             string   `json:"reduction"`
	ReuseCount            int      `json:"reuse_count"`
	ReuseCounts           []int    `json:"reuse_counts,omitempty"`
	PromotionThreshold    int      `json:"promotion_threshold"`
	HBMBytes              uint64   `json:"hbm_bytes"`
	DirectLatencyNS       uint64   `json:"direct_latency_ns"`
	MessageBytes          uint64   `json:"message_bytes"`
	Ranks                 int      `json:"ranks"`
	Devices               int      `json:"devices"`
	DeviceBytes           uint64   `json:"device_bytes"`
	DoorbellBytes         uint64   `json:"doorbell_bytes"`
	BlockBytes            uint64   `json:"block_bytes"`
	ChunkCount            uint64   `json:"chunk_count"`
	ChunkBytes            uint64   `json:"chunk_bytes"`
	ReadBPS               float64  `json:"read_bps"`
	WriteBPS              float64  `json:"write_bps"`
	DeviceAggregateBPS    float64  `json:"device_aggregate_bps"`
	SwitchBPS             float64  `json:"switch_bps"`
	GPUReadBPS            float64  `json:"gpu_read_bps"`
	GPUWriteBPS           float64  `json:"gpu_write_bps"`
	DMAStartupNS          uint64   `json:"dma_startup_ns"`
	AccessLatencyNS       uint64   `json:"access_latency_ns"`
	DoorbellFlushNS       uint64   `json:"doorbell_flush_ns"`
	DoorbellRefreshNS     uint64   `json:"doorbell_refresh_ns"`
	PollNS                uint64   `json:"poll_ns"`
	ComputeNS             uint64   `json:"compute_ns"`
	ProducerDelayNS       []uint64 `json:"producer_delay_ns"`
	DMAChannels           int      `json:"dma_channels"`
	PrefetchDistance      int      `json:"prefetch_distance"`
	MaxInflightPrefetches int      `json:"max_inflight_prefetches"`
	StagingSlots          int      `json:"staging_slots"`
	StagingBytes          uint64   `json:"staging_bytes"`
	Iterations            int      `json:"iterations"`
	Functional            bool     `json:"functional"`
	MaxEvents             int      `json:"max_events"`
}

// DefaultConfig returns explicit illustrative assumptions, not hardware presets.
func DefaultConfig() Config {
	return Config{Workload: "allgather", Policy: "eager", Tiering: "stage", Reduction: "staged",
		ReuseCount:         1,
		PromotionThreshold: 1, HBMBytes: 1 << 40, DirectLatencyNS: 100,
		MessageBytes: 65536, Ranks: 3,
		Devices: 6, DeviceBytes: 1 << 30, DoorbellBytes: 65536, BlockBytes: 16384, ChunkCount: 8,
		ReadBPS: 20e9, WriteBPS: 20e9, DeviceAggregateBPS: 30e9, SwitchBPS: 80e9,
		GPUReadBPS: 20e9, GPUWriteBPS: 20e9, DMAStartupNS: 500, DoorbellFlushNS: 100,
		DoorbellRefreshNS: 100, AccessLatencyNS: 100, PollNS: 100, ComputeNS: 1000, DMAChannels: 1,
		PrefetchDistance: 1, MaxInflightPrefetches: 2, StagingSlots: 4, StagingBytes: 65536,
		Iterations: 1, Functional: true, MaxEvents: 1000000}
}

// reuseFor returns the modeled compute accesses for one logical chunk. A trace
// profile overrides the scalar reuse count when supplied.
func (c Config) reuseFor(index uint64) int {
	if len(c.ReuseCounts) != 0 {
		return c.ReuseCounts[index]
	}
	return c.ReuseCount
}

func (c Config) directForReuse(reuse int) bool {
	return c.Tiering == "direct" || c.Tiering == "promote" ||
		(c.Tiering == "reuse" && reuse <= c.PromotionThreshold) ||
		(c.Tiering == "oracle" && reuse == 1)
}

func (c Config) validate() (bench.Layout, bench.ChunkPlan, error) {
	if err := c.validateWorkload(); err != nil {
		return bench.Layout{}, bench.ChunkPlan{}, err
	}
	if err := c.validateReduction(); err != nil {
		return bench.Layout{}, bench.ChunkPlan{}, err
	}
	if err := c.validateTiming(); err != nil {
		return bench.Layout{}, bench.ChunkPlan{}, err
	}
	if c.MessageBytes > 1<<40 || c.Devices > 4096 ||
		c.BlockBytes == 0 || c.MessageBytes/c.BlockBytes > 100000 {
		return bench.Layout{}, bench.ChunkPlan{}, fmt.Errorf("device or fragment limit exceeded")
	}
	allocationRanks := c.Ranks
	if c.Workload == "producer_consumer" {
		allocationRanks = 1
	}
	layout, err := bench.NewLayout(bench.Config{DeviceCount: c.Devices, RankCount: allocationRanks,
		DeviceBytes: c.DeviceBytes, DoorbellBytes: c.DoorbellBytes, DoorbellEntryBytes: 1, BlockBytes: c.BlockBytes})
	if err != nil {
		return layout, bench.ChunkPlan{}, err
	}
	plan, err := bench.NewChunkPlan(bench.ChunkConfig{
		MessageBytes: c.MessageBytes, ChunkCount: c.ChunkCount, ChunkBytes: c.ChunkBytes})
	if err != nil {
		return layout, plan, err
	}
	if len(c.ReuseCounts) != 0 {
		if uint64(len(c.ReuseCounts)) != plan.Count() {
			return layout, plan, fmt.Errorf("reuse profile has %d entries for %d chunks",
				len(c.ReuseCounts), plan.Count())
		}
		for _, reuse := range c.ReuseCounts {
			if reuse < 1 {
				return layout, plan, fmt.Errorf("reuse profile entries must be positive")
			}
		}
	}
	if plan.Count() > 100000/uint64(c.Ranks*c.Ranks) ||
		(c.MessageBytes/c.BlockBytes+plan.Count()+1) > 1000000/uint64(c.Ranks*c.Ranks) {
		return layout, plan, fmt.Errorf("experiment exceeds 100000 task bound")
	}
	if c.Functional && (c.MessageBytes > 64<<20 || c.MessageBytes > (256<<20)/uint64(c.Ranks*c.Ranks)) {
		return layout, plan, fmt.Errorf("functional payload bound exceeded; use functional=false for timing-only sweeps")
	}
	first, _ := plan.Chunk(0)
	if c.Policy != "eager" && c.Tiering != "direct" && c.StagingBytes < first.Size {
		return layout, plan, fmt.Errorf("staging bytes cannot hold largest chunk")
	}
	if _, err = layout.RankChunk(allocationRanks-1, first); err != nil {
		return layout, plan, err
	}
	last, _ := plan.Chunk(plan.Count() - 1)
	if _, err = layout.RankChunk(allocationRanks-1, last); err != nil {
		return layout, plan, err
	}
	return layout, plan, nil
}

func (c Config) validateTiming() error {
	for _, rate := range []float64{c.ReadBPS, c.WriteBPS, c.SwitchBPS, c.GPUReadBPS, c.GPUWriteBPS} {
		if rate <= 0 || math.IsNaN(rate) || math.IsInf(rate, 0) {
			return fmt.Errorf("bandwidth must be finite and positive")
		}
	}
	if c.DeviceAggregateBPS < 0 || math.IsNaN(c.DeviceAggregateBPS) || math.IsInf(c.DeviceAggregateBPS, 0) {
		return fmt.Errorf("invalid aggregate bandwidth")
	}
	// Leave room for repeated service events in Akita's uint64 picosecond clock.
	delays := []uint64{c.DMAStartupNS, c.AccessLatencyNS, c.DirectLatencyNS, c.DoorbellFlushNS,
		c.DoorbellRefreshNS, c.PollNS, c.ComputeNS}
	for _, delay := range append(delays, c.ProducerDelayNS...) {
		if delay > 1e12 {
			return fmt.Errorf("delay exceeds supported 1000 seconds")
		}
	}
	if len(c.ProducerDelayNS) != 0 && len(c.ProducerDelayNS) != c.Ranks {
		return fmt.Errorf("producer delays must have one entry per rank")
	}

	return nil
}

func (c Config) validateWorkload() error {
	if c.Workload != "allgather" && c.Workload != "producer_consumer" && c.Workload != "reducescatter" {
		return fmt.Errorf("unknown workload %q", c.Workload)
	}
	if c.Policy != "eager" && c.Policy != "bounded_eager" && c.Policy != "lookahead" && c.Policy != "demand" {
		return fmt.Errorf("unknown policy %q", c.Policy)
	}
	if c.Tiering != "stage" && c.Tiering != "direct" && c.Tiering != "reuse" &&
		c.Tiering != "promote" && c.Tiering != "oracle" {
		return fmt.Errorf("unknown tiering %q", c.Tiering)
	}
	if c.Ranks < 2 || c.Ranks > 256 || c.Iterations < 1 || c.Iterations > 10000 || c.MaxEvents < 1 {
		return fmt.Errorf("invalid ranks, iterations, or event bound")
	}
	if c.Workload == "producer_consumer" && c.Ranks != 2 {
		return fmt.Errorf("producer_consumer requires two ranks")
	}
	if c.DMAChannels < 1 || c.DMAChannels > 1024 || c.PrefetchDistance < 0 ||
		c.StagingSlots < 1 || c.StagingSlots > 100000 || c.MaxInflightPrefetches < 1 {
		return fmt.Errorf("invalid DMA, prefetch, or staging limit")
	}
	if (len(c.ReuseCounts) == 0 && (c.ReuseCount < 1 || c.ReuseCount > 10000)) ||
		c.PromotionThreshold < 0 {
		return fmt.Errorf("invalid reuse or promotion threshold")
	}

	return nil
}

func (c Config) validateReduction() error {
	if c.Reduction != "staged" && c.Reduction != "near_memory" {
		return fmt.Errorf("unknown reduction %q", c.Reduction)
	}
	if c.Workload == "reducescatter" && c.Reduction != "near_memory" && c.Tiering != "stage" {
		return fmt.Errorf(
			"reducescatter requires staged reduction; enable reduction=near_memory to use direct paths")
	}
	return nil
}
