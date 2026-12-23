package research

import (
	"fmt"
	"math"

	bench "github.com/sarchlab/mgpusim/v5/amd/benchmarks/cxlccl"
)

// PeakAssumptions documents what the ideal lower bound includes and excludes.
const PeakAssumptions = "ideal steady-state lower bound: configured bandwidths " +
	"fully balanced, perfect read/write/compute overlap, unlimited HBM; excludes DMA " +
	"startup, access latency, Doorbell flush/refresh/poll, protocol overhead, HBM " +
	"limits, and workload-dependent contention"

// PeakMetrics is the theoretical lower bound for one configuration. It is a
// hardware-limit roofline, not a measurement of any policy.
type PeakMetrics struct {
	ComputeBoundNS         float64 `json:"compute_bound_ns"`
	CommBoundNS            float64 `json:"comm_bound_ns"`
	PeakTimeNS             float64 `json:"peak_time_ns"`
	PeakThroughputGBPS     float64 `json:"peak_throughput_gbps"`
	Bottleneck             string  `json:"bottleneck"`
	TotalReadBytes         uint64  `json:"total_read_bytes"`
	TotalWriteBytes        uint64  `json:"total_write_bytes"`
	MaxRankReadBytes       uint64  `json:"max_rank_read_bytes"`
	MaxRankWriteBytes      uint64  `json:"max_rank_write_bytes"`
	SwitchBoundNS          float64 `json:"switch_bound_ns"`
	DeviceReadBoundNS      float64 `json:"device_read_bound_ns"`
	DeviceWriteBoundNS     float64 `json:"device_write_bound_ns"`
	DeviceAggregateBoundNS float64 `json:"device_aggregate_bound_ns"`
	GPUReadBoundNS         float64 `json:"gpu_read_bound_ns"`
	GPUWriteBoundNS        float64 `json:"gpu_write_bound_ns"`
	Assumptions            string  `json:"assumptions"`
}

// ComputePeak validates a configuration and returns its theoretical peak. It
// does not run the event simulation.
func ComputePeak(config Config) (PeakMetrics, error) {
	_, plan, err := config.validate()
	if err != nil {
		return PeakMetrics{}, err
	}
	return computePeak(config, plan), nil
}

type peakWork struct {
	totalRead, totalWrite     uint64
	maxRankRead, maxRankWrite uint64
	computeNS                 float64
}

func sumReuse(c Config, plan bench.ChunkPlan) uint64 {
	// Sum reuse for one copy of the logical message. AllGather and ReduceScatter
	// read each consumed chunk from ranks-1 producers; producer_consumer reads once.
	var sum uint64
	for index := uint64(0); index < plan.Count(); index++ {
		sum += uint64(c.reuseFor(index))
	}
	return sum
}

func peakWorkload(c Config, plan bench.ChunkPlan) peakWork {
	ranks := uint64(c.Ranks)
	chunks := plan.Count()
	sum := sumReuse(c, plan)
	switch c.Workload {
	case "allgather":
		return peakWork{
			totalWrite:   ranks * c.MessageBytes,
			totalRead:    ranks * (ranks - 1) * c.MessageBytes,
			maxRankWrite: c.MessageBytes,
			maxRankRead:  (ranks - 1) * c.MessageBytes,
			computeNS:    float64(ranks-1) * float64(sum) * float64(c.ComputeNS),
		}
	case "reducescatter":
		work := peakWork{totalWrite: ranks * c.MessageBytes,
			totalRead: (ranks - 1) * c.MessageBytes, maxRankWrite: c.MessageBytes}
		for rank := range c.Ranks {
			start, end := reduceShard(rank, int(chunks), c.Ranks)
			var shardBytes, shardReuse uint64
			for index := start; index < end; index++ {
				chunk, _ := plan.Chunk(uint64(index))
				shardBytes += chunk.Size
				shardReuse += uint64(c.reuseFor(uint64(index)))
			}
			work.maxRankRead = max(work.maxRankRead, (ranks-1)*shardBytes)
			work.computeNS = max(work.computeNS,
				float64(ranks-1)*float64(shardReuse)*float64(c.ComputeNS))
		}
		return work
	case "producer_consumer":
		return peakWork{totalWrite: c.MessageBytes, totalRead: c.MessageBytes,
			maxRankWrite: c.MessageBytes, maxRankRead: c.MessageBytes,
			computeNS: float64(sum) * float64(c.ComputeNS)}
	default:
		panic(fmt.Sprintf("unknown workload %q", c.Workload))
	}
}

func computePeak(c Config, plan bench.ChunkPlan) PeakMetrics {
	work := peakWorkload(c, plan)
	aggregate := c.DeviceAggregateBPS
	if aggregate == 0 {
		aggregate = c.ReadBPS + c.WriteBPS
	}
	switchNS := bytesToNS(work.totalRead+work.totalWrite, c.SwitchBPS)
	deviceReadNS := bytesToNS(work.totalRead, float64(c.Devices)*c.ReadBPS)
	deviceWriteNS := bytesToNS(work.totalWrite, float64(c.Devices)*c.WriteBPS)
	deviceAggregateNS := bytesToNS(work.totalRead+work.totalWrite, float64(c.Devices)*aggregate)
	gpuReadNS := bytesToNS(work.maxRankRead, c.GPUReadBPS)
	gpuWriteNS := bytesToNS(work.maxRankWrite, c.GPUWriteBPS)

	type bound struct {
		name string
		ns   float64
	}
	bounds := []bound{
		{"compute", work.computeNS},
		{"switch", switchNS},
		{"device_aggregate", deviceAggregateNS},
		{"device_read", deviceReadNS},
		{"device_write", deviceWriteNS},
		{"gpu_read", gpuReadNS},
		{"gpu_write", gpuWriteNS},
	}
	best := bounds[0]
	comm := 0.0
	for _, candidate := range bounds[1:] {
		comm = max(comm, candidate.ns)
		if candidate.ns > best.ns {
			best = candidate
		}
	}
	peakThroughput := 0.0
	if best.ns > 0 {
		peakThroughput = float64(work.totalRead+work.totalWrite) / (best.ns / 1e9) / 1e9
	}
	return PeakMetrics{
		ComputeBoundNS:         work.computeNS,
		CommBoundNS:            comm,
		PeakTimeNS:             best.ns,
		PeakThroughputGBPS:     peakThroughput,
		Bottleneck:             best.name,
		TotalReadBytes:         work.totalRead,
		TotalWriteBytes:        work.totalWrite,
		MaxRankReadBytes:       work.maxRankRead,
		MaxRankWriteBytes:      work.maxRankWrite,
		SwitchBoundNS:          switchNS,
		DeviceReadBoundNS:      deviceReadNS,
		DeviceWriteBoundNS:     deviceWriteNS,
		DeviceAggregateBoundNS: deviceAggregateNS,
		GPUReadBoundNS:         gpuReadNS,
		GPUWriteBoundNS:        gpuWriteNS,
		Assumptions:            PeakAssumptions,
	}
}

func bytesToNS(bytes uint64, bytesPerSecond float64) float64 {
	if bytes == 0 || bytesPerSecond <= 0 || math.IsNaN(bytesPerSecond) || math.IsInf(bytesPerSecond, 0) {
		return 0
	}
	return float64(bytes) / bytesPerSecond * 1e9
}
