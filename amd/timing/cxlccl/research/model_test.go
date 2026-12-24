package research

import (
	"math"
	"reflect"
	"testing"
)

func testConfig() Config {
	c := DefaultConfig()
	c.MessageBytes = 37
	c.BlockBytes = 8
	c.DeviceBytes = 128
	c.DoorbellBytes = 16
	c.ChunkCount = 4
	c.ComputeNS = 100
	c.StagingBytes = 40
	return c
}
func runTest(t *testing.T, c Config, trace bool) Result {
	t.Helper()
	result, err := Run(c, trace)
	if err != nil {
		t.Fatal(err)
	}
	return result
}

//nolint:gocognit,funlen // Keep each synchronization scenario and its assertions together.
func TestPoliciesHaveIdenticalOutputAcrossGenerations(t *testing.T) {
	c := testConfig()
	c.Iterations = 3
	baseline := runTest(t, c, false)
	for _, policy := range []string{"eager", "bounded_eager", "lookahead", "demand"} {
		for _, distance := range []int{0, 1, 2, 4} {
			c.Policy = policy
			c.PrefetchDistance = distance
			got := runTest(t, c, false)
			for i, result := range got.Iterations {
				if !result.PayloadVerified || result.OutputSHA256 != baseline.Iterations[i].OutputSHA256 {
					t.Fatalf("different output policy=%s distance=%d generation=%d", policy, distance, i)
				}
				if result.Generation != uint64(i) {
					t.Fatal("generation not advanced")
				}
				for _, rank := range result.Ranks {
					if rank.WastedPrefetch != 0 || rank.UsefulPrefetch != rank.PrefetchIssued ||
						rank.PrefetchCompleted != rank.PrefetchIssued {
						t.Fatal("incorrect prefetch accounting")
					}
					if policy != "eager" && (rank.PeakStagingSlots > c.StagingSlots || rank.PeakStagingBytes > c.StagingBytes) {
						t.Fatal("staging bound exceeded")
					}
				}
			}
		}
	}
}

//nolint:gocognit,funlen // Keep each synchronization scenario and its assertions together.
func TestDoorbellAndSlotOrdering(t *testing.T) {
	c := testConfig()
	c.Policy = "lookahead"
	c.PrefetchDistance = 4
	c.DMAChannels = 2
	c.MaxInflightPrefetches = 1
	c.StagingSlots = 2
	c.ProducerDelayNS = []uint64{10000, 0, 3000}
	c.DoorbellFlushNS = 73
	c.DoorbellRefreshNS = 29
	c.PollNS = 47
	result := runTest(t, c, true).Iterations[0]
	type key struct {
		producer int
		chunk    uint64
	}
	type request struct {
		rank int
		key  key
	}
	writes := map[key]float64{}
	ready := map[key]float64{}
	started := map[request]bool{}
	occupied := map[[2]int]request{}
	for _, e := range result.Trace {
		k := key{e.Producer, e.Chunk}
		req := request{e.Rank, k}
		slot := [2]int{e.Rank, e.Slot}
		switch e.Phase {
		case "data-written":
			writes[k] = e.TimeNS
		case "ready-visible":
			at, ok := writes[k]
			if !ok || e.TimeNS < at+float64(c.DoorbellFlushNS) {
				t.Fatal("READY before write/flush")
			}
			ready[k] = e.TimeNS
		case "dma-start":
			if e.Rank == e.Producer {
				continue
			}
			at, ok := ready[k]
			if !ok || e.TimeNS < at+float64(c.DoorbellRefreshNS) {
				t.Fatal("read before observed READY")
			}
			if started[req] {
				t.Fatal("duplicate DMA")
			}
			started[req] = true
			if _, exists := occupied[slot]; exists {
				t.Fatal("slot overwritten")
			}
			occupied[slot] = req
		case "compute-start", "compute-end":
			if occupied[slot] != req {
				t.Fatal("compute using wrong slot")
			}
		case "slot-free":
			if occupied[slot] != req {
				t.Fatal("invalid slot release")
			}
			delete(occupied, slot)
		}
	}
	if len(occupied) != 0 || len(started) != int(c.ChunkCount)*c.Ranks*(c.Ranks-1) {
		t.Fatal("missing transfer or release")
	}
}

func TestOneSlotCannotDeadlockOnFutureChunks(t *testing.T) {
	c := testConfig()
	c.Policy = "lookahead"
	c.StagingSlots = 1
	c.PrefetchDistance = 100
	c.StagingBytes = 10
	c.DMAStartupNS = 10000
	result := runTest(t, c, false)
	for _, rank := range result.Iterations[0].Ranks {
		if rank.PrefetchIssued != 0 {
			t.Fatal("future transfer stole demand slot")
		}
	}
}

func TestEagerBaselineIsNotArtificiallyDelayed(t *testing.T) {
	c := testConfig()
	c.ComputeNS = 10000
	c.DMAChannels = 1
	eager := runTest(t, c, false).Iterations[0]
	c.Policy = "lookahead"
	c.PrefetchDistance = 1
	pref := runTest(t, c, false).Iterations[0]
	if eager.EndToEndNS > pref.EndToEndNS+1 {
		t.Fatalf("unexpected eager regression: %g vs %g", eager.EndToEndNS, pref.EndToEndNS)
	}
	if eager.OutputSHA256 != pref.OutputSHA256 {
		t.Fatal("output differs")
	}
}

func TestComputeOverlapAndDeterminism(t *testing.T) {
	c := testConfig()
	c.Policy = "lookahead"
	c.PrefetchDistance = 2
	c.ComputeNS = 10000
	first := runTest(t, c, true)
	second := runTest(t, c, true)
	if !reflect.DeepEqual(first, second) {
		t.Fatal("nondeterministic output")
	}
	overlap := float64(0)
	for _, rank := range first.Iterations[0].Ranks {
		overlap += rank.OverlapNS
	}
	if overlap <= 0 {
		t.Fatal("no compute/communication overlap")
	}
}

func TestBandwidthAndDMAConservation(t *testing.T) {
	c := testConfig()
	c.DMAChannels = 2
	c.SwitchBPS = 1e8
	c.DeviceAggregateBPS = 2e8
	result := runTest(t, c, false).Iterations[0]
	read, write := uint64(0), uint64(0)
	for _, device := range result.Devices {
		read += device.ReadBytes
		write += device.WriteBytes
		if device.ReadUtilization > 1.000001 || device.WriteUtilization > 1.000001 || device.AggregateUtilization > 1.000001 {
			t.Fatal("device over capacity")
		}
	}
	if write != c.MessageBytes*uint64(c.Ranks) || read != write*uint64(c.Ranks-1) {
		t.Fatalf("byte conservation read=%d write=%d", read, write)
	}
	if result.SwitchUtilization > 1.000001 {
		t.Fatal("switch over capacity")
	}
	for _, rank := range result.Ranks {
		if rank.DMAUtilization > 1.000001 || rank.OverlapNS > rank.ComputeNS+1e-6 || rank.DataStallNS > rank.IdleNS+1e-6 {
			t.Fatal("invalid utilization or overlap")
		}
	}
}

func TestProducerConsumerAndTimingOnlyAgree(t *testing.T) {
	c := testConfig()
	c.Workload = "producer_consumer"
	c.Ranks = 2
	c.Devices = 4
	functional := runTest(t, c, false).Iterations[0]
	c.Functional = false
	symbolic := runTest(t, c, false).Iterations[0]
	if symbolic.PayloadVerified || symbolic.OutputSHA256 != "" {
		t.Fatal("timing-only claims payload correctness")
	}
	if functional.EndToEndNS != symbolic.EndToEndNS {
		t.Fatal("functional checks changed timing")
	}
}

func TestFairRatesRedistributeUnusedBandwidth(t *testing.T) {
	// Flow 0 bottlenecks at 1; flow 1 can use the remaining 9 of shared 10.
	rates := fairRates([]float64{10, 1, 100}, [][]int{{0, 1}, {0, 2}})
	if math.Abs(rates[0]-1) > 1e-9 || math.Abs(rates[1]-9) > 1e-9 {
		t.Fatal(rates)
	}
}

func TestInvalidConfigRejected(t *testing.T) {
	for _, change := range []func(*Config){
		func(c *Config) { c.ReadBPS = math.NaN() }, func(c *Config) { c.SwitchBPS = 0 },
		func(c *Config) { c.Ranks = 0 }, func(c *Config) { c.Devices = 1 },
		func(c *Config) { c.ChunkCount = 0 }, func(c *Config) { c.Policy = "unknown" },
		func(c *Config) { c.Policy = "lookahead"; c.StagingBytes = 1 },
		func(c *Config) { c.ProducerDelayNS = []uint64{1} },
		func(c *Config) { c.MaxEvents = 0 }, func(c *Config) { c.Functional = true; c.MessageBytes = 1 << 30 },
		func(c *Config) { c.Tiering = "unknown" }, func(c *Config) { c.ReuseCount = 0 },
		func(c *Config) { c.PromotionThreshold = -1 }, func(c *Config) { c.Reduction = "unknown" },
	} {
		c := testConfig()
		change(&c)
		if _, err := Run(c, false); err == nil {
			t.Fatal("invalid config accepted")
		}
	}
	c := testConfig()
	c.MaxEvents = 1
	if _, err := Run(c, false); err == nil {
		t.Fatal("event bound ignored")
	}
}

func TestSingleTransferHasAnalyticalTiming(t *testing.T) {
	c := testConfig()
	c.Workload = "producer_consumer"
	c.Ranks = 2
	c.Devices = 2
	c.MessageBytes = 16
	c.BlockBytes = 32
	c.ChunkCount = 1
	c.ReadBPS = 2e9
	c.WriteBPS = 2e9
	c.DeviceAggregateBPS = 4e9
	c.SwitchBPS = 20e9
	c.GPUReadBPS = 20e9
	c.GPUWriteBPS = 20e9
	c.DMAStartupNS = 10
	c.AccessLatencyNS = 5
	c.DoorbellFlushNS = 7
	c.DoorbellRefreshNS = 3
	c.PollNS = 0
	c.ComputeNS = 11
	result := runTest(t, c, true).Iterations[0]
	// Write 10+5+8, flush 7, refresh 3, read 10+5+8, compute 11.
	if math.Abs(result.CollectiveNS-56) > 0.01 || math.Abs(result.EndToEndNS-67) > 0.01 {
		t.Fatalf("unexpected analytical timing: collective=%g end=%g", result.CollectiveNS, result.EndToEndNS)
	}
}

func TestLatePrefetchesAreNotCountedAsHits(t *testing.T) {
	c := testConfig()
	c.Policy = "lookahead"
	c.ComputeNS = 100
	c.PrefetchDistance = 2
	result := runTest(t, c, false).Iterations[0]
	late, completed := 0, 0
	for _, rank := range result.Ranks {
		late += rank.LatePrefetch
		completed += rank.PrefetchCompleted
		if rank.PrefetchBeforeDemand+rank.LatePrefetch > rank.PrefetchCompleted {
			t.Fatal("overlapping hit/late counts")
		}
	}
	if late == 0 || completed == 0 {
		t.Fatal("late DMA case was not exercised")
	}
}

func TestExtraEagerLookaheadSettingsHaveNoEffect(t *testing.T) {
	c := testConfig()
	first := runTest(t, c, true)
	c.PrefetchDistance = 100
	c.MaxInflightPrefetches = 100
	second := runTest(t, c, true)
	if !reflect.DeepEqual(first.Iterations, second.Iterations) {
		t.Fatal("disabled prefetch changed baseline")
	}
}

func TestTieringModesPreservePayloads(t *testing.T) {
	c := testConfig()
	c.Policy = "bounded_eager"
	c.ReuseCount = 4
	c.PromotionThreshold = 2
	c.HBMBytes = 1024
	c.StagingSlots = 8
	c.StagingBytes = 1024
	baseline := runTest(t, c, false).Iterations[0]
	if !baseline.PayloadVerified {
		t.Fatal("baseline payload not verified")
	}
	for _, tiering := range []string{"direct", "reuse", "promote", "oracle"} {
		c.Tiering = tiering
		got := runTest(t, c, false).Iterations[0]
		if !got.PayloadVerified || got.OutputSHA256 != baseline.OutputSHA256 {
			t.Fatalf("payload mismatch with tiering %s", tiering)
		}
	}
}

func TestDirectTieringAvoidsHBM(t *testing.T) {
	c := testConfig()
	c.Policy = "bounded_eager"
	c.ReuseCount = 3
	c.Tiering = "direct"
	direct := runTest(t, c, false).Iterations[0]
	for _, rank := range direct.Ranks {
		if rank.PeakHBMBytes != 0 || rank.DirectChunks == 0 || rank.StagedChunks != 0 ||
			rank.DirectAccesses == 0 || rank.StagedAccesses != 0 {
			t.Fatalf("direct tiering used HBM: %+v", rank)
		}
	}
	c.Tiering = "stage"
	staged := runTest(t, c, false).Iterations[0]
	usedHBM := false
	for _, rank := range staged.Ranks {
		if rank.PeakHBMBytes > 0 && rank.StagedChunks > 0 {
			usedHBM = true
		}
	}
	if !usedHBM {
		t.Fatal("stage tiering did not use HBM")
	}
}

func TestOracleNeverStagesOneShotChunks(t *testing.T) {
	c := testConfig()
	c.Policy = "bounded_eager"
	c.Tiering = "oracle"
	c.ReuseCount = 1
	cold := runTest(t, c, false).Iterations[0]
	for _, rank := range cold.Ranks {
		if rank.DirectChunks == 0 || rank.StagedChunks != 0 || rank.PeakHBMBytes != 0 {
			t.Fatalf("oracle staged a one-shot chunk: %+v", rank)
		}
	}
	c.ReuseCount = 4
	hot := runTest(t, c, false).Iterations[0]
	for _, rank := range hot.Ranks {
		if rank.StagedChunks == 0 || rank.DirectChunks != 0 {
			t.Fatalf("oracle did not stage a reused chunk: %+v", rank)
		}
	}
	c.ReuseCount = 0
	c.ReuseCounts = []int{1, 4, 1, 4}
	mixed := runTest(t, c, false).Iterations[0]
	direct, staged := 0, 0
	for _, rank := range mixed.Ranks {
		direct += rank.DirectChunks
		staged += rank.StagedChunks
	}
	if direct == 0 || staged == 0 {
		t.Fatalf("oracle mixed profile did not split paths: direct=%d staged=%d", direct, staged)
	}
	if cold.OutputSHA256 != hot.OutputSHA256 || hot.OutputSHA256 != mixed.OutputSHA256 {
		t.Fatal("oracle tiering changed output")
	}
}

func TestReuseTieringClassifiesByThreshold(t *testing.T) {
	c := testConfig()
	c.Policy = "bounded_eager"
	c.Tiering = "reuse"
	c.PromotionThreshold = 2
	c.ReuseCount = 1
	low := runTest(t, c, false).Iterations[0]
	for _, rank := range low.Ranks {
		if rank.DirectChunks == 0 || rank.StagedChunks != 0 {
			t.Fatalf("low-reuse chunk was not served directly: %+v", rank)
		}
	}
	c.ReuseCount = 4
	high := runTest(t, c, false).Iterations[0]
	for _, rank := range high.Ranks {
		if rank.StagedChunks == 0 || rank.DirectChunks != 0 {
			t.Fatalf("high-reuse chunk was not staged: %+v", rank)
		}
	}
	if low.OutputSHA256 != high.OutputSHA256 {
		t.Fatal("tiering changed output")
	}
}

func TestPromoteTieringPromotesAfterThreshold(t *testing.T) {
	c := testConfig()
	c.Policy = "bounded_eager"
	c.Tiering = "promote"
	c.ReuseCount = 4
	c.PromotionThreshold = 2
	c.HBMBytes = 1024
	c.StagingSlots = 8
	c.StagingBytes = 1024
	result := runTest(t, c, false).Iterations[0]
	promotions, direct, staged := 0, 0, 0
	for _, rank := range result.Ranks {
		promotions += rank.Promotions
		direct += rank.DirectAccesses
		staged += rank.StagedAccesses
	}
	if promotions == 0 || direct == 0 || staged == 0 {
		t.Fatalf("promotion not exercised: promotions=%d direct=%d staged=%d", promotions, direct, staged)
	}
}

func TestHBMFullFallsBackToDirect(t *testing.T) {
	c := testConfig()
	c.Policy = "bounded_eager"
	c.Tiering = "stage"
	c.HBMBytes = 0
	result := runTest(t, c, false).Iterations[0]
	fallbacks := 0
	for _, rank := range result.Ranks {
		fallbacks += rank.CapacityFallbacks
		if rank.PeakHBMBytes != 0 {
			t.Fatal("HBM used despite zero capacity")
		}
	}
	if fallbacks == 0 {
		t.Fatal("capacity fallback not reported")
	}
}

func TestDirectOneShotDoesNotRegressAndHighReusePrefersStage(t *testing.T) {
	c := testConfig()
	c.Policy = "bounded_eager"
	c.StagingSlots = 8
	c.StagingBytes = 1024
	c.HBMBytes = 1024
	c.ReuseCount = 1
	stage := runTest(t, c, false).Iterations[0]
	c.Tiering = "direct"
	direct := runTest(t, c, false).Iterations[0]
	if direct.EndToEndNS > stage.EndToEndNS+1e-6 {
		t.Fatalf("one-shot direct regressed: direct=%g stage=%g", direct.EndToEndNS, stage.EndToEndNS)
	}
	c.Tiering = "stage"
	c.ReuseCount = 8
	stage = runTest(t, c, false).Iterations[0]
	c.Tiering = "direct"
	direct = runTest(t, c, false).Iterations[0]
	if direct.EndToEndNS <= stage.EndToEndNS {
		t.Fatalf("high-reuse direct was not slower: direct=%g stage=%g", direct.EndToEndNS, stage.EndToEndNS)
	}
}

func TestReduceScatterStagesAndReduces(t *testing.T) {
	c := testConfig()
	c.Workload = "reducescatter"
	c.Policy = "bounded_eager"
	c.StagingSlots = 8
	c.StagingBytes = 1024
	c.HBMBytes = 1024
	result := runTest(t, c, false).Iterations[0]
	if !result.PayloadVerified || result.OutputSHA256 == "" {
		t.Fatal("ReduceScatter payload was not verified")
	}
	remote, contributions, reduced := 0, 0, 0
	for _, rank := range result.Ranks {
		remote += rank.RemoteChunks
		contributions += rank.ReductionContributions
		reduced += rank.ReducedChunks
		if rank.DirectChunks != 0 || rank.StagedChunks == 0 {
			t.Fatal("ReduceScatter did not use the staged path")
		}
	}
	if remote != int(c.ChunkCount)*c.Ranks*(c.Ranks-1)/c.Ranks {
		t.Fatalf("unexpected remote contribution count: %d", remote)
	}
	if contributions != remote || reduced != int(c.ChunkCount) {
		t.Fatalf("reduction accounting remote=%d contributions=%d reduced=%d", remote, contributions, reduced)
	}
	if again := runTest(t, c, false).Iterations[0]; !reflect.DeepEqual(result, again) {
		t.Fatal("ReduceScatter is nondeterministic")
	}
}

func TestReduceScatterRequiresStaging(t *testing.T) {
	c := testConfig()
	c.Workload = "reducescatter"
	c.Tiering = "direct"
	if _, err := Run(c, false); err == nil {
		t.Fatal("ReduceScatter accepted direct consumption without near-memory reduction")
	}
}

func TestReduceScatterNearMemoryAllowsDirect(t *testing.T) {
	c := testConfig()
	c.Workload = "reducescatter"
	c.Reduction = "near_memory"
	c.Tiering = "direct"
	c.Policy = "bounded_eager"
	result := runTest(t, c, false).Iterations[0]
	if !result.PayloadVerified {
		t.Fatal("near-memory ReduceScatter payload not verified")
	}
	direct, nearMemory, staged := 0, 0, 0
	for _, rank := range result.Ranks {
		direct += rank.DirectChunks
		staged += rank.StagedChunks
		nearMemory += rank.NearMemoryContributions
		if rank.PeakHBMBytes != 0 {
			t.Fatal("near-memory direct path allocated HBM")
		}
	}
	if direct == 0 || staged != 0 || nearMemory != direct {
		t.Fatalf("unexpected near-memory counts direct=%d staged=%d near=%d",
			direct, staged, nearMemory)
	}
}

func TestReduceScatterNearMemoryOracleMixed(t *testing.T) {
	c := testConfig()
	c.Workload = "reducescatter"
	c.Reduction = "near_memory"
	c.Tiering = "oracle"
	c.Policy = "bounded_eager"
	c.ReuseCount = 0
	c.ReuseCounts = []int{1, 4, 1, 4}
	result := runTest(t, c, false).Iterations[0]
	direct, staged, nearMemory := 0, 0, 0
	for _, rank := range result.Ranks {
		direct += rank.DirectChunks
		staged += rank.StagedChunks
		nearMemory += rank.NearMemoryContributions
	}
	if !result.PayloadVerified || direct == 0 || staged == 0 || nearMemory == 0 {
		t.Fatalf("oracle near-memory did not split paths: direct=%d staged=%d near=%d",
			direct, staged, nearMemory)
	}
}

func TestReuseProfileOverridesScalarReuse(t *testing.T) {
	c := testConfig()
	c.Policy = "bounded_eager"
	c.Tiering = "reuse"
	c.PromotionThreshold = 2
	c.ReuseCount = 0
	c.ReuseCounts = []int{1, 4, 1, 4}
	result := runTest(t, c, false).Iterations[0]
	if !result.PayloadVerified {
		t.Fatal("reuse profile changed payload correctness")
	}
	direct, staged := 0, 0
	for _, rank := range result.Ranks {
		direct += rank.DirectChunks
		staged += rank.StagedChunks
	}
	if direct == 0 || staged == 0 {
		t.Fatalf("reuse profile did not exercise both paths: direct=%d staged=%d", direct, staged)
	}
	c.ReuseCounts = []int{1, 2}
	if _, err := Run(c, false); err == nil {
		t.Fatal("mismatched reuse profile accepted")
	}
}
