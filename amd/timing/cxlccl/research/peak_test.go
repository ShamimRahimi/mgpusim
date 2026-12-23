package research

import (
	"math"
	"testing"
)

func almostEqual(a, b float64) bool {
	return math.Abs(a-b) <= 1e-6*math.Max(1, math.Max(math.Abs(a), math.Abs(b)))
}

func TestPeakAllGatherComputeBound(t *testing.T) {
	p, err := ComputePeak(testConfig())
	if err != nil {
		t.Fatal(err)
	}
	// 2 remote producers * 4 chunks * 1 reuse * 100 ns.
	if !almostEqual(p.ComputeBoundNS, 800) || !almostEqual(p.PeakTimeNS, 800) {
		t.Fatalf("unexpected compute peak: %+v", p)
	}
	if p.Bottleneck != "compute" {
		t.Fatalf("unexpected bottleneck: %s", p.Bottleneck)
	}
	if p.TotalReadBytes != 222 || p.TotalWriteBytes != 111 {
		t.Fatalf("unexpected byte totals: %+v", p)
	}
	if p.MaxRankReadBytes != 74 || p.MaxRankWriteBytes != 37 {
		t.Fatalf("unexpected per-rank bytes: %+v", p)
	}
	if !almostEqual(p.SwitchBoundNS, 333.0/80e9*1e9) {
		t.Fatalf("unexpected switch bound: %g", p.SwitchBoundNS)
	}
	if !almostEqual(p.GPUReadBoundNS, 74.0/20e9*1e9) {
		t.Fatalf("unexpected GPU read bound: %g", p.GPUReadBoundNS)
	}
}

func TestPeakCommunicationBoundWithZeroCompute(t *testing.T) {
	c := testConfig()
	c.ComputeNS = 0
	p, err := ComputePeak(c)
	if err != nil {
		t.Fatal(err)
	}
	if !almostEqual(p.PeakTimeNS, p.SwitchBoundNS) || p.Bottleneck != "switch" {
		t.Fatalf("expected switch-bound peak: %+v", p)
	}
	if p.PeakTimeNS <= 0 || p.PeakThroughputGBPS <= 0 {
		t.Fatalf("invalid peak metrics: %+v", p)
	}
}

func TestPeakReduceScatterUsesBusiestShard(t *testing.T) {
	c := testConfig()
	c.Workload = "reducescatter"
	c.ComputeNS = 100
	p, err := ComputePeak(c)
	if err != nil {
		t.Fatal(err)
	}
	// Rank 2 owns chunks 2 and 3: 2 remote producers * 2 chunks * 100 ns.
	if !almostEqual(p.ComputeBoundNS, 400) || p.Bottleneck != "compute" {
		t.Fatalf("unexpected ReduceScatter peak: %+v", p)
	}
	if p.TotalReadBytes != 2*37 || p.TotalWriteBytes != 3*37 {
		t.Fatalf("unexpected ReduceScatter bytes: %+v", p)
	}
	if p.MaxRankReadBytes != 2*18 {
		t.Fatalf("busiest shard read bytes = %d", p.MaxRankReadBytes)
	}
}

func TestPeakProducerConsumer(t *testing.T) {
	c := testConfig()
	c.Workload = "producer_consumer"
	c.Ranks = 2
	c.Devices = 4
	p, err := ComputePeak(c)
	if err != nil {
		t.Fatal(err)
	}
	if p.TotalReadBytes != c.MessageBytes || p.TotalWriteBytes != c.MessageBytes {
		t.Fatalf("unexpected bytes: %+v", p)
	}
	if !almostEqual(p.ComputeBoundNS, 4*100) {
		t.Fatalf("unexpected compute bound: %+v", p)
	}
}

func TestPeakReuseProfile(t *testing.T) {
	c := testConfig()
	c.ReuseCount = 0
	c.ReuseCounts = []int{1, 4, 1, 4}
	p, err := ComputePeak(c)
	if err != nil {
		t.Fatal(err)
	}
	// Two remote producers * reuse sum 10 * 100 ns.
	if !almostEqual(p.ComputeBoundNS, 2000) {
		t.Fatalf("unexpected profile compute bound: %+v", p)
	}
}

func TestPeakIsLowerBoundOfMeasured(t *testing.T) {
	c := testConfig()
	c.ComputeNS = 1000
	result := runTest(t, c, false)
	peak := result.Peak
	if peak.PeakTimeNS <= 0 {
		t.Fatalf("invalid peak: %+v", peak)
	}
	iteration := result.Iterations[0]
	if iteration.EndToEndNS < peak.PeakTimeNS-1e-6 {
		t.Fatalf("measured time %g is below peak %g", iteration.EndToEndNS, peak.PeakTimeNS)
	}
	if iteration.PeakTimeNS != peak.PeakTimeNS {
		t.Fatal("iteration peak does not match result peak")
	}
	if iteration.PeakEfficiency <= 0 || iteration.PeakEfficiency > 1.000001 {
		t.Fatalf("invalid efficiency: %g", iteration.PeakEfficiency)
	}
}
