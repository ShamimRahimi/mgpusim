package research

import "testing"

type matrixVariant struct {
	tiering   string
	reduction string
}

func matrixConfig() Config {
	c := DefaultConfig()
	c.MessageBytes = 64
	c.BlockBytes = 8
	c.DeviceBytes = 1 << 16
	c.DoorbellBytes = 1 << 15
	c.ChunkCount = 4
	c.ChunkBytes = 0
	c.ComputeNS = 10
	c.StagingSlots = 8
	c.StagingBytes = 64
	c.HBMBytes = 1 << 20
	c.Policy = "bounded_eager"
	c.Functional = true
	c.Iterations = 1
	c.MaxEvents = 100000
	return c
}

//nolint:gocognit,funlen // Keep the benchmark matrix scenarios and assertions together.
func TestModelMatrixInvariants(t *testing.T) {
	workloads := []struct {
		name     string
		ranks    []int
		variants []matrixVariant
	}{
		{
			name:  "allgather",
			ranks: []int{2, 3},
			variants: []matrixVariant{
				{"stage", "staged"}, {"direct", "staged"}, {"reuse", "staged"},
				{"promote", "staged"}, {"oracle", "staged"},
			},
		},
		{
			name:  "reducescatter",
			ranks: []int{2, 3},
			variants: []matrixVariant{
				{"stage", "staged"}, {"direct", "near_memory"},
				{"oracle", "near_memory"}, {"reuse", "near_memory"},
			},
		},
		{
			name:  "producer_consumer",
			ranks: []int{2},
			variants: []matrixVariant{
				{"stage", "staged"}, {"direct", "staged"}, {"oracle", "staged"},
			},
		},
	}
	for _, workload := range workloads {
		for _, ranks := range workload.ranks {
			for _, chunks := range []uint64{1, 4, 8} {
				for _, reuse := range []int{1, 4} {
					for _, hbm := range []uint64{0, 1 << 20} {
						for _, variant := range workload.variants {
							c := matrixConfig()
							c.Workload = workload.name
							c.Ranks = ranks
							c.ChunkCount = chunks
							c.ReuseCount = reuse
							c.HBMBytes = hbm
							c.Tiering = variant.tiering
							c.Reduction = variant.reduction
							result, err := Run(c, false)
							if err != nil {
								t.Fatalf("workload=%s ranks=%d chunks=%d reuse=%d hbm=%d tiering=%s reduction=%s: %v",
									workload.name, ranks, chunks, reuse, hbm, variant.tiering, variant.reduction, err)
							}
							iteration := result.Iterations[0]
							if !iteration.PayloadVerified || iteration.OutputSHA256 == "" {
								t.Fatalf("payload not verified: workload=%s tiering=%s reduction=%s",
									workload.name, variant.tiering, variant.reduction)
							}
							if iteration.EndToEndNS < result.Peak.PeakTimeNS-1e-6 {
								t.Fatalf("measured %g below peak %g: workload=%s tiering=%s",
									iteration.EndToEndNS, result.Peak.PeakTimeNS, workload.name, variant.tiering)
							}
							if iteration.PeakEfficiency <= 0 || iteration.PeakEfficiency > 1.000001 {
								t.Fatalf("invalid efficiency %g: workload=%s tiering=%s",
									iteration.PeakEfficiency, workload.name, variant.tiering)
							}
						}
					}
				}
			}
		}
	}
}

func TestPeakMonotonicInMessageAndReuse(t *testing.T) {
	base := matrixConfig()
	base.Workload = "allgather"
	base.Ranks = 3
	base.StagingBytes = 1 << 20
	peakFor := func(mutate func(*Config)) float64 {
		c := base
		mutate(&c)
		p, err := ComputePeak(c)
		if err != nil {
			t.Fatal(err)
		}
		return p.PeakTimeNS
	}
	small := peakFor(func(c *Config) { c.MessageBytes = 64 })
	large := peakFor(func(c *Config) { c.MessageBytes = 4096 })
	if large < small {
		t.Fatalf("peak decreased with message size: %g -> %g", small, large)
	}
	reuse1 := peakFor(func(c *Config) { c.ReuseCount = 1 })
	reuse16 := peakFor(func(c *Config) { c.ReuseCount = 16 })
	if reuse16 < reuse1 {
		t.Fatalf("peak decreased with reuse: %g -> %g", reuse1, reuse16)
	}
}
