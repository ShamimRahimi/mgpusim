package research

import "testing"

func benchmarkConfig() Config {
	c := testConfig()
	c.Policy = "bounded_eager"
	c.ReuseCount = 4
	c.PromotionThreshold = 2
	c.HBMBytes = 1024
	c.StagingSlots = 8
	c.StagingBytes = 1024
	return c
}

func BenchmarkTieringStage(b *testing.B) {
	c := benchmarkConfig()
	c.Tiering = "stage"
	b.ReportAllocs()
	for range b.N {
		if _, err := Run(c, false); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkTieringDirect(b *testing.B) {
	c := benchmarkConfig()
	c.Tiering = "direct"
	b.ReportAllocs()
	for range b.N {
		if _, err := Run(c, false); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkTieringPromote(b *testing.B) {
	c := benchmarkConfig()
	c.Tiering = "promote"
	b.ReportAllocs()
	for range b.N {
		if _, err := Run(c, false); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkReduceScatter(b *testing.B) {
	c := benchmarkConfig()
	c.Workload = "reducescatter"
	c.Tiering = "stage"
	b.ReportAllocs()
	for range b.N {
		if _, err := Run(c, false); err != nil {
			b.Fatal(err)
		}
	}
}
