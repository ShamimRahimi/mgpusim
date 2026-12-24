package research

// ProgressEvent is an optional human-readable progress notification. It is
// emitted only when RunWithProgress is called with a non-nil callback.
type ProgressEvent struct {
	Phase           string
	Iteration       int
	Events          int
	TimeNS          float64
	Consumed        int
	TotalReads      int
	ActiveFlows     int
	EndToEndNS      float64
	PeakTimeNS      float64
	PeakEfficiency  float64
	PeakHBMBytes    uint64
	DirectChunks    int
	StagedChunks    int
	PayloadVerified bool
	Bottleneck      string
}

// ProgressFunc receives optional progress events.
type ProgressFunc func(ProgressEvent)
