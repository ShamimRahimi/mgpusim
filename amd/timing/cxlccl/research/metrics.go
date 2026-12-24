package research

// RankMetrics are measured on the same iteration interval; time values are ns.
// Busy times are unions unless explicitly named Sum. Utilization denominators
// include the configured channels or bytes/second and the full interval.
type RankMetrics struct {
	Rank                    int     `json:"rank"`
	ComputeNS               float64 `json:"compute_ns"`
	IdleNS                  float64 `json:"idle_ns"`
	DataStallNS             float64 `json:"data_stall_ns"`
	ReadDMASumNS            float64 `json:"read_dma_sum_ns"`
	ReadDMAUnionNS          float64 `json:"read_dma_union_ns"`
	DMAUtilization          float64 `json:"dma_utilization"`
	OverlapNS               float64 `json:"overlap_ns"`
	OverlapFraction         float64 `json:"overlap_fraction"`
	PrefetchIssued          int     `json:"prefetch_issued"`
	PrefetchCompleted       int     `json:"prefetch_completed"`
	PrefetchBeforeDemand    int     `json:"prefetch_before_demand"`
	UsefulPrefetch          int     `json:"useful_prefetch"`
	LatePrefetch            int     `json:"late_prefetch"`
	WastedPrefetch          int     `json:"wasted_prefetch"`
	PrefetchHitRate         float64 `json:"prefetch_hit_rate"`
	PeakStagingSlots        int     `json:"peak_staging_slots"`
	PeakStagingBytes        uint64  `json:"peak_staging_bytes"`
	MeanStagingSlots        float64 `json:"mean_staging_slots"`
	MeanStagingBytes        float64 `json:"mean_staging_bytes"`
	RemoteChunks            int     `json:"remote_chunks"`
	DirectChunks            int     `json:"direct_chunks"`
	StagedChunks            int     `json:"staged_chunks"`
	DirectAccesses          int     `json:"direct_accesses"`
	StagedAccesses          int     `json:"staged_accesses"`
	Promotions              int     `json:"promotions"`
	CapacityFallbacks       int     `json:"capacity_fallbacks"`
	ReducedChunks           int     `json:"reduced_chunks"`
	ReductionContributions  int     `json:"reduction_contributions"`
	NearMemoryContributions int     `json:"near_memory_contributions"`
	PeakHBMBytes            uint64  `json:"peak_hbm_bytes"`
	MeanHBMBytes            float64 `json:"mean_hbm_bytes"`
	HBMUtilization          float64 `json:"hbm_utilization"`
}

type DeviceMetrics struct {
	Device               int     `json:"device"`
	ReadBytes            uint64  `json:"read_bytes"`
	WriteBytes           uint64  `json:"write_bytes"`
	ReadUtilization      float64 `json:"read_utilization"`
	WriteUtilization     float64 `json:"write_utilization"`
	AggregateUtilization float64 `json:"aggregate_utilization"`
}

// TraceEvent exposes ordering evidence for deterministic correctness tests.
// Phase values include DMA start/end, data-written, READY-visible, demand,
// compute-start/end, and slot-free. Times are iteration-relative nanoseconds.
type TraceEvent struct {
	TimeNS   float64 `json:"time_ns"`
	Phase    string  `json:"phase"`
	Rank     int     `json:"rank"`
	Producer int     `json:"producer"`
	Chunk    uint64  `json:"chunk"`
	Slot     int     `json:"slot"`
}

type IterationResult struct {
	Generation        uint64          `json:"generation"`
	CollectiveNS      float64         `json:"collective_ns"`
	EndToEndNS        float64         `json:"end_to_end_ns"`
	PeakTimeNS        float64         `json:"peak_time_ns"`
	PeakEfficiency    float64         `json:"peak_efficiency"`
	SwitchUtilization float64         `json:"switch_utilization"`
	Ranks             []RankMetrics   `json:"ranks"`
	Devices           []DeviceMetrics `json:"devices"`
	OutputSHA256      string          `json:"output_sha256,omitempty"`
	PayloadVerified   bool            `json:"payload_verified"`
	Events            int             `json:"events"`
	Trace             []TraceEvent    `json:"trace,omitempty"`
}

// Result records the configuration with results; callers should also record Git
// revision and working-tree provenance when exporting experiments.
type Result struct {
	Model      string            `json:"model"`
	Config     Config            `json:"config"`
	Peak       PeakMetrics       `json:"peak"`
	Iterations []IterationResult `json:"iterations"`
}
