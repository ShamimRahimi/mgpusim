package research

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"hash"
	"math"

	"github.com/sarchlab/akita/v5/mem"
	"github.com/sarchlab/akita/v5/timing"
	bench "github.com/sarchlab/mgpusim/v5/amd/benchmarks/cxlccl"
)

type task struct {
	rank, producer          int
	chunk                   uint64
	location                bench.ChunkLocation
	write                   bool
	state                   string
	slot                    int
	demand, complete, start float64
	demanded, speculative   bool
	data                    []byte
	digest                  [32]byte
	direct                  bool
	promote                 bool
	usedDirect, usedStage   bool
	reuse, access           int
}
type flow struct {
	task       *task
	fragment   int
	left, rate float64
	eligible   bool
}
type event struct {
	timing.EventBase
	kind    string
	rank    int
	task    *task
	flow    *flow
	version uint64
}

type runner struct {
	config                      Config
	layout                      bench.Layout
	plan                        bench.ChunkPlan
	pool                        *bench.ChunkPool
	engine                      *timing.SerialEngine
	generation                  uint64
	writes                      [][]*task
	reads                       [][]*task
	controllers                 []PrefetchController
	writeActive, readActive     []int
	compute                     []*task
	delayed                     []bool
	flows                       []*flow
	version                     uint64
	now, last                   float64
	result                      IterationResult
	err                         error
	keepTrace                   bool
	slotArea, byteArea, dmaArea []float64
	hbmArea                     []float64
	hbmInUse, hbmPeak           []uint64
	reduceData                  []map[uint64][]byte
	consumed                    int
	progress                    ProgressFunc
	iteration, progressEvery    int
}

// Run executes independent iterations with identical source values, carrying the
// same functional pool through generation reuse. Trace retention is optional.
// Large timing-only runs do not allocate or verify payload data.
func Run(config Config, trace bool) (Result, error) {
	return RunWithProgress(config, trace, nil)
}

// RunWithProgress is Run with optional progress notifications. Progress is
// emitted only when progress is non-nil; it never changes simulation behavior.
func RunWithProgress(config Config, trace bool, progress ProgressFunc) (Result, error) {
	layout, plan, err := config.validate()
	if err != nil {
		return Result{}, err
	}
	var pool *bench.ChunkPool
	if config.Functional {
		pool, err = bench.NewChunkPool(layout, plan, mem.NewStorage(uint64(config.Devices)*config.DeviceBytes))
		if err != nil {
			return Result{}, err
		}
	}
	result := Result{Model: "akita-beta10-fluid-cxl-v3", Config: config,
		Peak: computePeak(config, plan)}
	if progress != nil {
		progress(ProgressEvent{Phase: "config", Iteration: -1,
			PeakTimeNS: result.Peak.PeakTimeNS, Bottleneck: result.Peak.Bottleneck})
	}
	progressEvery := max(1000, config.MaxEvents/20)
	for iteration := range config.Iterations {
		r := newRunner(config, layout, plan, pool, uint64(iteration), trace)
		r.progress = progress
		r.iteration = iteration
		r.progressEvery = progressEvery
		if progress != nil {
			progress(ProgressEvent{Phase: "iteration-start", Iteration: iteration,
				PeakTimeNS: result.Peak.PeakTimeNS, Bottleneck: result.Peak.Bottleneck})
		}
		r.schedule(0, "start", nil, nil, 0)
		if err = r.engine.Run(); err != nil {
			return result, err
		}
		if r.err != nil {
			return result, r.err
		}
		if r.consumed != r.readCount() {
			return result, fmt.Errorf("simulation deadlocked: consumed %d of %d", r.consumed, r.readCount())
		}
		r.finish()
		r.result.PeakTimeNS = result.Peak.PeakTimeNS
		if r.result.EndToEndNS > 0 {
			r.result.PeakEfficiency = result.Peak.PeakTimeNS / r.result.EndToEndNS
		}
		result.Iterations = append(result.Iterations, r.result)
		if progress != nil {
			progress(iterationProgress(r, result, iteration))
		}
		if pool != nil {
			if err = pool.NextGeneration(uint64(iteration)); err != nil {
				return result, err
			}
		}
	}
	if progress != nil {
		progress(ProgressEvent{Phase: "complete", Iteration: config.Iterations - 1,
			PeakTimeNS: result.Peak.PeakTimeNS, Bottleneck: result.Peak.Bottleneck})
	}
	return result, nil
}

func iterationProgress(r *runner, result Result, iteration int) ProgressEvent {
	event := ProgressEvent{Phase: "iteration-done", Iteration: iteration,
		Events: r.result.Events, TimeNS: r.result.EndToEndNS,
		Consumed: r.consumed, TotalReads: r.readCount(),
		EndToEndNS: r.result.EndToEndNS, PeakTimeNS: result.Peak.PeakTimeNS,
		PeakEfficiency:  r.result.PeakEfficiency,
		PayloadVerified: r.result.PayloadVerified,
		Bottleneck:      result.Peak.Bottleneck}
	for _, rank := range r.result.Ranks {
		event.PeakHBMBytes = max(event.PeakHBMBytes, rank.PeakHBMBytes)
		event.DirectChunks += rank.DirectChunks
		event.StagedChunks += rank.StagedChunks
	}
	return event
}

func newRunner(c Config, layout bench.Layout, plan bench.ChunkPlan, pool *bench.ChunkPool,
	generation uint64, trace bool) *runner {
	r := &runner{config: c, layout: layout, plan: plan, pool: pool, generation: generation,
		engine: timing.NewSerialEngine(), keepTrace: trace}
	r.engine.RegisterHandler("CXLResearch", r)
	r.writes = make([][]*task, c.Ranks)
	r.reads = make([][]*task, c.Ranks)
	r.controllers = make([]PrefetchController, c.Ranks)
	r.compute = make([]*task, c.Ranks)
	r.writeActive = make([]int, c.Ranks)
	r.readActive = make([]int, c.Ranks)
	r.delayed = make([]bool, c.Ranks)
	r.slotArea = make([]float64, c.Ranks)
	r.byteArea = make([]float64, c.Ranks)
	r.dmaArea = make([]float64, c.Ranks)
	r.hbmArea = make([]float64, c.Ranks)
	r.hbmInUse = make([]uint64, c.Ranks)
	r.hbmPeak = make([]uint64, c.Ranks)
	r.reduceData = make([]map[uint64][]byte, c.Ranks)
	r.result.Generation = generation
	r.result.Ranks = make([]RankMetrics, c.Ranks)
	r.result.Devices = make([]DeviceMetrics, c.Devices)
	for device := range c.Devices {
		r.result.Devices[device].Device = device
	}
	for rank := range c.Ranks {
		r.result.Ranks[rank].Rank = rank
		if c.Workload == "allgather" || c.Workload == "reducescatter" || rank == 0 {
			for index := uint64(0); index < plan.Count(); index++ {
				chunk, _ := plan.Chunk(index)
				location, _ := layout.RankChunk(rank, chunk)
				r.writes[rank] = append(r.writes[rank], &task{rank: rank, producer: rank, chunk: index,
					location: location, write: true, state: "waiting", slot: -1, reuse: 1})
			}
		}
		r.makeReads(rank)
		slots := c.StagingSlots
		if c.Policy == "eager" {
			slots = max(1, len(r.reads[rank]))
		}
		r.controllers[rank].Slots = make([]slot, slots)
		for i := range r.controllers[rank].Slots {
			r.controllers[rank].Slots[i].state = Free
		}
		r.result.Ranks[rank].RemoteChunks = len(r.reads[rank])
	}
	return r
}

func (r *runner) schedule(at float64, kind string, t *task, f *flow, version uint64) {
	if r.err != nil {
		return
	}
	if math.IsNaN(at) || math.IsInf(at, 0) || at < r.now || at > 1e15 {
		r.err = fmt.Errorf("simulation time overflow")
		return
	}
	// Round up to Akita picoseconds and enforce positive service durations.
	ps := timing.VTimeInPicoSec(math.Ceil(at * 1000))
	e := &event{EventBase: timing.MakeEventBase(ps, "CXLResearch"), kind: kind, task: t, flow: f, version: version}
	r.engine.Schedule(e)
}

// Handle advances fluid service before applying a discrete state change. Invalid
// completion predictions are ignored using a version stamp. All mutable state
// belongs to this single Akita handler; the model does not support checkpoints.
func (r *runner) Handle(evt timing.Event) error {
	if r.err != nil {
		return r.err
	}
	e := evt.(*event)
	r.result.Events++
	if r.result.Events > r.config.MaxEvents {
		r.err = fmt.Errorf("event bound exceeded")
		return r.err
	}
	if e.kind == "service" && e.version != r.version {
		return nil
	}
	r.now = float64(e.Time()) / 1000
	r.advance(r.now - r.last)
	r.last = r.now
	switch e.kind {
	case "start":
		for rank := range r.config.Ranks {
			if len(r.writes[rank]) > 0 && len(r.config.ProducerDelayNS) != 0 && r.config.ProducerDelayNS[rank] > 0 {
				r.delayed[rank] = true
				dummy := &task{rank: rank}
				r.schedule(r.now+float64(r.config.ProducerDelayNS[rank]), "producer", dummy, nil, 0)
			}
		}
	case "producer":
		r.delayed[e.task.rank] = false
	case "eligible":
		e.flow.eligible = true
	case "visible":
		r.visible(e.task)
	case "observed":
		for _, t := range r.reads[e.task.rank] {
			if t.producer == e.task.producer && t.chunk == e.task.chunk && t.state == "waiting" {
				t.state = "available"
			}
		}
	case "compute":
		r.endCompute(e.task)
	case "service":
	}
	r.completeFlows()
	r.pump()
	r.predict()
	if r.progress != nil && r.progressEvery > 0 && r.result.Events%r.progressEvery == 0 {
		r.progress(ProgressEvent{
			Phase: "tick", Iteration: r.iteration, Events: r.result.Events,
			TimeNS: r.now, Consumed: r.consumed, TotalReads: r.readCount(),
			ActiveFlows: len(r.flows),
		})
	}
	return nil
}

func (r *runner) log(phase string, t *task) {
	if r.keepTrace {
		r.result.Trace = append(r.result.Trace, TraceEvent{TimeNS: r.now, Phase: phase,
			Rank: t.rank, Producer: t.producer, Chunk: t.chunk, Slot: t.slot})
	}
}

func (r *runner) advance(dt float64) {
	for rank := range r.config.Ranks {
		p := &r.controllers[rank]
		m := &r.result.Ranks[rank]
		r.slotArea[rank] += dt * float64(p.occupied())
		r.byteArea[rank] += dt * float64(p.Bytes)
		r.hbmArea[rank] += dt * float64(r.hbmInUse[rank])
		r.dmaArea[rank] += dt * float64(r.writeActive[rank]+r.readActive[rank])
		if r.readActive[rank] > 0 {
			m.ReadDMAUnionNS += dt
		}
		if r.compute[rank] != nil {
			m.ComputeNS += dt
			if r.readActive[rank]+r.writeActive[rank] > 0 {
				m.OverlapNS += dt
			}
		}
	}
	for _, f := range r.flows {
		if f.eligible {
			f.left = max(0, f.left-f.rate*dt)
		}
	}
}

func (r *runner) source(producer int, chunk bench.Chunk) []byte {
	data := make([]byte, chunk.Size)
	for i := range data {
		data[i] = byte((uint64(producer)*67 + chunk.Offset + uint64(i)) % 251)
	}
	return data
}

func (r *runner) begin(t *task) {
	t.state = "active"
	t.start = r.now
	if t.write {
		r.writeActive[t.rank]++
	} else {
		r.readActive[t.rank]++
	}
	if r.config.Functional {
		if t.write {
			t.data = r.source(t.producer, t.location.Chunk)
		} else {
			t.data = make([]byte, t.location.Chunk.Size)
		}
	}
	r.log("dma-start", t)
	r.beginFragment(t, 0, float64(r.config.DMAStartupNS))
}
func (r *runner) beginFragment(t *task, index int, delay float64) {
	f := &flow{task: t, fragment: index, left: float64(t.location.Fragments[index].Size)}
	r.flows = append(r.flows, f)
	latency := r.config.AccessLatencyNS
	if t.direct {
		latency = r.config.DirectLatencyNS
	}
	r.schedule(r.now+delay+float64(latency), "eligible", t, f, 0)
}

func (r *runner) completeFlows() {
	var done []*flow
	active := r.flows[:0]
	for _, f := range r.flows {
		if f.eligible && f.left <= 1e-5 {
			done = append(done, f)
		} else {
			active = append(active, f)
		}
	}
	r.flows = active
	for _, f := range done {
		t := f.task
		part := t.location.Fragments[f.fragment]
		dm := &r.result.Devices[part.Device]
		if t.write {
			dm.WriteBytes += part.Size
		} else {
			dm.ReadBytes += part.Size
		}
		if r.pool != nil {
			if t.write {
				r.err = r.pool.WriteFragment(r.generation, t.producer, t.chunk, f.fragment,
					t.data[part.ChunkOffset:part.ChunkOffset+part.Size])
			} else {
				var data []byte
				data, r.err = r.pool.ReadFragment(r.generation, t.producer, t.chunk, f.fragment)
				copy(t.data[part.ChunkOffset:], data)
			}
			if r.err != nil {
				return
			}
		}
		if f.fragment+1 < len(t.location.Fragments) {
			r.beginFragment(t, f.fragment+1, 0)
			continue
		}
		t.complete = r.now
		t.state = "done"
		r.log("dma-end", t)
		if t.write {
			r.writeActive[t.rank]--
			r.log("data-written", t)
			r.schedule(r.now+float64(r.config.DoorbellFlushNS), "visible", t, nil, 0)
		} else {
			r.completeRead(t)
		}
	}
}

func (r *runner) completeRead(t *task) {
	r.readActive[t.rank]--
	if t.direct {
		t.state = "direct-ready"
	} else {
		t.state = "hbm"
		r.controllers[t.rank].Slots[t.slot].state = ReadyInHBM
	}
	m := &r.result.Ranks[t.rank]
	m.ReadDMASumNS += r.now - t.start
	if t.speculative {
		m.PrefetchCompleted++
	}
	if r.now > r.result.CollectiveNS {
		r.result.CollectiveNS = r.now
	}
}

func (r *runner) visible(t *task) {
	if r.pool != nil {
		r.err = r.pool.Publish(r.generation, t.producer, t.chunk)
		if r.err != nil {
			return
		}
	}
	r.log("ready-visible", t)
	for rank := range r.config.Ranks {
		if rank == t.producer || len(r.reads[rank]) == 0 {
			continue
		}
		at := r.now
		if r.config.PollNS != 0 {
			at = math.Ceil(at/float64(r.config.PollNS)) * float64(r.config.PollNS)
		}
		dummy := &task{rank: rank, producer: t.producer, chunk: t.chunk}
		r.schedule(at+float64(r.config.DoorbellRefreshNS), "observed", dummy, nil, 0)
	}
}

func (r *runner) pump() {
	for rank := range r.config.Ranks {
		if !r.delayed[rank] {
			for _, t := range r.writes[rank] {
				if r.writeActive[rank] >= r.config.DMAChannels {
					break
				}
				if t.state == "waiting" {
					r.begin(t)
				}
			}
		}
		r.pumpReceiver(rank)
	}
}

func (r *runner) pumpReceiver(rank int) {
	p := &r.controllers[rank]
	if p.Next >= len(r.reads[rank]) {
		return
	}
	current := r.reads[rank][p.Next]
	if !current.demanded {
		current.demanded = true
		current.demand = r.now
		r.log("demand", current)
		if current.speculative && current.state == "active" {
			r.result.Ranks[rank].LatePrefetch++
		}
	}
	limit := len(r.reads[rank]) - 1
	if r.config.Policy == "lookahead" {
		limit = p.Next + min(r.config.PrefetchDistance, len(r.reads[rank])-1-p.Next)
	} else if r.config.Policy == "demand" {
		limit = p.Next
	}
	for index := p.Next; index <= limit; index++ {
		if r.readActive[rank] >= r.config.DMAChannels {
			break
		}
		t := r.reads[rank][index]
		if t.state != "available" {
			continue
		}
		r.tryRead(rank, index, current)
	}
	if r.compute[rank] == nil && (current.state == "hbm" || (current.direct && current.state == "direct-ready")) {
		r.beginCompute(current)
	}
}

func (r *runner) inflightSpec(rank int) int {
	count := 0
	for _, t := range r.reads[rank] {
		if t.speculative && t.state == "active" {
			count++
		}
	}
	return count
}
func (r *runner) beginCompute(t *task) {
	if r.config.Functional {
		if !bytes.Equal(t.data, r.source(t.producer, t.location.Chunk)) {
			r.err = fmt.Errorf("payload mismatch rank %d producer %d chunk %d", t.rank, t.producer, t.chunk)
			return
		}
		if r.config.Workload == "reducescatter" {
			acc, ok := r.reduceData[t.rank][t.chunk]
			if !ok || len(acc) != len(t.data) {
				r.err = fmt.Errorf("reduce accumulator missing rank %d chunk %d", t.rank, t.chunk)
				return
			}
			for i := range acc {
				acc[i] ^= t.data[i]
			}
		} else {
			t.digest = sha256.Sum256(t.data)
		}
	}
	t.state = "compute"
	r.compute[t.rank] = t
	if r.config.Workload == "reducescatter" {
		r.result.Ranks[t.rank].ReductionContributions++
	}
	if t.direct {
		t.usedDirect = true
		r.result.Ranks[t.rank].DirectAccesses++
	} else {
		t.usedStage = true
		r.result.Ranks[t.rank].StagedAccesses++
		r.controllers[t.rank].Slots[t.slot].state = InUse
	}
	m := &r.result.Ranks[t.rank]
	m.DataStallNS += r.now - t.demand
	if t.speculative {
		m.UsefulPrefetch++
		if t.complete < t.demand {
			m.PrefetchBeforeDemand++
		}
	}
	r.log("compute-start", t)
	r.schedule(r.now+float64(r.config.ComputeNS), "compute", t, nil, 0)
}
func (r *runner) endCompute(t *task) {
	r.log("compute-end", t)
	t.access++
	r.compute[t.rank] = nil
	if t.access < t.reuse {
		t.demand = r.now
		if t.direct {
			if r.config.Tiering == "promote" && t.access >= r.config.PromotionThreshold {
				t.promote = true
			}
			t.state = "available"
		} else {
			t.state = "hbm"
		}
		return
	}
	t.state = "consumed"
	t.data = nil
	if !t.direct {
		p := &r.controllers[t.rank]
		r.hbmInUse[t.rank] -= p.Slots[t.slot].bytes
		p.release(t.slot)
		r.log("slot-free", t)
	}
	r.controllers[t.rank].Next++
	r.consumed++
}
func (r *runner) readCount() int {
	n := 0
	for _, tasks := range r.reads {
		n += len(tasks)
	}
	return n
}

// predict uses max-min fair fluid sharing of payload bandwidth. Each active
// flow simultaneously consumes switch, device and GPU directional budgets, plus
// the optional device aggregate budget. Startup occupies only a DMA channel.
func (r *runner) predict() {
	r.version++
	var active []*flow
	var keys [][]int
	capacities := []float64{r.config.SwitchBPS / 1e9}
	for range r.config.Devices {
		aggregate := r.config.DeviceAggregateBPS
		if aggregate == 0 {
			aggregate = r.config.ReadBPS + r.config.WriteBPS
		}
		capacities = append(capacities, r.config.ReadBPS/1e9, r.config.WriteBPS/1e9, aggregate/1e9)
	}
	gpuBase := len(capacities)
	for range r.config.Ranks {
		capacities = append(capacities, r.config.GPUReadBPS/1e9, r.config.GPUWriteBPS/1e9)
	}
	for _, f := range r.flows {
		if !f.eligible {
			continue
		}
		active = append(active, f)
		device := f.task.location.Fragments[f.fragment].Device
		direction := 0
		if f.task.write {
			direction = 1
		}
		keys = append(keys, []int{0, 1 + 3*device + direction, 1 + 3*device + 2, gpuBase + 2*f.task.rank + direction})
	}
	rates := fairRates(capacities, keys)
	next := math.Inf(1)
	for i, f := range active {
		f.rate = rates[i]
		next = min(next, f.left/f.rate)
	}
	if len(active) > 0 {
		r.schedule(r.now+max(0.001, next), "service", nil, nil, r.version)
	}
}

// fairRates progressively fills unfrozen flows, freezing every flow that touches
// a saturated resource. Slice order ensures deterministic arbitration.
func fairRates(capacity []float64, keys [][]int) []float64 {
	residual := append([]float64(nil), capacity...)
	rates := make([]float64, len(keys))
	frozen := make([]bool, len(keys))
	left := len(keys)
	for left > 0 {
		users := resourceUsers(keys, frozen, len(capacity))
		delta := math.Inf(1)
		bottleneck := -1
		for key, n := range users {
			if n > 0 && residual[key]/float64(n) < delta {
				delta = residual[key] / float64(n)
				bottleneck = key
			}
		}
		for i := range keys {
			if !frozen[i] {
				rates[i] += delta
			}
		}
		for key, n := range users {
			residual[key] = max(0, residual[key]-delta*float64(n))
		}
		left -= freezeFlows(keys, frozen, residual, capacity, bottleneck)
	}
	return rates
}
func resourceUsers(keys [][]int, frozen []bool, n int) []int {
	users := make([]int, n)
	for i, resources := range keys {
		if !frozen[i] {
			for _, key := range resources {
				users[key]++
			}
		}
	}
	return users
}

func (r *runner) finish() {
	duration := r.now
	r.result.EndToEndNS = duration
	checksum := sha256.New()
	for rank := range r.config.Ranks {
		r.finishRank(rank, duration, checksum)
	}
	r.finishDevices(duration)
	r.result.PayloadVerified = r.config.Functional
	if r.config.Functional {
		r.result.OutputSHA256 = hex.EncodeToString(checksum.Sum(nil))
	}
}

func (r *runner) finishRank(rank int, duration float64, checksum hash.Hash) {
	p := &r.controllers[rank]
	m := &r.result.Ranks[rank]
	m.IdleNS = duration - m.ComputeNS
	if duration > 0 {
		m.DMAUtilization = r.dmaArea[rank] / (float64(2*r.config.DMAChannels) * duration)
		m.MeanStagingSlots = r.slotArea[rank] / duration
		m.MeanStagingBytes = r.byteArea[rank] / duration
	}
	if m.ComputeNS > 0 {
		m.OverlapFraction = m.OverlapNS / m.ComputeNS
	}
	if m.RemoteChunks > 0 {
		m.PrefetchHitRate = float64(m.PrefetchBeforeDemand) / float64(m.RemoteChunks)
	}
	m.PeakStagingSlots = p.PeakSlots
	m.PeakStagingBytes = p.PeakBytes
	m.PeakHBMBytes = r.hbmPeak[rank]
	if duration > 0 {
		m.MeanHBMBytes = r.hbmArea[rank] / duration
		if r.config.HBMBytes > 0 {
			m.HBMUtilization = m.MeanHBMBytes / float64(r.config.HBMBytes)
		}
	}
	for _, t := range r.reads[rank] {
		if t.usedDirect {
			m.DirectChunks++
		}
		if t.usedStage {
			m.StagedChunks++
		}
	}
	m.WastedPrefetch = m.PrefetchIssued - m.UsefulPrefetch
	// Canonical order is independent of completion ordering. The digest represents
	// verified remote chunk payloads, not a native NCCL receive-buffer layout.
	if r.config.Functional {
		if r.config.Workload == "reducescatter" {
			start, end := reduceShard(rank, int(r.plan.Count()), r.config.Ranks)
			for index := uint64(start); index < uint64(end); index++ {
				acc := r.reduceData[rank][index]
				_, _ = checksum.Write(acc)
				m.ReducedChunks++
			}
		} else {
			for _, t := range r.reads[rank] {
				_, _ = checksum.Write(t.digest[:])
			}
		}
	}
}

func (r *runner) finishDevices(duration float64) {
	total := uint64(0)
	for i := range r.result.Devices {
		d := &r.result.Devices[i]
		total += d.ReadBytes + d.WriteBytes
		if duration > 0 {
			seconds := duration / 1e9
			d.ReadUtilization = float64(d.ReadBytes) / (r.config.ReadBPS * seconds)
			d.WriteUtilization = float64(d.WriteBytes) / (r.config.WriteBPS * seconds)
			if r.config.DeviceAggregateBPS > 0 {
				d.AggregateUtilization = float64(d.ReadBytes+d.WriteBytes) / (r.config.DeviceAggregateBPS * seconds)
			}
		}
	}
	if duration > 0 {
		r.result.SwitchUtilization = float64(total) / (r.config.SwitchBPS * duration / 1e9)
	}
}

func reduceShard(rank, chunks, ranks int) (int, int) {
	return rank * chunks / ranks, (rank + 1) * chunks / ranks
}

func (r *runner) makeReads(rank int) {
	c := r.config
	plan := r.plan
	layout := r.layout
	if c.Workload == "reducescatter" {
		start, end := reduceShard(rank, int(plan.Count()), c.Ranks)
		r.reduceData[rank] = make(map[uint64][]byte)
		order, _ := bench.RemotePublicationOrder(rank, c.Ranks)
		for index := uint64(start); index < uint64(end); index++ {
			chunk, _ := plan.Chunk(index)
			r.reduceData[rank][index] = r.source(rank, chunk)
			for _, producer := range order {
				location, _ := layout.RankChunk(producer, chunk)
				r.reads[rank] = append(r.reads[rank], &task{rank: rank, producer: producer, chunk: index,
					location: location, state: "waiting", slot: -1, reuse: c.reuseFor(index)})
			}
		}
		return
	}
	if c.Workload == "allgather" || rank == 1 {
		order, _ := bench.RemotePublicationOrder(rank, c.Ranks)
		if c.Workload == "producer_consumer" {
			order = []int{0}
		}
		for index := uint64(0); index < plan.Count(); index++ {
			reuse := c.reuseFor(index)
			for _, producer := range order {
				chunk, _ := plan.Chunk(index)
				location, _ := layout.RankChunk(producer, chunk)
				r.reads[rank] = append(r.reads[rank], &task{rank: rank, producer: producer, chunk: index,
					location: location, state: "waiting", slot: -1,
					direct: c.Tiering == "direct" || c.Tiering == "promote" ||
						(c.Tiering == "reuse" && reuse <= c.PromotionThreshold) ||
						(c.Tiering == "oracle" && reuse == 1),
					reuse: reuse})
			}
		}
	}
}

func freezeFlows(keys [][]int, frozen []bool, residual, capacity []float64, bottleneck int) int {
	count := 0
	for i, resources := range keys {
		if frozen[i] {
			continue
		}
		for _, key := range resources {
			if key == bottleneck || residual[key] <= capacity[key]*1e-12 {
				frozen[i] = true
				count++
				break
			}
		}
	}
	return count
}

func (r *runner) beginRead(t *task) {
	if t.speculative {
		r.result.Ranks[t.rank].PrefetchIssued++
	}
	r.begin(t)
}

func (r *runner) tryRead(rank, index int, current *task) {
	p := &r.controllers[rank]
	t := r.reads[rank][index]
	future := index > p.Next
	if future && r.config.Policy == "lookahead" && r.inflightSpec(rank) >= r.config.MaxInflightPrefetches {
		return
	}
	t.speculative = future && r.config.Policy == "lookahead"
	if t.direct && !t.promote {
		t.usedDirect = true
		r.beginRead(t)
		return
	}
	if !r.tryStageRead(rank, index, t, current, future) {
		return
	}
}

// tryStageRead starts a staged read, or falls back to direct when HBM cannot
// hold the chunk. It returns false only when a non-promotion request should wait
// for a staging slot to become free.
func (r *runner) tryStageRead(rank, index int, t, current *task, future bool) bool {
	p := &r.controllers[rank]
	// A stage or promotion needs HBM residency in addition to a staging slot.
	reserve := uint64(0)
	if future && current.slot < 0 && !current.direct {
		if len(p.Slots)-p.occupied() <= 1 {
			return false
		}
		reserve = current.location.Chunk.Size
	}
	if r.hbmInUse[rank]+t.location.Chunk.Size > r.config.HBMBytes {
		if !t.direct || t.promote {
			r.result.Ranks[rank].CapacityFallbacks++
		}
		t.promote = false
		t.direct = true
		t.usedDirect = true
		r.beginRead(t)
		return true
	}
	capacity := r.config.StagingBytes
	if r.config.Policy == "eager" {
		capacity = math.MaxUint64
	}
	slot := p.allocate(index, t.location.Chunk.Size, capacity, reserve)
	if slot < 0 {
		if t.promote {
			r.result.Ranks[rank].CapacityFallbacks++
			t.promote = false
			t.direct = true
			t.usedDirect = true
			r.beginRead(t)
			return true
		}
		return false
	}
	t.slot = slot
	t.direct = false
	t.usedStage = true
	if t.promote {
		t.promote = false
		r.result.Ranks[rank].Promotions++
	}
	r.hbmInUse[rank] += t.location.Chunk.Size
	r.hbmPeak[rank] = max(r.hbmPeak[rank], r.hbmInUse[rank])
	r.beginRead(t)
	return true
}
