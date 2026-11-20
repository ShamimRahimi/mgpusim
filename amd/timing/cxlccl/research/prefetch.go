package research

// SlotState describes internal HBM allocation; these states do not change the
// two-state Doorbell protocol. A slot remains allocated throughout computation.
type SlotState string

const (
	Free             SlotState = "FREE"
	PrefetchInFlight SlotState = "PREFETCH_IN_FLIGHT"
	ReadyInHBM       SlotState = "READY_IN_HBM"
	InUse            SlotState = "IN_USE"
)

type slot struct {
	state SlotState
	task  int
	bytes uint64
}

// PrefetchController holds compute-aware staging state for one receiver. Each
// read task has a unique producer/chunk identity and can acquire only one slot.
// Next is the demanded/current compute index. Distance and DMA concurrency are
// independent: the latter is enforced by the runner's shared DMA resources.
type PrefetchController struct {
	Next      int
	Slots     []slot
	Bytes     uint64
	PeakBytes uint64
	PeakSlots int
}

func (p *PrefetchController) allocate(task int, size, capacity, reserve uint64) int {
	if p.Bytes > capacity || size > capacity-p.Bytes || reserve > capacity-p.Bytes-size {
		return -1
	}
	for i := range p.Slots {
		if p.Slots[i].state == Free {
			p.Slots[i] = slot{state: PrefetchInFlight, task: task, bytes: size}
			p.Bytes += size
			p.PeakBytes = max(p.PeakBytes, p.Bytes)
			p.PeakSlots = max(p.PeakSlots, p.occupied())
			return i
		}
	}
	return -1
}
func (p *PrefetchController) occupied() int {
	n := 0
	for _, s := range p.Slots {
		if s.state != Free {
			n++
		}
	}
	return n
}
func (p *PrefetchController) release(index int) {
	p.Bytes -= p.Slots[index].bytes
	p.Slots[index] = slot{state: Free, task: -1}
}
