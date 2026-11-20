// Package cxlccl contains the timed transfer path for CXL collectives.
package cxlccl

import (
	"fmt"
	"math"

	"github.com/sarchlab/akita/v5/mem"
	"github.com/sarchlab/akita/v5/mem/vm"
	"github.com/sarchlab/akita/v5/messaging"
	"github.com/sarchlab/akita/v5/modeling"
	"github.com/sarchlab/akita/v5/timing"
	"github.com/sarchlab/mgpusim/v5/amd/benchmarks/cxlccl"
)

// ControlPortName is the port used to submit transfers and receive completions.
const ControlPortName = "Control"

// Direction identifies whether data moves to or from the CXL pool.
type Direction uint8

const (
	// Publish copies GPU data to the pool and then signals the doorbell.
	Publish Direction = iota + 1
	// Consume waits for the doorbell and copies pool data to GPU storage.
	Consume
)

// TransferReq describes a GPU storage transfer for one CXL chunk.
// A zero PID treats GPUAddress as physical; otherwise it is virtual.
type TransferReq struct {
	messaging.MsgMeta
	Direction  Direction
	Location   cxlccl.Location
	PID        vm.PID
	GPUAddress uint64
	Size       uint64
}

// TransferRsp acknowledges a transfer. Error is empty on success.
type TransferRsp struct {
	messaging.MsgMeta
	Error string
}

// Spec controls the simple per-device transfer timing model.
type Spec struct {
	Freq          timing.Freq
	LatencyCycles uint64
	BytesPerCycle uint64
}

// ActiveTransfer is an in-flight request on one CXL device.
type ActiveTransfer struct {
	Request         TransferReq
	Segments        []MemorySegment
	CyclesRemaining uint64
	Valid           bool
}

// MemorySegment captures one page-translated part of a GPU transfer.
type MemorySegment struct {
	PhysicalAddress uint64
	Size            uint64
}

// State holds queued, active, and completed requests.
type State struct {
	Pending []TransferReq
	Active  []ActiveTransfer
	Replies []TransferRsp
}

// Resources connect the transfer engine to GPU and CXL memory.
type Resources struct {
	GPUStorage *mem.Storage
	PageTable  vm.PageTable
	Pool       *cxlccl.Pool
}

// Comp is an Akita simulation component for CXL chunk transfers.
type Comp = modeling.Component[Spec, State, Resources]

// Builder constructs a timed transfer component.
type Builder struct {
	registrar modeling.Registrar
	spec      Spec
	resources Resources
}

// MakeBuilder creates a builder with a 1 GHz clock and a simple timing preset.
func MakeBuilder() Builder {
	return Builder{spec: Spec{Freq: timing.GHz, LatencyCycles: 100, BytesPerCycle: 16}}
}

// WithRegistrar attaches the component to an Akita simulation.
func (builder Builder) WithRegistrar(registrar modeling.Registrar) Builder {
	builder.registrar = registrar
	return builder
}

// WithSpec selects transfer latency and per-device throughput.
func (builder Builder) WithSpec(spec Spec) Builder {
	builder.spec = spec
	return builder
}

// WithResources supplies physical GPU storage and the CXL shared pool.
func (builder Builder) WithResources(resources Resources) Builder {
	builder.resources = resources
	return builder
}

// Build registers the transfer engine and declares its Control port.
// The caller must assign a port instance with AssignPort before use.
func (builder Builder) Build(name string) *Comp {
	if builder.registrar == nil || builder.resources.GPUStorage == nil || builder.resources.Pool == nil {
		panic("cxlccl: registrar, GPU storage, and pool are required")
	}
	if builder.spec.Freq == 0 || builder.spec.BytesPerCycle == 0 {
		panic("cxlccl: frequency and bytes per cycle must be positive")
	}
	comp := modeling.NewBuilder[Spec, State, Resources]().
		WithEngine(builder.registrar.GetEngine()).
		WithFreq(builder.spec.Freq).
		WithSpec(builder.spec).
		WithResources(builder.resources).
		Build(name)
	comp.State.Active = make([]ActiveTransfer, builder.resources.Pool.DeviceCount())
	comp.AddMiddleware(&transferMiddleware{comp: comp})
	comp.DeclarePort(ControlPortName)
	builder.registrar.RegisterComponent(comp)
	return comp
}

type transferMiddleware struct {
	comp *Comp
}

func (middleware *transferMiddleware) Tick() bool {
	progress := middleware.sendReply()
	progress = middleware.advanceTransfers() || progress
	progress = middleware.acceptRequest() || progress
	progress = middleware.startTransfers() || progress
	return progress
}

func (middleware *transferMiddleware) controlPort() messaging.Port {
	return middleware.comp.GetPortByName(ControlPortName)
}

func (middleware *transferMiddleware) sendReply() bool {
	state := &middleware.comp.State
	if len(state.Replies) == 0 || !middleware.controlPort().CanSend() {
		return false
	}
	middleware.controlPort().Send(state.Replies[0])
	state.Replies = state.Replies[1:]
	return true
}

func (middleware *transferMiddleware) acceptRequest() bool {
	msg := middleware.controlPort().RetrieveIncoming()
	if msg == nil {
		return false
	}
	req, ok := msg.(TransferReq)
	if !ok {
		panic(fmt.Sprintf("cxlccl: unsupported message %T", msg))
	}
	middleware.comp.State.Pending = append(middleware.comp.State.Pending, req)
	return true
}

func (middleware *transferMiddleware) advanceTransfers() bool {
	state := &middleware.comp.State
	progress := false
	for device := range state.Active {
		active := &state.Active[device]
		if !active.Valid {
			continue
		}
		active.CyclesRemaining--
		progress = true
		if active.CyclesRemaining == 0 {
			middleware.complete(*active)
			*active = ActiveTransfer{}
		}
	}
	return progress
}

func (middleware *transferMiddleware) startTransfers() bool {
	state := &middleware.comp.State
	progress := false
	for index := 0; index < len(state.Pending); {
		req := state.Pending[index]
		device := req.Location.Device
		if device < 0 || device >= len(state.Active) {
			middleware.reply(req, fmt.Errorf("device %d is outside the pool", device))
			state.Pending = append(state.Pending[:index], state.Pending[index+1:]...)
			progress = true
			continue
		}
		if state.Active[device].Valid {
			index++
			continue
		}
		start, err := middleware.canStart(req)
		if err != nil {
			middleware.reply(req, err)
			state.Pending = append(state.Pending[:index], state.Pending[index+1:]...)
			progress = true
			continue
		}
		if !start {
			index++
			continue
		}
		segments, err := middleware.resolveSegments(req)
		if err != nil {
			middleware.reply(req, err)
			state.Pending = append(state.Pending[:index], state.Pending[index+1:]...)
			progress = true
			continue
		}
		cycles := middleware.comp.Spec().LatencyCycles + (req.Size-1)/middleware.comp.Spec().BytesPerCycle + 1
		state.Active[device] = ActiveTransfer{
			Request: req, Segments: segments, CyclesRemaining: cycles, Valid: true,
		}
		state.Pending = append(state.Pending[:index], state.Pending[index+1:]...)
		progress = true
	}
	return progress
}

func (middleware *transferMiddleware) canStart(req TransferReq) (bool, error) {
	resources := middleware.comp.Resources()
	if req.Size == 0 || req.Size > resources.Pool.BlockBytes() {
		return false, fmt.Errorf("size %d is outside the CXL block", req.Size)
	}
	ready, err := resources.Pool.IsReady(req.Location)
	if err != nil {
		return false, err
	}
	switch req.Direction {
	case Publish:
		if ready {
			return false, fmt.Errorf("CXL doorbell is already ready")
		}
	case Consume:
		if !ready {
			return false, nil
		}
	default:
		return false, fmt.Errorf("unsupported transfer direction %d", req.Direction)
	}
	transferCycles := (req.Size-1)/middleware.comp.Spec().BytesPerCycle + 1
	if transferCycles > math.MaxUint64-middleware.comp.Spec().LatencyCycles {
		return false, fmt.Errorf("transfer duration overflows uint64")
	}
	return true, nil
}

func (middleware *transferMiddleware) resolveSegments(req TransferReq) ([]MemorySegment, error) {
	resources := middleware.comp.Resources()
	if req.Size > uint64(^uint(0)>>1) || req.Size > math.MaxUint64-req.GPUAddress {
		return nil, fmt.Errorf("GPU transfer address or size overflows")
	}
	if req.PID == 0 {
		if req.GPUAddress > resources.GPUStorage.Capacity() ||
			req.Size > resources.GPUStorage.Capacity()-req.GPUAddress {
			return nil, fmt.Errorf("GPU storage range exceeds capacity")
		}
		return []MemorySegment{{PhysicalAddress: req.GPUAddress, Size: req.Size}}, nil
	}
	if resources.PageTable == nil {
		return nil, fmt.Errorf("page table is required for virtual GPU addresses")
	}

	address := req.GPUAddress
	remaining := req.Size
	segments := make([]MemorySegment, 0, 1)
	for remaining > 0 {
		page, found := resources.PageTable.Find(req.PID, address)
		if !found || !page.Valid || address < page.VAddr || address-page.VAddr >= page.PageSize {
			return nil, fmt.Errorf("GPU virtual address %d is not mapped", address)
		}
		pageOffset := address - page.VAddr
		segmentSize := min(remaining, page.PageSize-pageOffset)
		if page.PAddr > math.MaxUint64-pageOffset {
			return nil, fmt.Errorf("GPU physical address overflows")
		}
		physicalAddress := page.PAddr + pageOffset
		if physicalAddress > resources.GPUStorage.Capacity() ||
			segmentSize > resources.GPUStorage.Capacity()-physicalAddress {
			return nil, fmt.Errorf("GPU storage range exceeds capacity")
		}
		segments = append(segments, MemorySegment{PhysicalAddress: physicalAddress, Size: segmentSize})
		address += segmentSize
		remaining -= segmentSize
	}
	return segments, nil
}

func (middleware *transferMiddleware) readGPU(segments []MemorySegment) ([]byte, error) {
	storage := middleware.comp.Resources().GPUStorage
	totalSize := uint64(0)
	for _, segment := range segments {
		totalSize += segment.Size
	}
	result := make([]byte, totalSize)
	offset := uint64(0)
	for _, segment := range segments {
		part, err := storage.Read(segment.PhysicalAddress, segment.Size)
		if err != nil {
			return nil, err
		}
		copy(result[offset:], part)
		offset += segment.Size
	}
	return result, nil
}

func (middleware *transferMiddleware) writeGPU(segments []MemorySegment, data []byte) error {
	storage := middleware.comp.Resources().GPUStorage
	offset := uint64(0)
	for _, segment := range segments {
		if err := storage.Write(segment.PhysicalAddress, data[offset:offset+segment.Size]); err != nil {
			return err
		}
		offset += segment.Size
	}
	return nil
}

func (middleware *transferMiddleware) complete(active ActiveTransfer) {
	req := active.Request
	resources := middleware.comp.Resources()
	var err error
	switch req.Direction {
	case Publish:
		var data []byte
		data, err = middleware.readGPU(active.Segments)
		if err == nil {
			err = resources.Pool.WriteBlock(req.Location, data)
		}
		if err == nil {
			err = resources.Pool.SignalReady(req.Location)
		}
	case Consume:
		var data []byte
		data, err = resources.Pool.ReadBlock(req.Location, req.Size)
		if err == nil {
			err = middleware.writeGPU(active.Segments, data)
		}
	}
	middleware.reply(req, err)
}

func (middleware *transferMiddleware) reply(req TransferReq, err error) {
	response := TransferRsp{MsgMeta: messaging.MsgMeta{
		ID: timing.GetIDGenerator().Generate(), Src: middleware.controlPort().AsRemote(),
		Dst: req.Meta().Src, RspTo: req.Meta().ID,
	}}
	if err != nil {
		response.Error = err.Error()
	}
	middleware.comp.State.Replies = append(middleware.comp.State.Replies, response)
}
