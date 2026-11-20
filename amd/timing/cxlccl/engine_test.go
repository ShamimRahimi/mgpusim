package cxlccl

import (
	"bytes"
	"testing"

	"github.com/sarchlab/akita/v5/hooking"
	"github.com/sarchlab/akita/v5/mem"
	"github.com/sarchlab/akita/v5/mem/vm"
	"github.com/sarchlab/akita/v5/messaging"
	"github.com/sarchlab/akita/v5/modeling"
	"github.com/sarchlab/akita/v5/simulation"
	"github.com/sarchlab/akita/v5/timing"
	benchcxl "github.com/sarchlab/mgpusim/v5/amd/benchmarks/cxlccl"
	"github.com/sarchlab/mgpusim/v5/amd/samples/runner/emusystem"
)

type noopConnection struct {
	hooking.HookableBase
}

func (connection *noopConnection) Name() string                     { return "NoopConnection" }
func (connection *noopConnection) PlugIn(port messaging.Port)       { port.SetConnection(connection) }
func (connection *noopConnection) Unplug(_ messaging.Port)          {}
func (connection *noopConnection) NotifyAvailable(_ messaging.Port) {}
func (connection *noopConnection) NotifySend()                      {}

type testEngine struct {
	events     *timing.SerialEngine
	pool       *benchcxl.Pool
	layout     benchcxl.Layout
	gpuStorage *mem.Storage
	port       messaging.Port
}

func makeTestEngine(t *testing.T) testEngine {
	t.Helper()
	return makeTestEngineWithMemory(t, mem.NewStorage(128), nil)
}

func makeTestEngineWithMemory(t *testing.T, gpuStorage *mem.Storage, pageTable vm.PageTable) testEngine {
	t.Helper()
	layout, err := benchcxl.NewLayout(benchcxl.Config{
		DeviceCount: 2, RankCount: 2, DeviceBytes: 64, DoorbellBytes: 16,
		DoorbellEntryBytes: 1, BlockBytes: 8,
	})
	if err != nil {
		t.Fatal(err)
	}
	pool, err := benchcxl.NewPool(layout, mem.NewStorage(128))
	if err != nil {
		t.Fatal(err)
	}
	events := timing.NewSerialEngine()
	component := MakeBuilder().
		WithRegistrar(modeling.NewStandaloneRegistrar(events)).
		WithSpec(Spec{Freq: timing.GHz, LatencyCycles: 2, BytesPerCycle: 4}).
		WithResources(Resources{GPUStorage: gpuStorage, PageTable: pageTable, Pool: pool}).
		Build("CXLTransfer")
	port := messaging.NewPort(component, 16, 16, component.Name()+"."+ControlPortName)
	component.AssignPort(ControlPortName, port)
	(&noopConnection{}).PlugIn(port)
	return testEngine{events: events, pool: pool, layout: layout, gpuStorage: gpuStorage, port: port}
}

func (engine testEngine) request(direction Direction, deviceBlock uint64, gpuAddress uint64, size uint64) TransferReq {
	location, _ := engine.layout.SharedBlock(deviceBlock)
	return TransferReq{
		MsgMeta: messaging.MsgMeta{
			ID:  timing.GetIDGenerator().Generate(),
			Src: "GPU.Control",
			Dst: engine.port.AsRemote(),
		},
		Direction: direction, Location: location, GPUAddress: gpuAddress, Size: size,
	}
}

func TestTimedPublishAndConsume(t *testing.T) {
	engine := makeTestEngine(t)
	if err := engine.gpuStorage.Write(0, []byte("abcdefgh")); err != nil {
		t.Fatal(err)
	}
	publish := engine.request(Publish, 0, 0, 8)
	engine.port.Deliver(publish)
	if err := engine.events.RunUntil(4 * 1000); err != nil {
		t.Fatal(err)
	}
	ready, err := engine.pool.IsReady(publish.Location)
	if err != nil || ready {
		t.Fatalf("chunk became ready before transfer completed: ready=%t, err=%v", ready, err)
	}
	if err := engine.events.RunUntil(5 * 1000); err != nil {
		t.Fatal(err)
	}
	ready, err = engine.pool.IsReady(publish.Location)
	if err != nil || !ready {
		t.Fatalf("chunk was not signaled after transfer: ready=%t, err=%v", ready, err)
	}
	if err := engine.events.Run(); err != nil {
		t.Fatal(err)
	}
	response := engine.port.RetrieveOutgoing().(TransferRsp)
	if response.Error != "" || response.RspTo != publish.ID {
		t.Fatalf("publish response: %+v", response)
	}

	consume := engine.request(Consume, 0, 32, 8)
	engine.port.Deliver(consume)
	if err := engine.events.Run(); err != nil {
		t.Fatal(err)
	}
	response = engine.port.RetrieveOutgoing().(TransferRsp)
	if response.Error != "" || response.RspTo != consume.ID {
		t.Fatalf("consume response: %+v", response)
	}
	data, err := engine.gpuStorage.Read(32, 8)
	if err != nil || !bytes.Equal(data, []byte("abcdefgh")) {
		t.Fatalf("GPU destination: data=%q, err=%v", data, err)
	}
}

func TestWaitingReadDoesNotBlockPublisher(t *testing.T) {
	engine := makeTestEngine(t)
	if err := engine.gpuStorage.Write(0, []byte("abcdefgh")); err != nil {
		t.Fatal(err)
	}
	read := engine.request(Consume, 0, 32, 8)
	write := engine.request(Publish, 0, 0, 8)
	engine.port.Deliver(read)
	engine.port.Deliver(write)
	if err := engine.events.Run(); err != nil {
		t.Fatal(err)
	}
	for _, requestID := range []uint64{write.ID, read.ID} {
		response := engine.port.RetrieveOutgoing().(TransferRsp)
		if response.Error != "" || response.RspTo != requestID {
			t.Fatalf("completion for request %d: %+v", requestID, response)
		}
	}
	data, err := engine.gpuStorage.Read(32, 8)
	if err != nil || !bytes.Equal(data, []byte("abcdefgh")) {
		t.Fatalf("waiting read produced %q, %v", data, err)
	}
}

func TestDifferentDevicesTransferInParallel(t *testing.T) {
	engine := makeTestEngine(t)
	if err := engine.gpuStorage.Write(0, []byte("abcdefgh12345678")); err != nil {
		t.Fatal(err)
	}
	first := engine.request(Publish, 0, 0, 8)
	second := engine.request(Publish, 1, 8, 8)
	engine.port.Deliver(first)
	engine.port.Deliver(second)
	if err := engine.events.RunUntil(6 * 1000); err != nil {
		t.Fatal(err)
	}
	for _, location := range []benchcxl.Location{first.Location, second.Location} {
		ready, err := engine.pool.IsReady(location)
		if err != nil || !ready {
			t.Fatalf("device %d transfer did not overlap: ready=%t, err=%v", location.Device, ready, err)
		}
	}
}

func TestSameDeviceTransfersSerialize(t *testing.T) {
	engine := makeTestEngine(t)
	if err := engine.gpuStorage.Write(0, []byte("abcdefgh12345678")); err != nil {
		t.Fatal(err)
	}
	first := engine.request(Publish, 0, 0, 8)
	second := engine.request(Publish, 2, 8, 8)
	engine.port.Deliver(first)
	engine.port.Deliver(second)
	if err := engine.events.RunUntil(6 * 1000); err != nil {
		t.Fatal(err)
	}
	firstReady, err := engine.pool.IsReady(first.Location)
	if err != nil || !firstReady {
		t.Fatalf("first transfer did not finish: ready=%t, err=%v", firstReady, err)
	}
	secondReady, err := engine.pool.IsReady(second.Location)
	if err != nil || secondReady {
		t.Fatalf("same-device transfer finished too early: ready=%t, err=%v", secondReady, err)
	}
	if err := engine.events.RunUntil(9 * 1000); err != nil {
		t.Fatal(err)
	}
	secondReady, err = engine.pool.IsReady(second.Location)
	if err != nil || !secondReady {
		t.Fatalf("second transfer did not finish: ready=%t, err=%v", secondReady, err)
	}
}

func TestTransferRejectsInvalidGPUAddress(t *testing.T) {
	engine := makeTestEngine(t)
	request := engine.request(Publish, 0, 124, 8)
	engine.port.Deliver(request)
	if err := engine.events.Run(); err != nil {
		t.Fatal(err)
	}
	response := engine.port.RetrieveOutgoing().(TransferRsp)
	if response.Error == "" || response.RspTo != request.ID {
		t.Fatalf("expected failed completion for invalid GPU address: %+v", response)
	}
}

func TestVirtualTransferAcrossNoncontiguousPages(t *testing.T) {
	pageTable := vm.NewPageTable(12)
	pageTable.Insert(vm.Page{PID: 1, VAddr: 0x1000, PAddr: 0x4000, PageSize: 4096, Valid: true})
	pageTable.Insert(vm.Page{PID: 1, VAddr: 0x2000, PAddr: 0x8000, PageSize: 4096, Valid: true})
	gpuStorage := mem.NewStorage(0x10000)
	if err := gpuStorage.Write(0x4ffc, []byte("abcd")); err != nil {
		t.Fatal(err)
	}
	if err := gpuStorage.Write(0x8000, []byte("efgh")); err != nil {
		t.Fatal(err)
	}
	engine := makeTestEngineWithMemory(t, gpuStorage, pageTable)
	publish := engine.request(Publish, 0, 0x1ffc, 8)
	publish.PID = 1
	engine.port.Deliver(publish)
	if err := engine.events.Run(); err != nil {
		t.Fatal(err)
	}
	response := engine.port.RetrieveOutgoing().(TransferRsp)
	if response.Error != "" {
		t.Fatal(response.Error)
	}
	data, err := engine.pool.ReadBlock(publish.Location, 8)
	if err != nil || !bytes.Equal(data, []byte("abcdefgh")) {
		t.Fatalf("cross-page data: %q, %v", data, err)
	}
}

func TestTransferWithMGPUSimDriverBuffers(t *testing.T) {
	sim := simulation.MakeBuilder().WithoutMonitoring().Build()
	gpuDriver := emusystem.MakeBuilder().WithSimulation(sim).WithNumGPUs(2).Build()
	gpuDriver.Run()
	defer gpuDriver.Terminate()
	defer sim.Terminate()
	ctx := gpuDriver.Init()
	gpuDriver.SelectGPU(ctx, 1)
	source := gpuDriver.AllocateMemory(ctx, 8)
	gpuDriver.MemCopyH2D(ctx, source, []byte("abcdefgh"))
	gpuDriver.SelectGPU(ctx, 2)
	destination := gpuDriver.AllocateMemory(ctx, 8)
	gpuDriver.WaitForEngineIdle()

	resources := gpuDriver.Resources()
	engine := makeTestEngineWithMemory(t, resources.GlobalStorage, resources.PageTable)
	publish := engine.request(Publish, 0, uint64(source), 8)
	publish.PID = ctx.PID()
	consume := engine.request(Consume, 0, uint64(destination), 8)
	consume.PID = ctx.PID()
	engine.port.Deliver(publish)
	engine.port.Deliver(consume)
	if err := engine.events.Run(); err != nil {
		t.Fatal(err)
	}
	for range 2 {
		response := engine.port.RetrieveOutgoing().(TransferRsp)
		if response.Error != "" {
			t.Fatal(response.Error)
		}
	}
	output := make([]byte, 8)
	gpuDriver.SelectGPU(ctx, 2)
	gpuDriver.MemCopyD2H(ctx, output, destination)
	if !bytes.Equal(output, []byte("abcdefgh")) {
		t.Fatalf("GPU 2 received %q", output)
	}
}
