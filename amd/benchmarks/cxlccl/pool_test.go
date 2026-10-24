package cxlccl

import (
	"bytes"
	"errors"
	"testing"

	"github.com/sarchlab/akita/v5/mem"
)

func newTestPool(t *testing.T) (*Pool, Layout) {
	t.Helper()
	config := Config{
		DeviceCount: 3, RankCount: 3, DeviceBytes: 64, DoorbellBytes: 16,
		DoorbellEntryBytes: 2, BlockBytes: 8,
	}
	layout, err := NewLayout(config)
	if err != nil {
		t.Fatal(err)
	}
	pool, err := NewPool(layout, mem.NewStorage(3*64))
	if err != nil {
		t.Fatal(err)
	}
	return pool, layout
}

func TestPoolBroadcastChunks(t *testing.T) {
	pool, layout := newTestPool(t)
	source := []byte("abcdefghijklmnopqrstuvwxyz1234")
	outputs := make([][]byte, 2)
	for i := range outputs {
		outputs[i] = make([]byte, len(source))
	}

	for blockID := uint64(0); blockID < (uint64(len(source))+7)/8; blockID++ {
		location, err := layout.SharedBlock(blockID)
		if err != nil {
			t.Fatal(err)
		}
		start := blockID * 8
		end := min(start+8, uint64(len(source)))
		chunk := source[start:end]
		if err := pool.WriteBlock(location, chunk); err != nil {
			t.Fatal(err)
		}
		if _, err := pool.ReadBlock(location, uint64(len(chunk))); !errors.Is(err, ErrNotReady) {
			t.Fatalf("block %d readable before signal: %v", blockID, err)
		}
		if err := pool.SignalReady(location); err != nil {
			t.Fatal(err)
		}
		for _, output := range outputs {
			data, err := pool.ReadBlock(location, uint64(len(chunk)))
			if err != nil {
				t.Fatal(err)
			}
			copy(output[start:end], data)
		}
	}
	for rank, output := range outputs {
		if !bytes.Equal(output, source) {
			t.Errorf("receiver %d got %q, want %q", rank+1, output, source)
		}
	}
}

func TestPoolRejectsEarlySignalAndOversizedReads(t *testing.T) {
	pool, layout := newTestPool(t)
	location, err := layout.SharedBlock(0)
	if err != nil {
		t.Fatal(err)
	}
	if err := pool.SignalReady(location); err == nil {
		t.Fatal("expected signal before write to fail")
	}
	if err := pool.WriteBlock(location, []byte("abc")); err != nil {
		t.Fatal(err)
	}
	if err := pool.SignalReady(location); err != nil {
		t.Fatal(err)
	}
	if _, err := pool.ReadBlock(location, 4); err == nil {
		t.Fatal("expected read beyond published data to fail")
	}
	if err := pool.SignalReady(location); err == nil {
		t.Fatal("expected duplicate signal to fail")
	}
	if err := pool.WriteBlock(location, []byte("def")); err == nil {
		t.Fatal("expected duplicate write to fail")
	}
}

func TestPoolResetAllowsReuse(t *testing.T) {
	pool, layout := newTestPool(t)
	location, err := layout.SharedBlock(0)
	if err != nil {
		t.Fatal(err)
	}
	if err := pool.WriteBlock(location, []byte("old")); err != nil {
		t.Fatal(err)
	}
	if err := pool.SignalReady(location); err != nil {
		t.Fatal(err)
	}
	if err := pool.Reset(); err != nil {
		t.Fatal(err)
	}
	if _, err := pool.ReadBlock(location, 3); !errors.Is(err, ErrNotReady) {
		t.Fatalf("expected stale doorbell after reset, got %v", err)
	}
	if err := pool.WriteBlock(location, []byte("new")); err != nil {
		t.Fatal(err)
	}
	if err := pool.SignalReady(location); err != nil {
		t.Fatal(err)
	}
	data, err := pool.ReadBlock(location, 3)
	if err != nil || string(data) != "new" {
		t.Fatalf("reused block: got %q, %v", data, err)
	}
}

func TestPoolValidation(t *testing.T) {
	pool, layout := newTestPool(t)
	if _, err := NewPool(layout, nil); err == nil {
		t.Fatal("expected nil storage to fail")
	}
	if _, err := NewPool(layout, mem.NewStorage(63)); err == nil {
		t.Fatal("expected undersized storage to fail")
	}
	location, err := layout.SharedBlock(0)
	if err != nil {
		t.Fatal(err)
	}
	location.PoolAddress++
	if err := pool.WriteBlock(location, []byte("bad")); err == nil {
		t.Fatal("expected malformed location to fail")
	}
}

func TestPoolRejectsStaleReadyDoorbell(t *testing.T) {
	pool, layout := newTestPool(t)
	location, err := layout.SharedBlock(0)
	if err != nil {
		t.Fatal(err)
	}
	if err := pool.storage.Write(location.DoorbellAddress, []byte{1}); err != nil {
		t.Fatal(err)
	}
	if err := pool.WriteBlock(location, []byte("new")); err == nil {
		t.Fatal("expected write with stale READY doorbell to fail")
	}
}

func TestPoolRankExclusiveWrites(t *testing.T) {
	pool, layout := newTestPool(t)
	for rank := 0; rank < 3; rank++ {
		location, err := layout.RankBlock(rank, 0)
		if err != nil {
			t.Fatal(err)
		}
		data := []byte{byte(rank + 1)}
		if err := pool.WriteBlock(location, data); err != nil {
			t.Fatal(err)
		}
		if err := pool.SignalReady(location); err != nil {
			t.Fatal(err)
		}
	}
	for rank := 0; rank < 3; rank++ {
		location, err := layout.RankBlock(rank, 0)
		if err != nil {
			t.Fatal(err)
		}
		data, err := pool.ReadBlock(location, 1)
		if err != nil {
			t.Fatal(err)
		}
		if data[0] != byte(rank+1) {
			t.Errorf("rank %d read %d, want %d", rank, data[0], rank+1)
		}
	}
}
