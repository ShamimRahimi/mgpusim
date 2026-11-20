package cxlccl

import (
	"math"
	"testing"
)

func TestChunkPlanBoundaries(t *testing.T) {
	tests := []struct {
		name   string
		config ChunkConfig
		want   []Chunk
	}{
		{"balanced count", ChunkConfig{MessageBytes: 10, ChunkCount: 3},
			[]Chunk{{0, 0, 4}, {1, 4, 3}, {2, 7, 3}}},
		{"fixed size", ChunkConfig{MessageBytes: 10, ChunkBytes: 4},
			[]Chunk{{0, 0, 4}, {1, 4, 4}, {2, 8, 2}}},
		{"size exceeds message", ChunkConfig{MessageBytes: 3, ChunkBytes: 8},
			[]Chunk{{0, 0, 3}}},
		{"one byte per chunk", ChunkConfig{MessageBytes: 3, ChunkCount: 3},
			[]Chunk{{0, 0, 1}, {1, 1, 1}, {2, 2, 1}}},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			plan, err := NewChunkPlan(test.config)
			if err != nil {
				t.Fatal(err)
			}
			if plan.Count() != uint64(len(test.want)) {
				t.Fatalf("count = %d, want %d", plan.Count(), len(test.want))
			}
			for index, want := range test.want {
				got, err := plan.Chunk(uint64(index))
				if err != nil || got != want {
					t.Fatalf("chunk %d = %+v, %v; want %+v", index, got, err, want)
				}
			}
		})
	}
}

func TestChunkPlanRejectsInvalidConfiguration(t *testing.T) {
	for _, config := range []ChunkConfig{
		{},
		{ChunkCount: 1},
		{MessageBytes: 8},
		{MessageBytes: 8, ChunkCount: 2, ChunkBytes: 4},
		{MessageBytes: 8, ChunkCount: 9},
	} {
		if _, err := NewChunkPlan(config); err == nil {
			t.Errorf("accepted invalid configuration %+v", config)
		}
	}
	var zero ChunkPlan
	if _, err := zero.Chunk(0); err == nil {
		t.Fatal("uninitialized plan accepted a chunk")
	}
	plan, err := NewChunkPlan(ChunkConfig{MessageBytes: 8, ChunkCount: 2})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := plan.Chunk(plan.Count()); err == nil {
		t.Fatal("accepted out-of-range chunk")
	}
}

func TestChunkPlanCoversMessageExactly(t *testing.T) {
	// Exercise uneven messages as well as the requested chunk-count sweep.
	for _, message := range []uint64{37, 1 << 30} {
		for _, count := range []uint64{1, 2, 4, 8, 16, 32} {
			plan, err := NewChunkPlan(ChunkConfig{MessageBytes: message, ChunkCount: count})
			if err != nil {
				t.Fatal(err)
			}
			end := uint64(0)
			for index := uint64(0); index < plan.Count(); index++ {
				chunk, chunkErr := plan.Chunk(index)
				if chunkErr != nil || chunk.Offset != end || chunk.Size == 0 || chunk.Size > message-end {
					t.Fatalf("message %d count %d: gap, overlap, or invalid chunk %+v: %v",
						message, count, chunk, chunkErr)
				}
				end += chunk.Size
			}
			if end != message {
				t.Fatalf("covered %d bytes, want %d", end, message)
			}
		}
	}
}

func TestChunkPlanUint64Limits(t *testing.T) {
	for _, config := range []ChunkConfig{
		{MessageBytes: math.MaxUint64, ChunkCount: 2},
		{MessageBytes: math.MaxUint64, ChunkCount: math.MaxUint64},
		{MessageBytes: math.MaxUint64, ChunkBytes: 2},
		{MessageBytes: math.MaxUint64, ChunkBytes: math.MaxUint64},
	} {
		plan, err := NewChunkPlan(config)
		if err != nil {
			t.Fatal(err)
		}
		last, err := plan.Chunk(plan.Count() - 1)
		if err != nil || last.Size == 0 || last.Size != math.MaxUint64-last.Offset {
			t.Fatalf("last chunk for %+v = %+v, %v", config, last, err)
		}
	}
}

func TestChunksAreIndependentOfPlacementBlocks(t *testing.T) {
	layout, err := NewLayout(Config{
		DeviceCount: 2, RankCount: 1, DeviceBytes: 128, DoorbellBytes: 16,
		DoorbellEntryBytes: 1, BlockBytes: 8,
	})
	if err != nil {
		t.Fatal(err)
	}
	plan, err := NewChunkPlan(ChunkConfig{MessageBytes: 24, ChunkCount: 2})
	if err != nil {
		t.Fatal(err)
	}
	first, err := plan.Chunk(0)
	if err != nil || first.Size != 12 {
		t.Fatalf("first chunk = %+v, %v", first, err)
	}
	// One 12-byte chunk covers an entire 8-byte block and part of the next
	// block, which is on a different device. The plan must not change layout.
	block0, err := layout.SharedBlock(0)
	if err != nil {
		t.Fatal(err)
	}
	block1, err := layout.SharedBlock(1)
	if err != nil || block0.Device == block1.Device {
		t.Fatalf("expected distinct placement devices: %+v, %+v, %v", block0, block1, err)
	}
}
