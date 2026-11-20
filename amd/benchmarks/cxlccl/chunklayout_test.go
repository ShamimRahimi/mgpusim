package cxlccl

import (
	"bytes"
	"errors"
	"reflect"
	"testing"

	"github.com/sarchlab/akita/v5/mem"
)

func chunkFixture(t *testing.T) (Layout, ChunkPlan, *ChunkPool) {
	t.Helper()
	layout, err := NewLayout(Config{DeviceCount: 4, RankCount: 2,
		DeviceBytes: 128, DoorbellBytes: 16, DoorbellEntryBytes: 1, BlockBytes: 8})
	if err != nil {
		t.Fatal(err)
	}
	plan, err := NewChunkPlan(ChunkConfig{MessageBytes: 23, ChunkCount: 3})
	if err != nil {
		t.Fatal(err)
	}
	pool, err := NewChunkPool(layout, plan, mem.NewStorage(512))
	if err != nil {
		t.Fatal(err)
	}
	return layout, plan, pool
}

//nolint:gocognit,funlen // Keep each synchronization scenario and its assertions together.
func TestChunkFragmentsAndGenerationSafety(t *testing.T) {
	layout, plan, pool := chunkFixture(t)
	for generation := uint64(0); generation < 3; generation++ {
		for rank := range 2 {
			var output []byte
			for index := uint64(0); index < plan.Count(); index++ {
				chunk, _ := plan.Chunk(index)
				location, err := layout.RankChunk(rank, chunk)
				if err != nil {
					t.Fatal(err)
				}
				if _, err = pool.ReadFragment(generation, rank, index, 0); !errors.Is(err, ErrNotReady) {
					t.Fatalf("STALE read: %v", err)
				}
				if err = pool.Publish(generation, rank, index); err == nil {
					t.Fatal("early READY")
				}
				for f, fragment := range location.Fragments {
					data := bytes.Repeat([]byte{byte(rank) + byte(generation) + 1}, int(fragment.Size))
					if err = pool.WriteFragment(generation, rank, index, f, data); err != nil {
						t.Fatal(err)
					}
					if err = pool.WriteFragment(generation, rank, index, f, data); err == nil {
						t.Fatal("duplicate write")
					}
					if f+1 < len(location.Fragments) {
						if err = pool.Publish(generation, rank, index); err == nil {
							t.Fatal("partial READY")
						}
					}
				}
				if err = pool.Publish(generation, rank, index); err != nil {
					t.Fatal(err)
				}
				if err = pool.Publish(generation, rank, index); err == nil {
					t.Fatal("duplicate READY")
				}
				for f := range location.Fragments {
					data, readErr := pool.ReadFragment(generation, rank, index, f)
					if readErr != nil {
						t.Fatal(readErr)
					}
					output = append(output, data...)
				}
			}
			want := bytes.Repeat([]byte{byte(rank) + byte(generation) + 1}, 23)
			if !bytes.Equal(output, want) {
				t.Fatalf("rank %d output %v", rank, output)
			}
		}
		if err := pool.NextGeneration(generation); err != nil {
			t.Fatal(err)
		}
		if _, err := pool.ReadFragment(generation, 0, 0, 0); !errors.Is(err, ErrGeneration) {
			t.Fatal(err)
		}
		if err := pool.WriteFragment(generation, 0, 0, 0, []byte("old")); !errors.Is(err, ErrGeneration) {
			t.Fatal(err)
		}
		if err := pool.Publish(generation, 0, 0); !errors.Is(err, ErrGeneration) {
			t.Fatal(err)
		}
		if err := pool.NextGeneration(generation); !errors.Is(err, ErrGeneration) {
			t.Fatal(err)
		}
	}
}

//nolint:gocognit,funlen // Keep each synchronization scenario and its assertions together.
func TestChunkLayoutCrossesBlocksWithoutOverlap(t *testing.T) {
	layout, plan, _ := chunkFixture(t)
	seen := map[uint64]bool{}
	bells := map[uint64]bool{}
	for rank := range 2 {
		for index := uint64(0); index < plan.Count(); index++ {
			chunk, _ := plan.Chunk(index)
			location, err := layout.RankChunk(rank, chunk)
			if err != nil {
				t.Fatal(err)
			}
			if bells[location.DoorbellAddress] {
				t.Fatal("duplicate Doorbell")
			}
			bells[location.DoorbellAddress] = true
			end := uint64(0)
			for _, f := range location.Fragments {
				if f.ChunkOffset != end || f.MessageOffset != chunk.Offset+end {
					t.Fatal("fragment gap")
				}
				if f.Device/2 != rank {
					t.Fatal("wrong rank device")
				}
				for address := f.PoolAddress; address < f.PoolAddress+f.Size; address++ {
					if seen[address] || address%128 < 16 {
						t.Fatal("data overlap or Doorbell overwrite")
					}
					seen[address] = true
				}
				end += f.Size
			}
			if end != chunk.Size {
				t.Fatal("incomplete chunk")
			}
		}
	}
	if len(seen) != 46 {
		t.Fatal("incomplete messages")
	}
}

func TestFigureSixPublicationOrder(t *testing.T) {
	for rank, want := range [][]int{{1, 2, 3}, {2, 3, 0}, {3, 0, 1}, {0, 1, 2}} {
		got, err := RemotePublicationOrder(rank, 4)
		if err != nil || !reflect.DeepEqual(got, want) {
			t.Fatalf("rank %d: %v %v", rank, got, err)
		}
	}
	if _, err := RemotePublicationOrder(2, 2); err == nil {
		t.Fatal("invalid rank accepted")
	}
}
