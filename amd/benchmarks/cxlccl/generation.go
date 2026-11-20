package cxlccl

import (
	"errors"
	"fmt"
	"math"
	"sync"

	"github.com/sarchlab/akita/v5/mem"
)

// ErrGeneration identifies an operation from an earlier collective iteration.
var ErrGeneration = errors.New("CXL chunk generation mismatch")

type chunkProgress struct {
	written []bool
	ready   bool
}

// ChunkPool adds independently partitioned chunks and generation checking to
// the existing placement and sparse-storage model. It has separate storage
// ownership from legacy Pool: block and chunk Doorbell protocols cannot mix.
// Timing and DMA leases belong to the timed scheduler, not this functional layer.
type ChunkPool struct {
	mu         sync.Mutex
	layout     Layout
	plan       ChunkPlan
	storage    *mem.Storage
	generation uint64
	progress   map[[2]uint64]*chunkProgress
}

// NewChunkPool validates every rank's last chunk without allocating payloads.
// Backing storage must have zeroed Doorbells (fresh sparse storage is sufficient).
func NewChunkPool(layout Layout, plan ChunkPlan, storage *mem.Storage) (*ChunkPool, error) {
	if plan.Count() == 0 {
		return nil, fmt.Errorf("uninitialized chunk plan")
	}
	if _, err := NewPool(layout, storage); err != nil {
		return nil, err
	}
	last, err := plan.Chunk(plan.Count() - 1)
	if err != nil {
		return nil, err
	}
	for rank := range layout.config.RankCount {
		if _, err := layout.RankChunk(rank, last); err != nil {
			return nil, err
		}
	}
	return &ChunkPool{layout: layout, plan: plan, storage: storage,
		progress: make(map[[2]uint64]*chunkProgress)}, nil
}

// Generation returns the current iteration identity, initially zero.
func (pool *ChunkPool) Generation() uint64 {
	pool.mu.Lock()
	defer pool.mu.Unlock()
	return pool.generation
}

func (pool *ChunkPool) location(generation uint64, rank int, index uint64) (ChunkLocation, error) {
	if generation != pool.generation {
		return ChunkLocation{}, ErrGeneration
	}
	chunk, err := pool.plan.Chunk(index)
	if err != nil {
		return ChunkLocation{}, err
	}
	return pool.layout.RankChunk(rank, chunk)
}

// WriteFragment completes one data write without publishing the chunk. A chunk
// becomes publishable only when every fragment has completed exactly once.
func (pool *ChunkPool) WriteFragment(generation uint64, rank int, index uint64, fragment int, data []byte) error {
	pool.mu.Lock()
	defer pool.mu.Unlock()
	location, err := pool.location(generation, rank, index)
	if err != nil {
		return err
	}
	if fragment < 0 || fragment >= len(location.Fragments) {
		return fmt.Errorf("invalid fragment %d", fragment)
	}
	part := location.Fragments[fragment]
	if uint64(len(data)) != part.Size {
		return fmt.Errorf("fragment requires %d bytes, got %d", part.Size, len(data))
	}
	key := [2]uint64{uint64(rank), index}
	progress := pool.progress[key]
	if progress == nil {
		status, readErr := pool.storage.Read(location.DoorbellAddress, 1)
		if readErr != nil {
			return readErr
		}
		if status[0] != 0 {
			return fmt.Errorf("Doorbell must be STALE before publication")
		}
		progress = &chunkProgress{written: make([]bool, len(location.Fragments))}
		pool.progress[key] = progress
	}
	if progress.ready || progress.written[fragment] {
		return fmt.Errorf("duplicate chunk fragment write")
	}
	if err := pool.storage.Write(part.PoolAddress, data); err != nil {
		return err
	}
	progress.written[fragment] = true
	return nil
}

// Publish completes the globally visible READY update. The timed caller must
// invoke it only after the modeled Doorbell flush completes.
func (pool *ChunkPool) Publish(generation uint64, rank int, index uint64) error {
	pool.mu.Lock()
	defer pool.mu.Unlock()
	location, err := pool.location(generation, rank, index)
	if err != nil {
		return err
	}
	progress := pool.progress[[2]uint64{uint64(rank), index}]
	if progress == nil || progress.ready {
		return fmt.Errorf("chunk is unwritten or already published")
	}
	for _, written := range progress.written {
		if !written {
			return fmt.Errorf("chunk has incomplete fragment writes")
		}
	}
	if err := pool.storage.Write(location.DoorbellAddress, []byte{1}); err != nil {
		return err
	}
	progress.ready = true
	return nil
}

// ReadFragment rejects STALE data and earlier-generation requests. It returns
// an owned byte slice through the existing storage API.
func (pool *ChunkPool) ReadFragment(generation uint64, rank int, index uint64, fragment int) ([]byte, error) {
	pool.mu.Lock()
	defer pool.mu.Unlock()
	location, err := pool.location(generation, rank, index)
	if err != nil {
		return nil, err
	}
	if fragment < 0 || fragment >= len(location.Fragments) {
		return nil, fmt.Errorf("invalid fragment %d", fragment)
	}
	progress := pool.progress[[2]uint64{uint64(rank), index}]
	if progress == nil || !progress.ready {
		return nil, ErrNotReady
	}
	part := location.Fragments[fragment]
	return pool.storage.Read(part.PoolAddress, part.Size)
}

// NextGeneration clears published Doorbells after the scheduler has drained all
// readers and DMA. It does not itself detect scheduler activity. Passing the
// expected generation prevents an old controller from resetting a new iteration.
func (pool *ChunkPool) NextGeneration(expected uint64) error {
	pool.mu.Lock()
	defer pool.mu.Unlock()
	if expected != pool.generation {
		return ErrGeneration
	}
	if pool.generation == math.MaxUint64 {
		return fmt.Errorf("generation overflow")
	}
	for key := range pool.progress {
		location, err := pool.location(expected, int(key[0]), key[1])
		if err != nil {
			return err
		}
		if err := pool.storage.Write(location.DoorbellAddress, []byte{0}); err != nil {
			return err
		}
	}
	clear(pool.progress)
	pool.generation++
	return nil
}
