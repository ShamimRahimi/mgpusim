package cxlccl

import (
	"errors"
	"fmt"
	"sync"

	"github.com/sarchlab/akita/v5/mem"
)

// ErrNotReady means the producer has not signaled a chunk's doorbell yet.
var ErrNotReady = errors.New("CXL chunk is not ready")

// Pool models chunk publication and consumption in shared CXL storage.
// All participants in an operation must use the same Pool instance.
type Pool struct {
	mu       sync.Mutex
	layout   Layout
	storage  *mem.Storage
	written  map[uint64]uint64
	signaled map[uint64]bool
}

// DeviceCount returns the number of independently addressed CXL devices.
func (pool *Pool) DeviceCount() int {
	return pool.layout.config.DeviceCount
}

// BlockBytes returns the maximum payload size of one chunk.
func (pool *Pool) BlockBytes() uint64 {
	return pool.layout.config.BlockBytes
}

// IsReady reports the physical doorbell state for a block.
func (pool *Pool) IsReady(location Location) (bool, error) {
	pool.mu.Lock()
	defer pool.mu.Unlock()

	if err := pool.layout.validateLocation(location); err != nil {
		return false, err
	}
	status, err := pool.storage.Read(location.DoorbellAddress, 1)
	if err != nil {
		return false, err
	}
	return status[0] == 1, nil
}

// NewPool attaches a layout to storage with a zeroed doorbell region.
func NewPool(layout Layout, storage *mem.Storage) (*Pool, error) {
	if layout.config.DeviceCount == 0 {
		return nil, fmt.Errorf("layout must be created with NewLayout")
	}
	if storage == nil {
		return nil, fmt.Errorf("storage must not be nil")
	}
	poolBytes := uint64(layout.config.DeviceCount) * layout.config.DeviceBytes
	if storage.Capacity() < poolBytes {
		return nil, fmt.Errorf("storage capacity %d is smaller than pool size %d", storage.Capacity(), poolBytes)
	}
	return &Pool{
		layout:   layout,
		storage:  storage,
		written:  make(map[uint64]uint64),
		signaled: make(map[uint64]bool),
	}, nil
}

// WriteBlock copies a chunk to the pool without making it visible to readers.
// SignalReady must be called after the data write completes.
func (pool *Pool) WriteBlock(location Location, data []byte) error {
	pool.mu.Lock()
	defer pool.mu.Unlock()

	if err := pool.layout.validateLocation(location); err != nil {
		return err
	}
	if len(data) == 0 || uint64(len(data)) > pool.layout.config.BlockBytes {
		return fmt.Errorf("chunk size %d is outside (0, %d]", len(data), pool.layout.config.BlockBytes)
	}
	if _, exists := pool.written[location.PoolAddress]; exists {
		return fmt.Errorf("chunk at address %d has already been written", location.PoolAddress)
	}
	status, err := pool.storage.Read(location.DoorbellAddress, 1)
	if err != nil {
		return err
	}
	if status[0] != 0 {
		return fmt.Errorf("doorbell at address %d must be stale before writing", location.DoorbellAddress)
	}
	if err := pool.storage.Write(location.PoolAddress, data); err != nil {
		return err
	}
	pool.written[location.PoolAddress] = uint64(len(data))
	return nil
}

// SignalReady publishes a completed write through its doorbell.
func (pool *Pool) SignalReady(location Location) error {
	pool.mu.Lock()
	defer pool.mu.Unlock()

	if err := pool.layout.validateLocation(location); err != nil {
		return err
	}
	if _, exists := pool.written[location.PoolAddress]; !exists {
		return fmt.Errorf("chunk at address %d has not been written", location.PoolAddress)
	}
	if pool.signaled[location.DoorbellAddress] {
		return fmt.Errorf("doorbell at address %d is already ready", location.DoorbellAddress)
	}
	if err := pool.storage.Write(location.DoorbellAddress, []byte{1}); err != nil {
		return err
	}
	pool.signaled[location.DoorbellAddress] = true
	return nil
}

// ReadBlock returns a chunk only after its doorbell is ready.
func (pool *Pool) ReadBlock(location Location, size uint64) ([]byte, error) {
	pool.mu.Lock()
	defer pool.mu.Unlock()

	if err := pool.layout.validateLocation(location); err != nil {
		return nil, err
	}
	if size == 0 || size > pool.layout.config.BlockBytes {
		return nil, fmt.Errorf("read size %d is outside (0, %d]", size, pool.layout.config.BlockBytes)
	}
	status, err := pool.storage.Read(location.DoorbellAddress, 1)
	if err != nil {
		return nil, err
	}
	if status[0] != 1 {
		return nil, ErrNotReady
	}
	if size > pool.written[location.PoolAddress] {
		return nil, fmt.Errorf("read size %d exceeds published chunk size", size)
	}
	return pool.storage.Read(location.PoolAddress, size)
}

// Reset returns the doorbells used in this operation to the stale state.
// It must be called only after all participants have finished reading.
func (pool *Pool) Reset() error {
	pool.mu.Lock()
	defer pool.mu.Unlock()

	for address := range pool.signaled {
		if err := pool.storage.Write(address, []byte{0}); err != nil {
			return err
		}
	}
	clear(pool.written)
	clear(pool.signaled)
	return nil
}
