package cxlccl

import "fmt"

// Fragment is the part of a message chunk stored in one placement block.
// MessageOffset and ChunkOffset are logical byte offsets. PoolAddress is physical.
type Fragment struct {
	Device        int    `json:"device"`
	PoolAddress   uint64 `json:"pool_address"`
	MessageOffset uint64 `json:"message_offset"`
	ChunkOffset   uint64 `json:"chunk_offset"`
	Size          uint64 `json:"size"`
}

// ChunkLocation has one semaphore for the whole chunk, independent of how many
// interleaved blocks the chunk spans. Do not mix its Doorbells with legacy
// block-level Pool operations in the same backing storage.
type ChunkLocation struct {
	Rank            int        `json:"rank"`
	Chunk           Chunk      `json:"chunk"`
	DoorbellAddress uint64     `json:"doorbell_address"`
	Fragments       []Fragment `json:"fragments"`
}

// RankChunk maps a chunk within a rank's exclusive device group. The chunk
// index allocates Doorbells round-robin within the group; message byte offsets
// independently select placement blocks. This explicit allocation is a simulator
// abstraction: the paper does not provide a chunk-level Doorbell address formula.
func (layout Layout) RankChunk(rank int, chunk Chunk) (ChunkLocation, error) {
	if chunk.Size == 0 || chunk.Offset > ^uint64(0)-chunk.Size {
		return ChunkLocation{}, fmt.Errorf("chunk range is empty or overflows")
	}
	first, err := layout.RankBlock(rank, 0)
	if err != nil {
		return ChunkLocation{}, err
	}
	devices := uint64(layout.config.DeviceCount / layout.config.RankCount)
	entry := chunk.Index / devices
	if entry >= layout.config.DoorbellBytes/layout.config.DoorbellEntryBytes {
		return ChunkLocation{}, fmt.Errorf("chunk %d exceeds reserved Doorbell capacity", chunk.Index)
	}
	device := uint64(first.Device) + chunk.Index%devices
	location := ChunkLocation{Rank: rank, Chunk: chunk,
		DoorbellAddress: device*layout.config.DeviceBytes + entry*layout.config.DoorbellEntryBytes}
	end := chunk.Offset + chunk.Size
	// Validate the last block before allocating fragments.
	if _, err = layout.RankBlock(rank, (end-1)/layout.config.BlockBytes); err != nil {
		return ChunkLocation{}, err
	}
	for offset := chunk.Offset; offset < end; {
		block, blockErr := layout.RankBlock(rank, offset/layout.config.BlockBytes)
		if blockErr != nil {
			return ChunkLocation{}, blockErr
		}
		within := offset % layout.config.BlockBytes
		size := min(end-offset, layout.config.BlockBytes-within)
		location.Fragments = append(location.Fragments, Fragment{
			Device: block.Device, PoolAddress: block.PoolAddress + within,
			MessageOffset: offset, ChunkOffset: offset - chunk.Offset, Size: size,
		})
		offset += size
	}
	return location, nil
}

// RemotePublicationOrder returns the cyclic destination order illustrated in
// Figure 6. The local contribution is excluded and must be handled locally.
// Its slice index is a publication ordinal, not a destination rank.
func RemotePublicationOrder(rank, ranks int) ([]int, error) {
	if ranks <= 0 || rank < 0 || rank >= ranks {
		return nil, fmt.Errorf("invalid rank %d of %d", rank, ranks)
	}
	order := make([]int, 0, ranks-1)
	next := rank
	for range ranks - 1 {
		next++
		if next == ranks {
			next = 0
		}
		order = append(order, next)
	}
	return order, nil
}
