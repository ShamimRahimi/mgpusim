package cxlccl

import "fmt"

// ChunkConfig partitions a message independently of device placement blocks.
// Set exactly one of ChunkCount or ChunkBytes. Count mode balances the bytes
// across exactly ChunkCount nonempty chunks; size mode uses ChunkBytes except
// for a possibly shorter final chunk. All sizes are bytes, without unit scaling.
type ChunkConfig struct {
	MessageBytes uint64 `json:"message_bytes"`
	ChunkCount   uint64 `json:"chunk_count"`
	ChunkBytes   uint64 `json:"chunk_bytes"`
}

// Chunk identifies a contiguous range within a logical message. Offset is
// message-relative, not a GPU address or a CXL pool address. A chunk may cross
// placement block boundaries; those must be resolved by the transfer scheduler.
type Chunk struct {
	Index  uint64 `json:"index"`
	Offset uint64 `json:"offset"`
	Size   uint64 `json:"size"`
}

// ChunkPlan describes boundaries without allocating a slice or payload buffer.
// Construct plans through NewChunkPlan. Plans are immutable and safe to share.
type ChunkPlan struct {
	config ChunkConfig
	count  uint64
}

// NewChunkPlan rejects empty messages, ambiguous configuration, and empty chunks.
func NewChunkPlan(config ChunkConfig) (ChunkPlan, error) {
	if config.MessageBytes == 0 {
		return ChunkPlan{}, fmt.Errorf("message size must be positive")
	}
	if (config.ChunkCount == 0) == (config.ChunkBytes == 0) {
		return ChunkPlan{}, fmt.Errorf("set exactly one of chunk count or chunk size")
	}
	count := config.ChunkCount
	if count != 0 {
		if count > config.MessageBytes {
			return ChunkPlan{}, fmt.Errorf("chunk count exceeds message bytes")
		}
	} else {
		// Subtract before dividing to avoid overflowing message + size - 1.
		count = (config.MessageBytes-1)/config.ChunkBytes + 1
	}
	return ChunkPlan{config: config, count: count}, nil
}

// Count returns the number of chunks, or zero for an uninitialized plan.
func (plan ChunkPlan) Count() uint64 {
	return plan.count
}

// Chunk returns one boundary in constant space. Count mode assigns one extra
// byte to each of the first MessageBytes % ChunkCount chunks. The products
// below cannot exceed MessageBytes because index is strictly less than count.
func (plan ChunkPlan) Chunk(index uint64) (Chunk, error) {
	if index >= plan.count {
		return Chunk{}, fmt.Errorf("chunk %d is outside [0, %d)", index, plan.count)
	}
	if plan.config.ChunkBytes != 0 {
		offset := index * plan.config.ChunkBytes
		return Chunk{Index: index, Offset: offset,
			Size: min(plan.config.ChunkBytes, plan.config.MessageBytes-offset)}, nil
	}
	base := plan.config.MessageBytes / plan.count
	remainder := plan.config.MessageBytes % plan.count
	size := base
	if index < remainder {
		size++
	}
	return Chunk{Index: index, Offset: index*base + min(index, remainder), Size: size}, nil
}
