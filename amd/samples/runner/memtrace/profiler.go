// Package memtrace profiles translated GPU memory accesses and emits the
// per-chunk reuse profile consumed by the CXL-CCL tiering model.
package memtrace

import (
	"bufio"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"sync"

	"github.com/sarchlab/mgpusim/v5/amd/emu"
)

// Profile is a chunked reuse profile derived from observed GPU accesses.
// It is a trace of the modeled kernel, not a CXL hardware measurement.
type Profile struct {
	Source        string            `json:"source_trace"`
	LineBytes     uint64            `json:"line_bytes"`
	Chunks        int               `json:"chunks"`
	Accesses      uint64            `json:"accesses"`
	Reads         uint64            `json:"reads"`
	Writes        uint64            `json:"writes"`
	UniqueLines   int               `json:"unique_lines"`
	MeanReuse     float64           `json:"mean_reuse"`
	MedianReuse   float64           `json:"median_reuse"`
	MaxReuse      uint64            `json:"max_reuse"`
	ReuseCounts   []int             `json:"reuse_counts"`
	ChunkAccesses []uint64          `json:"chunk_accesses"`
	ChunkLines    []uint64          `json:"chunk_lines"`
	Histogram     map[string]uint64 `json:"histogram"`
}

// AccessEvent is one ordered translated memory access in a replay trace.
type AccessEvent struct {
	Index   uint64 `json:"n"`
	Line    uint64 `json:"line"`
	Address uint64 `json:"address"`
	Bytes   uint64 `json:"bytes"`
	Write   bool   `json:"write"`
}

// Profiler accumulates accesses per cache line. It is safe for concurrent use.
type Profiler struct {
	mu            sync.Mutex
	lineBytes     uint64
	lines         map[uint64]uint64
	accesses      uint64
	reads         uint64
	writes        uint64
	events        []AccessEvent
	eventsEnabled bool
	eventsMax     int
	truncated     bool
}

// New creates a profiler for the given line size (normally 64 bytes).
func New(lineBytes uint64) *Profiler {
	if lineBytes == 0 {
		lineBytes = 64
	}
	return &Profiler{lineBytes: lineBytes, lines: make(map[uint64]uint64)}
}

// EnableEvents records ordered accesses up to maxEvents for deterministic
// replay. A non-positive maxEvents defaults to one million events.
func (p *Profiler) EnableEvents(maxEvents int) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if maxEvents <= 0 {
		maxEvents = 1_000_000
	}
	p.eventsEnabled = true
	p.eventsMax = maxEvents
	p.events = make([]AccessEvent, 0, min(maxEvents, 4096))
}

// Record implements emu.MemoryProfiler.
func (p *Profiler) Record(access emu.MemoryAccess) {
	p.mu.Lock()
	defer p.mu.Unlock()
	line := access.Physical / p.lineBytes
	p.lines[line]++
	p.accesses++
	if access.Write {
		p.writes++
	} else {
		p.reads++
	}
	if !p.eventsEnabled {
		return
	}
	if len(p.events) >= p.eventsMax {
		p.truncated = true
		return
	}
	p.events = append(p.events, AccessEvent{
		Index: uint64(len(p.events)), Line: line, Address: access.Physical,
		Bytes: access.Size, Write: access.Write,
	})
}

// WriteEvents writes the ordered access trace as JSON Lines. It does nothing
// when event recording was not enabled and refuses to overwrite an existing file.
func (p *Profiler) WriteEvents(path string) error {
	p.mu.Lock()
	defer p.mu.Unlock()
	if !p.eventsEnabled {
		return nil
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	file, err := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o644)
	if err != nil {
		return err
	}
	writer := bufio.NewWriter(file)
	for _, event := range p.events {
		data, marshalErr := json.Marshal(event)
		if marshalErr != nil {
			_ = file.Close()
			return marshalErr
		}
		if _, writeErr := writer.Write(append(data, '\n')); writeErr != nil {
			_ = file.Close()
			return writeErr
		}
	}
	if err = writer.Flush(); err != nil {
		_ = file.Close()
		return err
	}
	return file.Close()
}

// Write emits a chunked reuse profile. It refuses to overwrite an existing file.
func (p *Profiler) Write(path string, chunks int) error {
	if chunks < 1 {
		return fmt.Errorf("chunks must be positive")
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.accesses == 0 {
		return fmt.Errorf("no memory accesses recorded")
	}
	return writeProfile(path, p.snapshot(chunks))
}

func (p *Profiler) snapshot(chunks int) Profile {
	low, high := ^uint64(0), uint64(0)
	for line := range p.lines {
		low = min(low, line)
		high = max(high, line)
	}
	span := high - low + 1
	chunkAccesses := make([]uint64, chunks)
	chunkLines := make([]uint64, chunks)
	reuseCounts := make([]int, chunks)
	for line, count := range p.lines {
		bucket := min(uint64(chunks-1), (line-low)*uint64(chunks)/span)
		chunkAccesses[bucket] += count
		chunkLines[bucket]++
	}
	for i := range reuseCounts {
		reuseCounts[i] = 1
		if chunkLines[i] != 0 {
			reuseCounts[i] = max(1, int((chunkAccesses[i]+chunkLines[i]/2)/chunkLines[i]))
		}
	}
	counts := make([]uint64, 0, len(p.lines))
	histogram := make(map[string]uint64)
	for _, count := range p.lines {
		counts = append(counts, count)
		histogram[fmt.Sprint(count)]++
	}
	sort.Slice(counts, func(i, j int) bool { return counts[i] < counts[j] })
	median := float64(counts[len(counts)/2])
	if len(counts)%2 == 0 {
		median = float64(counts[len(counts)/2-1]+counts[len(counts)/2]) / 2
	}
	return Profile{
		Source:        "mgpusim-emu",
		LineBytes:     p.lineBytes,
		Chunks:        chunks,
		Accesses:      p.accesses,
		Reads:         p.reads,
		Writes:        p.writes,
		UniqueLines:   len(p.lines),
		MeanReuse:     float64(p.accesses) / float64(len(p.lines)),
		MedianReuse:   median,
		MaxReuse:      counts[len(counts)-1],
		ReuseCounts:   reuseCounts,
		ChunkAccesses: chunkAccesses,
		ChunkLines:    chunkLines,
		Histogram:     histogram,
	}
}

func writeProfile(path string, profile Profile) error {
	data, err := json.MarshalIndent(profile, "", "  ")
	if err != nil {
		return err
	}
	if err = os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	file, err := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o644)
	if err != nil {
		return err
	}
	defer file.Close()
	_, err = file.Write(append(data, '\n'))
	return err
}
