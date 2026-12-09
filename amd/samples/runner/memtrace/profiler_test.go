package memtrace

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"github.com/sarchlab/mgpusim/v5/amd/emu"
)

func TestProfileBinsReuseByChunk(t *testing.T) {
	p := New(64)
	for range 2 {
		p.Record(emu.MemoryAccess{Physical: 0, Size: 4})
	}
	p.Record(emu.MemoryAccess{Physical: 64, Size: 4, Write: true})
	path := filepath.Join(t.TempDir(), "profile.json")
	if err := p.Write(path, 2); err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var profile Profile
	if err = json.Unmarshal(data, &profile); err != nil {
		t.Fatal(err)
	}
	if profile.Accesses != 3 || profile.Reads != 2 || profile.Writes != 1 {
		t.Fatalf("unexpected counters: %+v", profile)
	}
	if len(profile.ReuseCounts) != 2 || profile.ReuseCounts[0] != 2 || profile.ReuseCounts[1] != 1 {
		t.Fatalf("unexpected reuse profile: %+v", profile.ReuseCounts)
	}
	if profile.MaxReuse != 2 {
		t.Fatalf("unexpected max reuse: %d", profile.MaxReuse)
	}
}

func TestProfileRejectsEmptyAndOverwrite(t *testing.T) {
	p := New(64)
	if err := p.Write(filepath.Join(t.TempDir(), "empty.json"), 1); err == nil {
		t.Fatal("empty profile accepted")
	}
	p.Record(emu.MemoryAccess{Physical: 0})
	path := filepath.Join(t.TempDir(), "profile.json")
	if err := p.Write(path, 1); err != nil {
		t.Fatal(err)
	}
	if err := p.Write(path, 1); err == nil {
		t.Fatal("profile overwrite accepted")
	}
}
