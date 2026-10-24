package cxlccl

import (
	"math"
	"testing"
)

func TestSharedBlockStripesAcrossDevices(t *testing.T) {
	layout, err := NewLayout(Config{
		DeviceCount: 3, RankCount: 2, DeviceBytes: 512, DoorbellBytes: 64,
		DoorbellEntryBytes: 1, BlockBytes: 64,
	})
	if err != nil {
		t.Fatal(err)
	}

	for blockID := uint64(0); blockID < 12; blockID++ {
		location, err := layout.SharedBlock(blockID)
		if err != nil {
			t.Fatal(err)
		}
		wantDevice := int(blockID % 3)
		wantOffset := uint64(64) + blockID/3*64
		if location.Device != wantDevice || location.DeviceOffset != wantOffset {
			t.Errorf("block %d: got device %d offset %d, want device %d offset %d",
				blockID, location.Device, location.DeviceOffset, wantDevice, wantOffset)
		}
		if location.PoolAddress != uint64(wantDevice)*512+wantOffset {
			t.Errorf("block %d: wrong pool address %d", blockID, location.PoolAddress)
		}
		wantDoorbell := uint64(wantDevice)*512 + blockID/3
		if location.DoorbellAddress != wantDoorbell {
			t.Errorf("block %d: got doorbell %d, want %d", blockID, location.DoorbellAddress, wantDoorbell)
		}
	}
}

func TestRankBlockUsesDisjointDeviceGroups(t *testing.T) {
	layout, err := NewLayout(Config{
		DeviceCount: 6, RankCount: 3, DeviceBytes: 320, DoorbellBytes: 64,
		DoorbellEntryBytes: 1, BlockBytes: 64,
	})
	if err != nil {
		t.Fatal(err)
	}

	seen := map[uint64]bool{}
	for rank := 0; rank < 3; rank++ {
		for blockID := uint64(0); blockID < 8; blockID++ {
			location, err := layout.RankBlock(rank, blockID)
			if err != nil {
				t.Fatal(err)
			}
			wantDevice := rank*2 + int(blockID%2)
			wantOffset := uint64(64) + blockID/2*64
			if location.Device != wantDevice || location.DeviceOffset != wantOffset {
				t.Errorf("rank %d block %d: got device %d offset %d, want device %d offset %d",
					rank, blockID, location.Device, location.DeviceOffset, wantDevice, wantOffset)
			}
			if seen[location.PoolAddress] {
				t.Errorf("rank %d block %d overlaps another block at %d", rank, blockID, location.PoolAddress)
			}
			seen[location.PoolAddress] = true
		}
	}
}

func TestPlacementRejectsOutOfRangeBlocks(t *testing.T) {
	layout, err := NewLayout(Config{
		DeviceCount: 2, RankCount: 1, DeviceBytes: 128, DoorbellBytes: 64,
		DoorbellEntryBytes: 1, BlockBytes: 64,
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := layout.SharedBlock(2); err == nil {
		t.Fatal("expected shared placement to reject a block beyond capacity")
	}
	if _, err := layout.RankBlock(0, 2); err == nil {
		t.Fatal("expected rank placement to reject a block beyond capacity")
	}
	if _, err := layout.RankBlock(1, 0); err == nil {
		t.Fatal("expected invalid rank to fail")
	}
}

func TestLayoutValidation(t *testing.T) {
	valid := Config{
		DeviceCount: 2, RankCount: 1, DeviceBytes: 128, DoorbellBytes: 64,
		DoorbellEntryBytes: 1, BlockBytes: 64,
	}
	tests := []struct {
		name   string
		change func(*Config)
	}{
		{"zero devices", func(c *Config) { c.DeviceCount = 0 }},
		{"zero ranks", func(c *Config) { c.RankCount = 0 }},
		{"zero device bytes", func(c *Config) { c.DeviceBytes = 0 }},
		{"zero block bytes", func(c *Config) { c.BlockBytes = 0 }},
		{"zero doorbell entry bytes", func(c *Config) { c.DoorbellEntryBytes = 0 }},
		{"doorbell fills device", func(c *Config) { c.DoorbellBytes = c.DeviceBytes }},
		{"block does not fit", func(c *Config) { c.BlockBytes = 65 }},
		{"too few doorbells", func(c *Config) {
			c.DeviceBytes, c.DoorbellBytes, c.BlockBytes, c.DoorbellEntryBytes = 128, 8, 8, 1
		}},
		{"pool overflows", func(c *Config) { c.DeviceBytes = math.MaxUint64 }},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			config := valid
			test.change(&config)
			if _, err := NewLayout(config); err == nil {
				t.Fatal("expected invalid layout to fail")
			}
		})
	}
}

func TestRankBlockRequiresEvenDeviceGroups(t *testing.T) {
	layout, err := NewLayout(Config{
		DeviceCount: 3, RankCount: 2, DeviceBytes: 128, DoorbellBytes: 64,
		DoorbellEntryBytes: 1, BlockBytes: 64,
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := layout.RankBlock(0, 0); err == nil {
		t.Fatal("expected uneven device groups to fail")
	}
}

func TestZeroLayoutReturnsError(t *testing.T) {
	var layout Layout
	if _, err := layout.SharedBlock(0); err == nil {
		t.Fatal("expected an uninitialized layout to reject shared placement")
	}
	if _, err := layout.RankBlock(0, 0); err == nil {
		t.Fatal("expected an uninitialized layout to reject rank placement")
	}
}
