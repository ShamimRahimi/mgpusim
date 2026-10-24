// Package cxlccl provides the shared-memory placement used by CXL collectives.
package cxlccl

import (
	"fmt"
	"math"
)

// Config describes a pool of equally sized CXL memory devices.
// The doorbell region occupies the beginning of each device.
type Config struct {
	DeviceCount        int
	RankCount          int
	DeviceBytes        uint64
	DoorbellBytes      uint64
	DoorbellEntryBytes uint64
	BlockBytes         uint64
}

// Layout maps collective data blocks to locations in the CXL pool.
type Layout struct {
	config Config
}

// Location identifies a data block within a device and in the whole pool.
type Location struct {
	Device          int
	BlockOnDevice   uint64
	DoorbellAddress uint64
	DeviceOffset    uint64
	PoolAddress     uint64
}

// NewLayout validates the memory pool before any blocks are placed.
func NewLayout(config Config) (Layout, error) {
	if config.DeviceCount <= 0 || config.RankCount <= 0 {
		return Layout{}, fmt.Errorf("device and rank counts must be positive")
	}
	if config.DeviceBytes == 0 || config.BlockBytes == 0 || config.DoorbellEntryBytes == 0 {
		return Layout{}, fmt.Errorf("device, block, and doorbell entry sizes must be positive")
	}
	if config.DoorbellBytes >= config.DeviceBytes {
		return Layout{}, fmt.Errorf("doorbell region must be smaller than a device")
	}
	if config.BlockBytes > config.DeviceBytes-config.DoorbellBytes {
		return Layout{}, fmt.Errorf("a data block does not fit after the doorbell region")
	}
	dataBlocksPerDevice := (config.DeviceBytes - config.DoorbellBytes) / config.BlockBytes
	if dataBlocksPerDevice > config.DoorbellBytes/config.DoorbellEntryBytes {
		return Layout{}, fmt.Errorf("doorbell region has fewer entries than data blocks")
	}
	if config.DeviceBytes > math.MaxUint64/uint64(config.DeviceCount) {
		return Layout{}, fmt.Errorf("total pool size overflows uint64")
	}

	return Layout{config: config}, nil
}

// SharedBlock stripes data blocks round-robin over all devices.
// This placement supports one-to-many and many-to-one collectives.
func (layout Layout) SharedBlock(blockID uint64) (Location, error) {
	if layout.config.DeviceCount == 0 {
		return Location{}, fmt.Errorf("layout must be created with NewLayout")
	}
	deviceCount := uint64(layout.config.DeviceCount)
	return layout.location(int(blockID%deviceCount), blockID/deviceCount)
}

// RankBlock assigns each rank a disjoint, contiguous group of devices,
// then stripes that rank's blocks round-robin within its group.
// It supports many-to-many collectives when devices divide evenly among ranks.
func (layout Layout) RankBlock(rank int, blockID uint64) (Location, error) {
	if layout.config.DeviceCount == 0 {
		return Location{}, fmt.Errorf("layout must be created with NewLayout")
	}
	if rank < 0 || rank >= layout.config.RankCount {
		return Location{}, fmt.Errorf("rank %d is outside [0, %d)", rank, layout.config.RankCount)
	}
	if layout.config.DeviceCount%layout.config.RankCount != 0 {
		return Location{}, fmt.Errorf("%d devices cannot be divided evenly among %d ranks",
			layout.config.DeviceCount, layout.config.RankCount)
	}

	devicesPerRank := layout.config.DeviceCount / layout.config.RankCount
	device := rank*devicesPerRank + int(blockID%uint64(devicesPerRank))
	return layout.location(device, blockID/uint64(devicesPerRank))
}

func (layout Layout) location(device int, blockOnDevice uint64) (Location, error) {
	config := layout.config
	capacity := (config.DeviceBytes - config.DoorbellBytes) / config.BlockBytes
	if blockOnDevice >= capacity {
		return Location{}, fmt.Errorf("block %d exceeds device %d capacity of %d blocks",
			blockOnDevice, device, capacity)
	}

	deviceOffset := config.DoorbellBytes + blockOnDevice*config.BlockBytes
	deviceBase := uint64(device) * config.DeviceBytes
	return Location{
		Device:          device,
		BlockOnDevice:   blockOnDevice,
		DoorbellAddress: deviceBase + blockOnDevice*config.DoorbellEntryBytes,
		DeviceOffset:    deviceOffset,
		PoolAddress:     deviceBase + deviceOffset,
	}, nil
}

func (layout Layout) validateLocation(location Location) error {
	if layout.config.DeviceCount == 0 {
		return fmt.Errorf("layout must be created with NewLayout")
	}
	if location.Device < 0 || location.Device >= layout.config.DeviceCount {
		return fmt.Errorf("device %d is outside the pool", location.Device)
	}
	expected, err := layout.location(location.Device, location.BlockOnDevice)
	if err != nil {
		return err
	}
	if location != expected {
		return fmt.Errorf("location does not match the layout")
	}
	return nil
}
