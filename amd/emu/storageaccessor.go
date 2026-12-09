package emu

import (
	"fmt"
	"log"

	"github.com/sarchlab/akita/v5/mem"
	"github.com/sarchlab/akita/v5/mem/vm"
)

// StorageAccessor provides memory access for ALU operations.
type StorageAccessor interface {
	Read(pid vm.PID, vAddr, byteSize uint64) []byte
	Write(pid vm.PID, vAddr uint64, data []byte)
}

// MemoryAccess is one translated access observed by a StorageAccessor.
// Physical is the storage address after page translation and conversion.
type MemoryAccess struct {
	PID      vm.PID
	Virtual  uint64
	Physical uint64
	Size     uint64
	Write    bool
}

// MemoryProfiler receives translated accesses from a StorageAccessor.
type MemoryProfiler interface {
	Record(MemoryAccess)
}

type storageAccessorImpl struct {
	storage       *mem.Storage
	addrConverter mem.AddressConverter
	pageTable     vm.PageTable
	log2PageSize  uint64
	profiler      MemoryProfiler
}

func (a *storageAccessorImpl) Read(pid vm.PID, vAddr, byteSize uint64) []byte {
	data := make([]byte, byteSize)
	sizeLeft := byteSize
	offset := uint64(0)

	for sizeLeft > 0 {
		currVAddr := vAddr + offset
		nextPageStart := ((currVAddr >> a.log2PageSize) + 1) << a.log2PageSize
		sizeInPageLeft := nextPageStart - currVAddr
		sizeToRead := sizeInPageLeft
		if sizeToRead > sizeLeft {
			sizeToRead = sizeLeft
		}

		page, found := a.pageTable.Find(pid, currVAddr)
		if !found {
			panic(fmt.Sprintf(
				"page not found in page table: "+
					"pid=%d, vAddr=0x%x, origVAddr=0x%x, "+
					"size=%d, offset=%d",
				pid, currVAddr, vAddr, byteSize, offset))
		}
		pAddr := page.PAddr + (currVAddr - page.VAddr)

		storageAddr := pAddr
		if a.addrConverter != nil {
			storageAddr = a.addrConverter.ConvertExternalToInternal(pAddr)
		}

		a.record(pid, currVAddr, storageAddr, sizeToRead, false)

		d, err := a.storage.Read(storageAddr, sizeToRead)
		if err != nil {
			log.Panic(err)
		}

		copy(data[offset:], d)

		offset += sizeToRead
		sizeLeft -= sizeToRead
	}

	return data
}

func (a *storageAccessorImpl) Write(pid vm.PID, vAddr uint64, data []byte) {
	sizeLeft := uint64(len(data))
	offset := uint64(0)

	for sizeLeft > 0 {
		currVAddr := vAddr + offset
		nextPageStart := ((currVAddr >> a.log2PageSize) + 1) << a.log2PageSize
		sizeInPageLeft := nextPageStart - currVAddr
		sizeToWrite := sizeInPageLeft
		if sizeToWrite > sizeLeft {
			sizeToWrite = sizeLeft
		}

		page, found := a.pageTable.Find(pid, currVAddr)
		if !found {
			panic("page not found in page table")
		}
		pAddr := page.PAddr + (currVAddr - page.VAddr)

		storageAddr := pAddr
		if a.addrConverter != nil {
			storageAddr = a.addrConverter.ConvertExternalToInternal(pAddr)
		}

		a.record(pid, currVAddr, storageAddr, sizeToWrite, true)

		err := a.storage.Write(storageAddr, data[offset:offset+sizeToWrite])
		if err != nil {
			log.Panic(err)
		}

		offset += sizeToWrite
		sizeLeft -= sizeToWrite
	}
}

// NewStorageAccessor creates a StorageAccessor, injecting dependencies
// of the storage and mmu.
func NewStorageAccessor(
	storage *mem.Storage,
	pageTable vm.PageTable,
	log2PageSize uint64,
	addrConverter mem.AddressConverter,
) StorageAccessor {
	return NewStorageAccessorWithProfiler(storage, pageTable, log2PageSize, addrConverter, nil)
}

// NewStorageAccessorWithProfiler creates a StorageAccessor that reports each
// translated access to profiler. A nil profiler is allowed.
func NewStorageAccessorWithProfiler(
	storage *mem.Storage,
	pageTable vm.PageTable,
	log2PageSize uint64,
	addrConverter mem.AddressConverter,
	profiler MemoryProfiler,
) StorageAccessor {
	a := new(storageAccessorImpl)
	a.storage = storage
	a.addrConverter = addrConverter
	a.pageTable = pageTable
	a.log2PageSize = log2PageSize
	a.profiler = profiler
	return a
}

func (a *storageAccessorImpl) record(pid vm.PID, virtual, physical, size uint64, write bool) {
	if a.profiler == nil {
		return
	}
	a.profiler.Record(MemoryAccess{PID: pid, Virtual: virtual, Physical: physical,
		Size: size, Write: write})
}
