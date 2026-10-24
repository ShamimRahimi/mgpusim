# CXL collective memory layout

This package implements the data placement described for CXL-CCL: blocks for
one-to-many and many-to-one operations are striped across all CXL devices;
many-to-many operations give each rank an exclusive group of devices and stripe
that rank's blocks within its group. The first `DoorbellBytes` bytes of every
device are reserved, so data placement starts after the doorbell region.

The layout only calculates addresses. It does not yet simulate CXL transfers,
doorbell synchronization, GPU kernels, or collective completion. Those need a
MGPUSim integration that connects GPU traffic to the CXL device model and
validates the paper's synchronization protocol.

Paper: [CXL-CCL: Inter-Node Collective GPU-Communication Using a CXL Shared
Memory Pool](https://doi.org/10.1145/3797905.3807846).
