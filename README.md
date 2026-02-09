# Synchronized Dual-Ring (SDR) Collective Communication on Ascend

This repository is an **implementation-level artifact** for the paper:

> **Synchronized Dual-Ring: A Synergistic Algorithm for Bandwidth-Efficient Collective Communication Leveraging Die-to-Die Direct Interconnects**
>
> Dongxiang Zhang, Erkun Zhang, Yijia Zhang, Shixun Zhang, Bingqiang Wang, FangJiong Chen.

It contains a **topology-aware synchronized dual-ring Reduce-Scatter implementation** integrated into the open-source **HCCL (Huawei Collective Communication Library)** codebase, targeting Ascend platforms with hierarchical interconnects (e.g., **HCCS** for NPU-to-NPU and **SIO** for die-to-die).

## What this repo provides

- **SDR-style dual-ring Reduce-Scatter** implementation for Ascend platforms with **HCCS + SIO** links.
- A **switchable algorithm path** controlled by an environment variable:
  - `HCCL_DOUBLE_RING_V2_ENABLE=1` enables the **Dual-Ring v2** path used by the SDR Reduce-Scatter implementation.
  - `HCCL_DOUBLE_RING_V2_ENABLE=0` falls back to the baseline DoubleRing implementation.
- A runnable **micro-benchmark harness** under `test/` for functional checks and bandwidth measurement.

## Upstream / fork origin

This codebase is derived from Huawei’s open-source HCCL algorithm/framework repository:
- Upstream project: `https://gitee.com/ascend/cann-hccl`

## Requirements

### Hardware
- **Ascend NPU environment** with the relevant topology support (paper evaluation uses Ascend 910C-class systems).

### Software
- Linux
- Ascend driver/runtime and **CANN toolkit** installed
- Toolchain: `gcc`, `cmake`
- MPI runtime (`mpirun`) for multi-rank micro-benchmarks

Notes:
- For best reproducibility, keep your CANN/HCCL runtime versions aligned with the environment you evaluate on.

## Build

1) Set up CANN environment variables (typical installation path shown below):

```bash
source "$HOME/Ascend/ascend-toolkit/set_env.sh"
```

2) Build the library:

```bash
cd /path/to/hccl_sdr_impl
bash build.sh
```

Optional flags:
- Specify CANN toolkit path (if not in default location):

```bash
bash build.sh --package-path /path/to/ascend-toolkit/latest
```

- Specify `nlohmann/json` headers (this repo already includes `nlohmann_include/`):

```bash
bash build.sh --nlohmann_path ./nlohmann_include
```

Build outputs:
- Build directory: `build/`
- Install/package output: `output/`

## Run micro-benchmarks (Reduce-Scatter)

The `test/` directory contains a small harness that can run either:
- the **CANN-shipped HCCL** (`USE_CANN_HCCL=ON`), or
- the **HCCL built from this repo** (`USE_CANN_HCCL=OFF`, default).

### Quick start

```bash
cd test

# Use this repo’s built HCCL (default)
export USE_CANN_HCCL=OFF

# Enable SDR dual-ring v2 path
export HCCL_DOUBLE_RING_V2_ENABLE=1

# Select devices (comma-separated)
export HCCL_TEST_USE_DEVS=0,1,2,3,4,5,6,7

# Run Reduce-Scatter via MPI
bash run.sh mpi reducescatter
```

To run the baseline implementation (no v2):

```bash
export HCCL_DOUBLE_RING_V2_ENABLE=0
bash run.sh mpi reducescatter
```

### Useful environment switches

Defined in `test/scripts/env.sh`:
- `HCCL_DOUBLE_RING_V2_ENABLE`: `1` to enable the new Dual-Ring v2 path.
- `HCCL_OP_EXPANSION_MODE`: `HOST` / `AI_CPU` / `AIV` (controls dispatch mode).
- `ASCEND_GLOBAL_LOG_LEVEL`: logging verbosity (`4` disables most logs).
- `ASCEND_SLOG_PRINT_TO_STDOUT`: print logs to stdout (useful when debugging).
- `HCCL_BUFFSIZE`: shared buffer size (MB) for HCCL internal buffers.

## Key implementation files

Dual-ring (SDR-style) Reduce-Scatter:
- `src/domain/collective_communication/algorithm/base/alg_template/temp_reduce_scatter/aligned_reduce_scatter_double_ring_v2.cc`
- `src/domain/collective_communication/algorithm/impl/coll_executor/coll_reduce_scatter/coll_aligned_reduce_scatter_double_ring_v2_for_910_93_executor.cc`
- `src/domain/collective_communication/algorithm/base/communicator/calc_double_ring_v2_transport_req.cc`

Algorithm selection switch (env var gate):
- `src/domain/collective_communication/algorithm/impl/operator/reduce_scatter_operator.cc`

## Repository structure

```text
.
├── src/            # HCCL framework + algorithms (integrated implementation)
├── inc/            # Public headers
├── test/           # Micro-benchmarks and debug harness
├── docs/           # Upstream HCCL documentation
├── build.sh        # Build entry
└── LICENSE         # CANN Open Software License Agreement v1.0
```

## Citation

If you use this code in academic work, please cite the paper. (Update venue/DOI if applicable.)

```bibtex
@article{zhang_sdr_2026,
  title   = {Synchronized Dual-Ring: A Synergistic Algorithm for Bandwidth-Efficient Collective Communication Leveraging Die-to-Die Direct Interconnects},
  author  = {Zhang, Dongxiang and Zhang, Erkun and Zhang, Yijia and Zhang, Shixun and Wang, Bingqiang and Chen, FangJiong},
  year    = {2026}
}
```
