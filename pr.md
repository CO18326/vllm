# [Bugfix] Resolve MIG devices by UUID instead of slot index

## Overview

vLLM incorrectly treats NVIDIA Multi-Instance GPU (MIG) slot indices as physical GPU indices during device resolution. This causes initialization failures, incorrect device memory reporting, and incorrect worker-to-device mappings.

This PR corrects MIG device resolution and enables data-parallel execution across MIG instances when `CUDA_VISIBLE_DEVICES` is unset.

Related PRs and issues:
- #50463 (draft): addresses MIG memory lookup but does not resolve the capability lookup failure.
- #55381: reports suboptimal scheduler defaults on MIG devices.
- #55481: changes scheduler default selection. Scheduler tuning is outside the scope of this PR.

## Root cause

`nvmlDeviceGetIndex()` returns the slot index within the parent GPU for a MIG device handle. This index is not a globally unique physical GPU identifier. Consequently, MIG slot 1 on GPU 0 may incorrectly resolve to physical GPU 1. Identical slot indices across GPUs can also cause multiple workers to select the same device.

Additionally, when `CUDA_VISIBLE_DEVICES` is unset, `torch.accelerator.device_count()` can report the physical GPU count before CUDA initialization rather than the number of CUDA-visible MIG devices. This causes the worker's data-parallel rank validation to fail.

## Changes

- Resolve explicitly selected MIG devices using their UUIDs rather than their slot indices.
- Query total memory from the MIG device handle. Query compute capability and CPU affinity from the parent GPU, since NVML does not support these queries on MIG handles. Preserve parent GPU name and UUID reporting.
- Use the existing CUDA memory-query fallback when MIG mode is enabled but no MIG UUID is specified. On single-GPU systems, resolve the parent GPU independently of the MIG ordinal.
- Preserve CUDA-visible ordinals alongside physical device IDs when `--device-ids` is specified. Otherwise, use logical IDs directly as visible ordinals.
- Reject `--device-ids <MIG UUID>` when `CUDA_VISIBLE_DEVICES` is unset on multi-GPU systems, rather than risk selecting an incorrect device. Preserve the existing single-GPU behavior.
- Initialize CUDA before validating worker device bounds so that the device count reflects CUDA-visible MIG instances.

## Validation

**Hardware:** NVIDIA H200 NVL partitioned into three `2g.35gb` MIG instances.

**Model:** `Qwen/Qwen3-8B`  
**Base commit:** `2bb0055ea8`  
**Configuration:** `--max-model-len 4096` for all serving experiments.

| Configuration | `main` | This PR |
| --- | --- | --- |
| `CUDA_VISIBLE_DEVICES=<MIG device 1>` | `NVMLError_InvalidArgument` | Serves requests successfully |
| `--data-parallel-size 2`, `CUDA_VISIBLE_DEVICES` unset | Local rank 1 out of bounds | Both ranks serve requests |
| Total memory of a `2g.35gb` instance | 140.4 GiB | 32.5 GiB |

Memory reporting is also corrected when `CUDA_VISIBLE_DEVICES` is unset or set to `0`. Additionally, `--data-parallel-size 2 --device-ids 2,0` successfully runs on the two requested MIG instances.

### Errors reproduced on `main`

```text
File "vllm/platforms/cuda.py", line 835, in get_device_capability
vllm.third_party.pynvml.NVMLError_InvalidArgument: Invalid Argument

File "vllm/v1/worker/gpu_worker.py", line 521, in init_device
AssertionError: DP adjusted local rank 1 is out of bounds for 1 devices.
```

### Regression tests

```bash
pytest tests/cuda/ tests/engine/test_arg_utils.py tests/utils_/test_numa_utils.py
# 268 passed in 145.73s
```

All 10 newly introduced regression test cases fail without the proposed changes. `test_total_memory_matches_cuda` queries the actual device and therefore exercises MIG memory reporting on the H200 MIG runner.

Data-parallel execution was validated experimentally rather than through a new unit test because it requires two MIG instances. Cross-GPU device resolution was validated using mocked NVML; physical multi-GPU validation was not performed because only one GPU was available.

## Behavior change

Correcting the reported device memory affects the existing scheduler default-selection heuristic. For the tested MIG configuration, the defaults change as follows:

| Parameter | Before | After |
| --- | ---: | ---: |
| `max_num_batched_tokens` | 8192 | 2048 |
| `max_num_seqs` | 1024 | 256 |

These values follow the existing heuristic for a device with 32.5 GiB of memory. Issue #55381 reports a 28–53% throughput improvement with larger values for an embedding workload on the same MIG profile. Users can explicitly configure these parameters. Improving the default-selection policy is deferred to #55481.

## Limitations and scope

- **CUDA fallback after runtime initialization:** If `torch.cuda.is_available()` has already initialized CUDA-related runtime state and no MIG UUID is specified, the fork-based CUDA fallback in `get_device_total_memory()` can fail due to the poison-fork restriction. The main-process caller catches this failure and uses the smaller scheduler defaults; the worker-side caller runs with CUDA already initialized. An NVML-only alternative using `nvmlDeviceGetMigDeviceHandleByIndex()` was not adopted because no guarantee was established that CUDA and NVML enumerate MIG instances in the same order, although their ordering matched on the tested GPU.
- **Implicit MIG selection on multi-GPU systems:** Name, UUID, compute capability, and CPU affinity lookups remain unresolved when `CUDA_VISIBLE_DEVICES` is unset on a multi-GPU system. These paths still interpret the ordinal as a physical GPU index.
- **Tensor parallelism:** `--tensor-parallel-size 2` across MIG instances on the same physical GPU remains unsupported in the tested configuration because NCCL rejects it.
