---
name: compile-cuda-nogpu
description: Compile CUDA C++, Triton and CuTeDSL kernels to PTX/SASS without an NVIDIA GPU (directly on Linux, in a Linux container on macOS), with a chosen CUDA toolkit version for nvcc. Use to inspect codegen (registers, spills, instructions) without a GPU machine, or to compare codegen across CUDA versions. If a GPU machine with the needed toolkit is at hand, compile there directly.
---

# Compile CUDA Without a GPU

Compiling needs no GPU or driver: you name the target arch. Running, timing and profiling still need a GPU.

## Setup

Copy `fetch-cuda.sh` (and on macOS, `Containerfile`) into a working folder, and put the code you compile there too. `./fetch-cuda.sh <version>` unpacks a compile-only toolkit (nvcc, ptxas, headers, CCCL, cuobjdump, nvdisasm) from NVIDIA's per-component downloads into `./cuda-<version>`, without root. Versions are the `redistrib_<version>.json` files at https://developer.download.nvidia.com/compute/cuda/redist/. If a compile misses headers (e.g. `curand_kernel.h`), add that component: `./fetch-cuda.sh 13.4.3 libcurand`.

```sh
./fetch-cuda.sh 13.4.3
```

The toolkit only runs on Linux. On Linux, you need a g++ that this nvcc supports, and uv for the Python DSLs. On macOS, use the `Containerfile` (Ubuntu + g++ + python3 + uv) with Apple `container` or Docker (same commands with `docker`):

```sh
container build -t cuda-nogpu -f Containerfile .
cd /your/project
container run --rm -it -m 4g -v "/path/to/cuda-13.4.3":/cuda -v "$PWD":/workspace -w /workspace cuda-nogpu bash
```

Then, in the container or on Linux (change appropriately):

```sh
export PATH=$PWD/cuda-13.4.3/bin:$PATH
```

- `-m 4g`: Apple `container` gives a container 1 GB by default, which large compiles can exceed.
- If package downloads can't resolve hosts (common with a VPN or custom DNS), add `--dns 1.1.1.1` to `container build` and `container run`. Docker takes DNS from its daemon settings.
- Apple `container` keeps a builder VM running after a build; `container builder delete --force` frees it.

## CUDA C++

```sh
nvcc -arch=sm_100a -cubin -o k.cubin k.cu
cuobjdump -sass k.cubin
nvcc -arch=sm_100a -ptx -o k.ptx k.cu
```

`cuobjdump -res-usage` shows registers and shared memory; `nvcc -Xptxas -v` shows spills. Pass header-only libraries (e.g. CUTLASS) with `-I`. For a file from a larger project, use the flags from that project's build (`compile_commands.json`).

## Triton and CuTeDSL

Install them in a venv in the folder, with the uv cache there too so downloads survive container restarts:

```sh
export UV_CACHE_DIR=$PWD/.uv-cache
uv venv && uv pip install triton "nvidia-cutlass-dsl[cu13]"
.venv/bin/python compile_kernel.py   # your script, e.g. one of the snippets below
```

Both normally compile on first launch, which needs a GPU; compile ahead of time for a target instead. Each uses its own bundled compiler, not the fetched toolkit.

**Triton:**

```python
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
src = ASTSource(
    fn=add_kernel,  # any @triton.jit function
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "out_ptr": "*fp32", "n": "i32", "BLOCK": "constexpr"},
    constexprs={(4,): 1024},  # keyed by argument index
    attrs={(i,): [["tt.divisibility", 16]] for i in range(4)},  # 16-byte-aligned pointers, ints divisible by 16
)
k = triton.compile(src, target=GPUTarget("cuda", 100, 32), options={"num_warps": 4})
print(k.asm["sass"])  # also "ptx", "ttgir", "cubin"
```

Mirror the real launch: divisibility (wrong values change vectorization), constexprs, and `num_warps`/`num_stages`. Triton uses its bundled ptxas; to use the toolkit's, set both `TRITON_PTXAS_PATH` and `TRITON_PTXAS_BLACKWELL_PATH` to its `ptxas`.

**CuTeDSL:**

```python
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream
a = make_fake_compact_tensor(cutlass.BFloat16, (M, K, L), stride_order=(1, 0, 2), assumed_align=16)
compiled = cute.compile(fn, a, ..., make_fake_stream())
```

Run with `mkdir -p dump && CUTE_DSL_ARCH=sm_100a CUTE_DSL_KEEP=ptx,cubin,sass CUTE_DSL_DUMP_DIR=dump .venv/bin/python compile_kernel.py`. Replace device queries with constants (e.g. `max_active_clusters`). The compiler is bundled in the wheel (`[cu13]` or the default cu12); SASS dumps need an `nvdisasm` at least that new: the `nvidia-cuda-nvdisasm` wheel if installed, else the toolkit whose `nvcc` is on `PATH`.
