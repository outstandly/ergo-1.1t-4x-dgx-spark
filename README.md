# SparkEngine

**Bare-metal C++20/CUDA + direct `libibverbs` RoCEv2 distributed inference engine for multi-node NVIDIA DGX Spark (`GB10`, `sm_121`) clusters** — built from scratch for **zero quality loss**, **`1,048,576` (`1M`) token context**, and **80–92.6 tok/s single-stream decode** on **Amazon Ergo 1.1T** (`1.1T` total / `55B` active MoE, `256` routed experts @ `2.50 bpw` EXL3 MCG + `Ergo-dspark`).

No Python hot path, no PyTorch, no NCCL, and no lossy target-model shortcuts: exact FP32 spherical residuals and RMSNorms, exact BF16 sigmoid top-8 router, exact BF16 512-window local KV rings, dynamic per-head-token FP8 global KV cache (`cos = 0.99968`), and 100% mathematically lossless speculative tree verification for both greedy (`temperature = 0`) and stochastic (`temperature > 0`) sampling.

---

## Hardware-Verified Benchmarks (4× NVIDIA DGX Spark)

**Cluster:** 4× NVIDIA DGX Spark (`GB10` Grace Blackwell `sm_121`, 48 SMs, 24 MB L2, 128 GB unified LPDDR5X @ 273 GB/s peak per node) connected via a switched 100 GbE RoCEv2 fabric (`rocep1s0f0`, MTU 9000, GID index 3).  
**Checkpoints:** [`Mia-AiLab/Ergo-1.1T-EXL3-4x-DGX-Sparks`](https://huggingface.co/Mia-AiLab/Ergo-1.1T-EXL3-4x-DGX-Sparks) (`up_proj = 2 bpw`, `down_proj = 3 bpw`, `2.50 bpw` MCG EXL3) + [`Amazon-FMR/Ergo-dspark`](https://huggingface.co/Amazon-FMR/Ergo-dspark) (5-layer TP4 drafter).

| Workload | Prompt Context | Throughput | Speculative Acceptance | Notes |
| --- | ---: | ---: | ---: | --- |
| **Decode — Multi-method code refactoring** | 21.2K | **86.4 – 92.6 tok/s** | 18.3 – 20.0 tok/blk | 640-token TypeScript module evolution (`7.35 s` wall) |
| **Decode — In-place multi-module file edit** | 20.6K | **75.8 – 81.4 tok/s** | 15.8 – 17.9 tok/blk | 768-token full-module edit adding fields & filters |
| **Decode — Iterative edit (57% brand-new methods)** | 20.6K | **76.7 – 79.4 tok/s** | 15.8 – 16.3 tok/blk | 4 new methods + refactored index class (512 tok) |
| **Decode — Live multi-turn IDE / agent sessions** | 75K – 85K | **47.8 – 55.0 tok/s** | 9.1 – 10.7 tok/blk | Thinking **ON** (`reasoning_effort=medium`) |
| **Decode — 100% novel C++20 systems code** | 104 | **37.8 – 42.0 tok/s** | 5.1 – 5.9 tok/blk | Lock-free MPMC ring buffer, 0% prompt overlap (`2.6×` over `T=1`) |
| **Decode — Pure reasoning prose (`<ctrl1>..<ctrl2>`)** | 20.6K | **24.2 – 24.9 tok/s** | 2.8 – 3.1 tok/blk | Thinking **ON** (`effort=medium`, `temp=0.0` & `0.6`, 961 tok) |
| **Prefill — LCP prefix-cached multi-turn** | 20.6K – 83.6K | **302,129 – 323,069 tok/s** | — | **`0.258 s` TTFT** on an 83,630-token prompt |
| **Prefill — Cold long prompt (`--chunk 8192`)** | 20.5K | **1,175 – 1,178 tok/s** | — | Full cold KV materialization + 5-tap drafter ingestion |
| **Prefill — Cold short prompt** | 104 – 1K | **1,544 – 1,561 tok/s** | — | Single-pass zero-sync GPU MoE prefill |
| **Max Context & Preallocated KV Cache** | **1,048,576 (`1M`)** | **9.09 GiB / Spark** | — | + `128K` (+ `4K` sink) drafter ring, **6.6–9.6 GiB free RAM/Spark** |

### Single-Pass 64-Layer Hardware X-Ray (`[prof]` on GB10)

| Forward Shape | Total (`64` layers) | `attn_gemm` | `flash` | `attn_roce` | `router` | `exl3 + shared` | `moe_roce` | `norms` | `lm_head` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`T = 1`** (single-token roof: `15.2 tok/s`) | **65.67 ms** | 14.0 ms | 1.5 ms | 1.6 ms | 1.9 ms | 25.4 ms | 13.4 ms | 2.2 ms | 2.4 ms |
| **`T = 5`** (speculative verify) | **99.88 ms** | 13.9 ms | 1.7 ms | 2.2 ms | 3.8 ms | 54.7 ms | 18.3 ms | 2.0 ms | 2.4 ms |
| **`T = 9`** (speculative tree verify) | **127.26 ms** | 14.2 ms | 1.9 ms | 3.9 ms | 4.1 ms | 76.8 ms | 20.8 ms | 2.1 ms | 2.4 ms |
| **`T = 8192`** (prefill chunk, `1,217 tok/s` kernel) | **6,732.8 ms** | 569.6 ms | 199.7 ms | 781.1 ms | 63.5 ms | 3,210.5 ms | 1,335.2 ms | 482.5 ms | — |

Standalone EXL3 MCG kernel microbenchmarks (`./build/test_exl3` on a single GB10):
- **Small-M decode (`M = 1`):** `208.3 GB/s` effective (`2 bpw` `[8192 -> 4096]`), `324.1 GB/s` effective decompressed (`3 bpw` `[4096 -> 8192]`, ~97% of physical LPDDR5X roof).
- **Grouped prefill (`M = 64..128`):** **`33.0 – 50.8 TFLOPS`** (`2 bpw`) and **`45.9 – 50.6 TFLOPS`** (`3 bpw`), `cos = 0.999999`.

---

## Key Architecture & Optimizations

### 1. Register-Level EXL3 MCG Tensor Core Kernels (`src/kernels/exl3_mcg.cu`)
- **Direct register codebook decode:** Unpacks 2-bit and 3-bit MCG (Multiplicative Congruential Generator) trellis words directly into `mma.sync.aligned.m16n8k16` FP16 fragments with fused block-128 Fast Walsh-Hadamard Transforms (`FWHT-128`) and `suh`/`svh` sign flips.
- **Self-resetting atomic `Split-K=4` decode (`up_proj`):** Splits active local experts across the K dimension with L2-resident partial accumulation and self-zeroing atomic completion counters (`0` `cudaMemsetAsync` launches per layer).
- **Zero-sync 100% GPU-driven MoE routing & `BM=64` prefill:** GPU counting-sort task/tile builders (`1.5–5 µs`, `0` host syncs across all 63 MoE layers) feed a dual-tile-prefetched `__launch_bounds__(128, 4)` `BM=64` grouped prefill kernel.
- **Single-pass 128-bit `uint4` register-resident expert RMSNorm (`src/kernels/ergo_ops.cu`):** Compacts active local EP4 routes per token and norms + weight-sums up to 4 local experts in a single DRAM read across all 8 warps (`eliminating 16.9 GB of redundant DRAM reads per 8K prefill chunk`, `max_err = 0.000e+00`).

### 2. Direct `libibverbs` Zero-Copy RoCEv2 Communicator (`src/comm/roce_comm.cu`)
- **Unified-memory zero-copy RDMA:** Registers `cudaHostAllocMapped` memory directly with `ibv_reg_mr` on `GB10`'s coherent Grace-Blackwell interconnect. GPU kernels signal completion directly to the RDMA polling loop via `__threadfence_system()` + `atomicExch_system`, and NICs push `IBV_WR_RDMA_WRITE` + inline completion flags with deterministic rank-order reduction (`rank 0 + rank 1 + rank 2 + rank 3`).
- **1-Round One-Shot Block-128 FP8 Decode Wire (`< 2 MiB`):** Compresses all decode and speculative-verify (`T <= 32`) MoE/attention payloads by `1.94×` into E4M3 + per-128-element FP32 scales in a single RDMA round.
- **2-Phase Reduce-Scatter + AllGather Prefill Wire (`>= 2 MiB`) + Dual-Channel Overlap:** Sustains `11.6 GB/s` (`92.8 Gbps`) effective RDMA payload per link while a dedicated second RoCEv2 queue-pair channel (`comm_shared_`) overlaps shared-expert prefill AllReduce 100% behind EXL3 routed-expert compute.
- **Zero-D2D-copy `all_gather_host`:** Reads tiny distributed argmax, beam-top3, and Gumbel-sampler summaries straight out of coherent mapped RDMA receive slots in ~30 ns (`0` `cudaMemcpyAsync` or `cudaStreamSynchronize` calls).

### 3. `1M`-Token Hybrid Exact-BF16 / Algebraic Zero-Multiply FP8 KV Cache (`src/kernels/attention.cu`, `include/spark/kv_cache.h`)
- **Hybrid 48-local / 16-global layout:** Ergo's 48 interleaved-RoPE sliding-window layers (`window = 512`) run in **exact BF16** inside a `20,480`-token rollback ring, while the 16 NoPE global full-attention layers store K/V in **per-head-token dynamic FP8 (E4M3 + FP16 scale)** — fitting the entire `1,048,576`-token KV cache in **`9.09 GiB` per Spark** (`cos = 0.99968`).
- **Algebraic Zero-Multiply FP8 FlashDecoding:** Factors per-token K scales out of the `mma.m16n8k16` inner loop into the online-softmax tile rescale (`3.2×` faster at `69K+` context), paired with a minimum 4-warp (`128`-thread), up-to-64-split GQA-8 shared-KV kernel across all context lengths (`eff_kv >= 1`).

### 4. Lossless Hybrid Speculative Engine: `Ergo-dspark` Micro-Tree + `Chain-16` + Divergence-Aware `PLD-16/32` (`src/models/ergo_dspark.cu`, `src/models/ergo_model.cu`)
- **W8A8 FP8 `Ergo-dspark` (`~8.1 ms`):** Taps target FP32 hidden states at layers `{1, 16, 31, 46, 61}` into a `128K` (+ `4K` pinned BOS/system-prompt sink) context ring, runs one parallel 5-layer pass on `[anchor, MASK × 7]`, and expands high-ROI early branches via an L2-resident `17 MB` FP8 `markov_w2` head.
- **Selective Block-2 Neural Self-Chaining (`Chain-16`):** When an unbranched 8-step draft spine finishes with high cumulative confidence (`>= 0.34`), `extend_tree_chain2` runs a second unmasked pass (computing `lm_head` only on the 8 tail rows) to verify up to `16` novel tokens inside the **same `M_pad = 16`** target Tensor Core pass.
- **Divergence-Aware `PLD-16 / PLD-32` (`0.00 ms` propose):** High-precision 8-gram cold entry (`0` false triggers on prose or novel code) transitions into 6-gram streak lookup. When codebase occurrences diverge within `< 14` tokens (e.g. `_29` vs `_30` vs `_Master`), it stays inside fast `M_pad = 16` with a grafted alternative branch; on invariant stretches after a full block hit, it expands to **`32` tokens/pass** (`100%` `M_pad = 32` utilization, `140–155+ tok/s` burst).
- **`5 µs` In-Place Tree Compaction & Distributed GPU Sampler:** Winning non-spine tree paths compact all 64 KV layers and 5 tap buffers in-place on the GPU in `5 µs`, verified by a `0.08 ms` lockstep multi-row Gumbel-Max / Top-K / Top-P GPU sampler.
- **Instant LCP Prefix Rollback & Protected Snapshots:** Automatically rewinds stripped `<ctrl1>..<ctrl2>` thinking blocks from prior turns in `0.00 ms`, and protects active `1K–128K` conversations in 2D-copied GPU snapshots whenever background client title/summary requests arrive.

---

## Repository Structure

```text
spark-engine/
├── CMakeLists.txt                 # C++20 / CUDA (sm_121 default) + libibverbs build
├── include/spark/
│   ├── comm.h                     # Pluggable distributed communicator interface
│   ├── config.h                   # Model & runtime configuration
│   ├── dspark.h                   # Ergo-dspark 5-layer tree/chain drafter interface
│   ├── kernels.h                  # CUDA kernel declarations
│   ├── kv_cache.h                 # 1M-token hybrid BF16-local / FP8-global KV cache + 2D snapshots
│   ├── model.h                    # Ergo 1.1T TP4+EP4 engine & speculative verifier
│   ├── safetensors.h              # Zero-copy mmap safetensors loader
│   └── types.h                    # Unified/mapped pinned DeviceBuffer & FP8 weights
├── src/
│   ├── c_api.cpp                  # C ABI (libspark_engine.so) incl. spark_decode_batch
│   ├── main.cpp                   # Native spark-cli runner & benchmark tool
│   ├── comm/roce_comm.cu          # Direct libibverbs RoCEv2 RDMA communicator
│   ├── core/                      # Config parser & mmap safetensors reader
│   ├── kernels/
│   │   ├── attention.cu           # Hybrid BF16/FP8 FlashAttention & 4-warp Split-KV FlashDecoding
│   │   ├── dspark_ops.cu          # Drafter QK-norm, RoPE, block attention & FP8 Markov beam top-3
│   │   ├── ergo_ops.cu            # Fused spherical residual norms, GPU MoE task/tile builders, uint4 expert norm
│   │   └── exl3_mcg.cu            # EXL3 2bpw/3bpw MCG Tensor Core decode, atomic Split-K & BM=64 prefill
│   └── models/
│       ├── ergo_dspark.cu         # 128K+4K-sink W8A8 FP8 drafter, micro-tree & Chain-16
│       └── ergo_model.cu          # 64-layer Ergo 1.1T forward, LCP cache & lossless tree/PLD-32 decode
├── tests/                         # Hardware unit & numerical verification tests
│   ├── test_attention.cu
│   ├── test_ergo_ops.cu
│   ├── test_exl3.cu
│   └── test_roce.cu
└── tools/
    ├── shard_ergo.py              # Offline 4-rank TP4+EP4 safetensors pre-sharder
    ├── serve_openai.py            # OpenAI-compatible HTTP/SSE server (/v1/chat/completions)
    ├── launch_4spark.sh           # 4-node RoCEv2 cluster launcher
    └── bench_openai.py            # End-to-end throughput & quality benchmark script
```

---

## Setup & Usage on 4× DGX Spark

### 1. Prerequisites
- 4× NVIDIA DGX Spark (`GB10`, CUDA 12.8+ / 13.x with `sm_121` support, `libibverbs-dev`).
- Switched 100 GbE RoCEv2 fabric (`MTU 9000`, consistent IPv4 RoCEv2 GID index `3` on `rocep1s0f0`, e.g. `10.0.40.1`..`10.0.40.4`).
- Disable CX7 PCIe hotplug trigger on all nodes (`sudo mv /etc/nvidia/cx7-hotplug-enabled /root/cx7-hotplug-enabled.backup`).

### 2. Build on All 4 Nodes
```bash
export PATH=/usr/local/cuda/bin:$PATH
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DSPARK_CUDA_ARCH=121
cmake --build build -j8
```

### 3. Run Hardware & Numerical Unit Tests
```bash
./build/test_ergo_ops
./build/test_attention
./build/test_exl3
```

### 4. Pre-Shard Checkpoint Once Per Rank (Optional, Recommended for Fast ~104s Cold Boot)
```bash
python3 tools/shard_ergo.py \
    --src ~/Ergo-1.1T-EXL3-4x-DGX-Sparks \
    --dst ~/ergo-sharded \
    --rank 0 --world 4   # run with --rank 0..3 on each corresponding Spark
```

### 5. Launch the 4-Spark OpenAI API Server (`1M` Context)
```bash
SPARK_NODES="10.0.40.1 10.0.40.2 10.0.40.3 10.0.40.4" \
MAX_SEQ=1048576 \
CHUNK=8192 \
PORT=8888 \
./tools/launch_4spark.sh ~/ergo-sharded
```

### 6. Query with Adjustable Reasoning Effort (`off` | `low` | `medium` | `high` | `max`)
Thinking (`<ctrl1>..<ctrl2>`) is enabled by default (`DEFAULT_ENABLE_THINKING = True`) using Ergo's official `chat_template.jinja`, and can be controlled per request via `reasoning_effort` or `chat_template_kwargs.enable_thinking`:

```bash
curl http://127.0.0.1:8888/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Ergo-1.1T-EXL3",
    "messages": [{"role": "user", "content": "Design a lock-free MPMC ring buffer in C++20."}],
    "reasoning_effort": "medium",
    "max_tokens": 2048,
    "temperature": 0.6,
    "stream": true
  }'
```

---

## License & Attribution

- **SparkEngine source code:** MIT License.
- **Model checkpoints:** Ensure compliance with the upstream licenses for [`Mia-AiLab/Ergo-1.1T-EXL3-4x-DGX-Sparks`](https://huggingface.co/Mia-AiLab/Ergo-1.1T-EXL3-4x-DGX-Sparks) and [`Amazon-FMR/Ergo-dspark`](https://huggingface.co/Amazon-FMR/Ergo-dspark).
