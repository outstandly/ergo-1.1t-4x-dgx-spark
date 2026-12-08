# Ergo 1.1T on 4× NVIDIA DGX Spark — 90–137 tok/s Decode, 1,523 tok/s Cold Prefill & 1M Context

A **complete, standalone bare-metal C++20/CUDA + direct `libibverbs` RoCEv2 distributed inference engine (`SparkEngine`)** purpose-built to run **Amazon Ergo 1.1T** (`1.1T` total / `55B` active MoE, `256` routed experts @ `2.50 bpw` EXL3 MCG + `Ergo-dspark`) at hardware-roof speed across **4× NVIDIA DGX Spark (`GB10`, `sm_121`)** nodes.

- **Ready to clone, build, and run directly:** Nothing to patch into vLLM, SGLang, or external Docker images — this repository contains the entire C++20/CUDA engine, EXL3 Tensor Core kernels, `libibverbs` RoCEv2 RDMA communicator, `Ergo-dspark` speculative tree/chain engine, pre-sharding tool, and OpenAI-compatible HTTP/SSE server.
- **Zero quality loss:** No Python hot path, no PyTorch, no NCCL, and no lossy target-model shortcuts — exact FP32 spherical residuals and RMSNorms, exact BF16 sigmoid top-8 router, exact BF16 512-window local KV rings, dynamic per-head-token FP8 global KV cache (`cos = 0.99968`), and 100% mathematically lossless speculative tree verification for both greedy (`temperature = 0`) and stochastic (`temperature > 0`) sampling.
- **Full thinking / reasoning control:** Official `chat_template.jinja` thinking (`<ctrl1>..<ctrl2>`) is enabled by default with per-request `reasoning_effort` (`off`, `low`, `medium`, `high`, `max`).

---

## Hardware-Verified Benchmarks (4× NVIDIA DGX Spark)

**Cluster:** 4× NVIDIA DGX Spark (`GB10` Grace Blackwell `sm_121`, 48 SMs, 24 MB L2, 128 GB unified LPDDR5X @ 273 GB/s peak per node) connected via a switched 100 GbE RoCEv2 fabric (`rocep1s0f0`, MTU 9000, GID index 3).  
**Checkpoints:** [`Mia-AiLab/Ergo-1.1T-EXL3-4x-DGX-Sparks`](https://huggingface.co/Mia-AiLab/Ergo-1.1T-EXL3-4x-DGX-Sparks) (`up_proj = 2 bpw`, `down_proj = 3 bpw`, `2.50 bpw` MCG EXL3) + [`Amazon-FMR/Ergo-dspark`](https://huggingface.co/Amazon-FMR/Ergo-dspark) (5-layer TP4 drafter).

| Workload | Prompt Context | Throughput | Speculative Acceptance | Notes |
| --- | ---: | ---: | ---: | --- |
| **Decode — Code copy-edit / refactor (`PLD-64`)** | 444 – 2.5K | **123.2 – 137.2 tok/s** | 35.4 – 40.3 tok/blk | Exact lossless code edits (`157–195 tok/s` peak blocks, `90.6 tok/s` e2e incl. 2.5K cold prefill) |
| **Decode — Multi-method code refactoring** | 21.2K | **86.4 – 92.6 tok/s** | 18.3 – 20.0 tok/blk | 640-token TypeScript module evolution |
| **Decode — In-place multi-module file edit** | 20.6K | **75.8 – 81.4 tok/s** | 15.8 – 17.9 tok/blk | 768-token full-module edit adding fields & filters |
| **Decode — Live multi-turn IDE / agent sessions** | 75K – 85K | **47.8 – 55.0 tok/s** | 9.1 – 10.7 tok/blk | Thinking **ON** (`reasoning_effort=medium`) |
| **Decode — 100% novel C++20 systems code** | 92 – 104 | **36.4 – 42.0 tok/s** | 5.1 – 5.9 tok/blk | Lock-free SPSC/MPMC ring buffer, 0% prompt overlap (`2.5×` over `T=1`) |
| **Decode — Thinking-ON bugfix (`<ctrl1>..<ctrl2>`)** | 218 – 20.6K | **24.9 – 34.4 tok/s** | 3.1 – 4.6 tok/blk | Thinking **ON** (`effort=medium/high`, `temp=0.0` & `0.6`) |
| **Prefill — LCP prefix-cached multi-turn** | 20.6K – 83.6K | **302,129 – 323,069 tok/s** | — | **`0.258 s` TTFT** on an 83,630-token prompt |
| **Prefill — Cold 8K chunk (`--chunk 8192`)** | 8K – 15K | **1,468 – 1,523 tok/s** | — | **+25–27% faster cold prefill** via fused `m16n8k32` FP8 EXL3 + 8-subchunk pipelined RoCEv2 (`95%` of 100 GbE line rate) |
| **Max Context & Preallocated KV Cache** | **1,048,576 (`1M`)** | **9.09 GiB / Spark** | — | + `128K` (+ `4K` sink) drafter ring, **6.4–9.4 GiB free RAM/Spark** |

### Single-Pass 64-Layer Hardware X-Ray (`[prof]` on GB10)

| Forward Shape | Total (`64` layers) | `attn_gemm` | `flash` | `attn_roce` | `router` | `exl3 + shared` | `moe_roce` | `norms` | `lm_head` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`T = 1`** (single-token roof: `15.2 tok/s`) | **65.67 ms** | 14.0 ms | 1.5 ms | 1.6 ms | 1.9 ms | 25.4 ms | 13.4 ms | 2.2 ms | 2.4 ms |
| **`T = 5`** (speculative verify) | **105.04 ms** | 14.1 ms | 2.9 ms | 3.6 ms | 4.0 ms | 54.8 ms | 20.2 ms | 2.2 ms | 2.4 ms |
| **`T = 9`** (speculative tree verify) | **123.31 ms** | 14.1 ms | 3.2 ms | 2.7 ms | 4.2 ms | 65.4 ms | 27.9 ms | 2.3 ms | 2.5 ms |
| **`T = 8192`** (cold prefill chunk, **`1,523 tok/s`**) | **5,378.0 ms** | 395.6 ms | 199.3 ms | 603.9 ms | 66.4 ms | 2,565.1 ms | 985.8 ms | 482.0 ms | — |

Standalone EXL3 MCG kernel microbenchmarks (`./build/test_exl3` & FP8 MMA benchmarks on a single GB10):
- **Small-M decode (`M = 1`):** `201.6 GB/s` effective (`2 bpw` `[8192 -> 4096]`), `324.8 GB/s` effective decompressed (`3 bpw` `[4096 -> 8192]`, ~97% of physical LPDDR5X roof).
- **Fused FP8 `m16n8k32` grouped prefill (`BM=128/64, KT=64`):** **`102 – 128.6 TFLOPS`** (`2 bpw`) and **`95 – 117.3 TFLOPS`** (`3 bpw`) with zero unpack DRAM (`cos = 0.99831`, `BM=64 vs BM=128 max_diff = 0.000e+00`).

---

## Step-by-Step Setup on 4× NVIDIA DGX Spark

All file paths should match across the 4 nodes (e.g. `~/ergo-1.1t-4x-dgx-spark`, `~/ergo-sharded`, `~/ergo-dspark`).

### 1. Prerequisites
- **4× NVIDIA DGX Spark** (or ASUS Ascent GX10 — same 128 GB `GB10` board) with CUDA (`nvcc` supporting `sm_121`), CMake `>= 3.24`, and `libibverbs-dev`:
  ```bash
  sudo apt-get update && sudo apt-get install -y build-essential cmake ninja-build libibverbs-dev python3-pip
  pip3 install --user numpy tokenizers jinja2 huggingface_hub
  ```
- **100 GbE RoCEv2 network:** Assign static IPs (e.g. `10.0.40.1` .. `10.0.40.4`), `MTU 9000`, IPv6 disabled on the RoCE profile so IPv4 RoCEv2 lands consistently on **GID index `3`** (`rocep1s0f0`) across all 4 nodes.
- **Disable the ConnectX-7 PCIe hotplug trigger on all 4 nodes** before rebooting individual machines:
  ```bash
  sudo mv /etc/nvidia/cx7-hotplug-enabled /root/cx7-hotplug-enabled.backup 2>/dev/null || true
  ```

### 2. Clone & Build on All 4 Sparks
```bash
git clone https://github.com/outstandly/ergo-1.1t-4x-dgx-spark.git ~/ergo-1.1t-4x-dgx-spark
cd ~/ergo-1.1t-4x-dgx-spark

export PATH=/usr/local/cuda/bin:$PATH
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DSPARK_CUDA_ARCH=121
cmake --build build -j8
```

Verify the CUDA kernels on any node:
```bash
./build/test_ergo_ops
./build/test_attention
./build/test_exl3
```

### 3. Download Checkpoints & Pre-Shard (`~91 GiB` per Spark)
1. Download **`Amazon-FMR/Ergo-dspark`** (`~6.5 GB`) onto all 4 nodes at `~/ergo-dspark`:
   ```bash
   huggingface-cli download Amazon-FMR/Ergo-dspark --local-dir ~/ergo-dspark
   ```
2. Download **`Mia-AiLab/Ergo-1.1T-EXL3-4x-DGX-Sparks`** (`~390 GB`) onto **one** Spark (or an external NVMe), then split it into 4 per-rank TP4+EP4 directories (`rank_0`..`rank_3`, `~91 GiB` each — saving `~300 GB` of disk per node and cutting cold boot to `~104 s`):
   ```bash
   huggingface-cli download Mia-AiLab/Ergo-1.1T-EXL3-4x-DGX-Sparks --local-dir ~/Ergo-1.1T-EXL3-4x-DGX-Sparks

   python3 ~/ergo-1.1t-4x-dgx-spark/tools/shard_ergo.py \
       --src ~/Ergo-1.1T-EXL3-4x-DGX-Sparks \
       --out ~/ergo-sharded \
       --world 4
   ```
3. Copy each rank's `~91 GiB` shard + root tokenizer/config metadata over 100 GbE (`10.0.40.1`..`10.0.40.4`):
   ```bash
   NODES=("10.0.40.1" "10.0.40.2" "10.0.40.3" "10.0.40.4")
   for r in 0 1 2 3; do
       ip="${NODES[$r]}"
       ssh "$ip" "mkdir -p ~/ergo-sharded/rank_${r}"
       rsync -a ~/ergo-sharded/*.json ~/ergo-sharded/*.jinja "${ip}:~/ergo-sharded/" 2>/dev/null || true
       rsync -a --info=progress2 ~/ergo-sharded/rank_${r}/ "${ip}:~/ergo-sharded/rank_${r}/"
   done
   ```
   *(Note: `SparkEngine` can also load directly from a full unsharded `~/Ergo-1.1T-EXL3-4x-DGX-Sparks` directory on every node if you skip pre-sharding — it slices TP4/EP4 tensors automatically at startup.)*

### 4. Launch the 4-Spark OpenAI API Server (`1M` Context)
Run on Rank 0 (`10.0.40.1`, with passwordless SSH to Ranks 1–3):
```bash
cd ~/ergo-1.1t-4x-dgx-spark
SPARK_NODES="10.0.40.1 10.0.40.2 10.0.40.3 10.0.40.4" \
MASTER_IP="10.0.40.1" \
HCA="rocep1s0f0" \
GID=3 \
MAX_SEQ=1048576 \
CHUNK=8192 \
PORT=8888 \
./tools/launch_4spark.sh ~/ergo-sharded
```

### 5. Query the OpenAI-Compatible API (`off` | `low` | `medium` | `high` | `max` Thinking)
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

Live endpoints exposed on Rank 0:
- `POST /v1/chat/completions` & `POST /v1/completions` (streaming SSE & non-streaming, tool calls, reasoning content split)
- `GET /v1/models`, `GET /health`, `GET /v1/stats`
- `POST /debug/config` (live runtime tuning for `profile`, `dspark_conf`, `tree_nodes`, `enable_thinking`)

---

## Key Architecture & Optimizations

### 1. Register-Level EXL3 MCG Tensor Core Kernels (`src/kernels/exl3_mcg.cu`)
- **Fused Blackwell FP8 `m16n8k32` Prefill (`BM=128` + `BM=64`, `KT=64`):** Unpacks 2-bit and 3-bit MCG trellis words directly into FP8 `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` fragments using a zero-`HMUL2` `0x4B604B60` (`×16` exponent-shift) codebook decode, hardware `ldmatrix.x4` shared-memory loads, software-pipelined double-buffered `s_a`, and compile-time unrolled fused `FWHT-128 + ReLU²` epilogues — reaching **`102–128.6 TFLOPS`** with zero unpack DRAM and zero host syncs. Hybrid `BM=128` (`m >= 65`) + `BM=64` (`m <= 64`, 80 regs, 3 CTAs/SM) eliminates partial-tile waste.
- **Direct FP16 `m16n8k16` & Self-Resetting Atomic `Split-K=4` Decode (`up_proj`):** Splits active local experts across the K dimension with L2-resident partial accumulation and self-zeroing atomic completion counters (`0` `cudaMemsetAsync` launches per layer, ~97% of 273 GB/s LPDDR5X peak).
- **Zero-Spill Fused Norms & Direct BF16-Out FP8 GEMMs (`src/kernels/ergo_ops.cu`, `src/models/ergo_model.cu`):** Fuses `spherical_residual_norm_ab` directly into per-row FP8 activations (skipping dead BF16 writes on post-FFN norms), fuses `dequant_bf16 + ReLU² + per-row FP8 quant` on `shared_up`/`dense_up`, and runs compile-time-unrolled `uint4` register-resident `expert_rmsnorm_weighted_sum` (`0 bytes stack frame`, `max_err = 0.000e+00`).

### 2. Direct `libibverbs` Zero-Copy RoCEv2 Communicator (`src/comm/roce_comm.cu`)
- **Unified-memory zero-copy RDMA:** Registers `cudaHostAllocMapped` memory directly with `ibv_reg_mr` on `GB10`'s coherent Grace-Blackwell interconnect. GPU kernels signal completion directly to the RDMA polling loop via `__threadfence_system()` + `atomicExch_system`, and NICs push `IBV_WR_RDMA_WRITE` + inline completion flags with deterministic rank-order reduction (`rank 0 + rank 1 + rank 2 + rank 3`).
- **1-Round One-Shot Block-128 FP8 Decode Wire (`< 2 MiB`):** Compresses all decode and speculative-verify (`T <= 64`) MoE/attention payloads by `1.94×` into E4M3 + per-128-element FP32 scales in a single RDMA round.
- **8-Subchunk Pipelined FP8 Reduce-Scatter + AllGather (`>= 16 MiB`) + Dual-Channel Overlap:** Overlaps GPU `pack(s+1)`, `reduce(s)`, and `unpack(s-1)` behind active 100 GbE RDMA transfers, hitting **`603.9 ms` (`95%` of 100 GbE line rate)** on `T=8192`, while a non-preempting dedicated second RoCEv2 channel (`comm_shared_`) overlaps shared-expert AllReduce 100% behind EXL3 compute.
- **Zero-D2D-copy `all_gather_host`:** Reads tiny distributed argmax, beam-top3, and Gumbel-sampler summaries straight out of coherent mapped RDMA receive slots in ~30 ns (`0` `cudaMemcpyAsync` or `cudaStreamSynchronize` calls).

### 3. `1M`-Token Hybrid Exact-BF16 / Algebraic Zero-Multiply FP8 KV Cache (`src/kernels/attention.cu`, `include/spark/kv_cache.h`)
- **Hybrid 48-local / 16-global layout:** Ergo's 48 interleaved-RoPE sliding-window layers (`window = 512`) run in **exact BF16** inside a `20,480`-token rollback ring, while the 16 NoPE global full-attention layers store K/V in **per-head-token dynamic FP8 (E4M3 + FP16 scale)** — fitting the entire `1,048,576`-token KV cache in **`9.09 GiB` per Spark** (`cos = 0.99968`).
- **Algebraic Zero-Multiply FP8 FlashDecoding (`T <= 64` verify):** Factors per-token K scales out of the `mma.m16n8k16` inner loop into the online-softmax tile rescale (`3.2×` faster at `69K+` context), paired with a minimum 4-warp (`128`-thread), up-to-64-split GQA-8 shared-KV kernel across all context lengths (`eff_kv >= 1`).

### 4. Lossless Hybrid Speculative Engine: `Ergo-dspark` Micro-Tree + `Chain-16` + Adaptive `PLD-16/32/64` (`src/models/ergo_dspark.cu`, `src/models/ergo_model.cu`)
- **W8A8 FP8 `Ergo-dspark` (`~7.6 ms`):** Fused RMSNorm+FP8 quant and direct BF16-out FP8 GEMMs cut drafter latency by `-1.5 ms/block` while tapping target FP32 hidden states at layers `{1, 16, 31, 46, 61}` into a `128K` (+ `4K` sink) context ring.
- **Selective Block-2 Neural Self-Chaining (`Chain-16`):** When an unbranched 8-step draft spine finishes with high cumulative confidence, `extend_tree_chain2` runs a second unmasked pass to verify up to `16` novel tokens inside the **same `M_pad = 16`** target Tensor Core pass.
- **Adaptive Divergence-Aware `PLD-16 / 32 / 64` (`0.00 ms` propose):** High-precision 8-gram cold entry transitions into 6-gram streak lookup and scales **`16 → 32 → 64` tokens/pass** on verified full hits (amortizing EP4 expert DRAM loads across up to 64 tokens -> **`123–137 tok/s` sustained, `157–195 tok/s` peak blocks**!), while guarding short matches and early divergences inside fast `M_pad = 16` with alt-branch grafting.
- **`5 µs` In-Place Tree Compaction & Distributed GPU Sampler:** Winning non-spine tree paths compact all 64 KV layers and 5 tap buffers in-place on the GPU in `5 µs`, verified by a `0.08 ms` lockstep multi-row Gumbel-Max / Top-K / Top-P GPU sampler.
- **Instant LCP Prefix Rollback & Protected Snapshots:** Automatically rewinds stripped `<ctrl1>..<ctrl2>` thinking blocks from prior turns in `0.00 ms`, and protects active `1K–128K` conversations in 2D-copied GPU snapshots whenever background client title/summary requests arrive.

---

## Repository Structure

```text
ergo-1.1t-4x-dgx-spark/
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

## License & Attribution

- **SparkEngine source code:** MIT License ([`LICENSE`](LICENSE)).
- **Model checkpoints:** Ensure compliance with the upstream licenses for [`Mia-AiLab/Ergo-1.1T-EXL3-4x-DGX-Sparks`](https://huggingface.co/Mia-AiLab/Ergo-1.1T-EXL3-4x-DGX-Sparks) and [`Amazon-FMR/Ergo-dspark`](https://huggingface.co/Amazon-FMR/Ergo-dspark).
