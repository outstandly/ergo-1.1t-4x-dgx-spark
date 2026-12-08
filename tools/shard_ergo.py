#!/usr/bin/env python3
"""
Pre-shard Mia-AiLab/Ergo-1.1T-EXL3-4x-DGX-Sparks (390 GB) into 4x ~91 GiB TP4+EP4 rank directories!
Each rank gets:
  - Its 1/4 vocab slice of tok_embeddings.weight & output.weight
  - Replicated F32 norms / spherical residual scales / router weights
  - Its 1/4 TP slice of wqkv, wo, layer 0 dense MLP, MoE shared_up_proj & shared_down_proj
  - Its 64 complete EXL3 routed experts per layer (e in [rank*64, (rank+1)*64)) + expert_output_norm slice

Run on Node 4 (where the full 390 GB download lives), then rsync over 100 GbE (10.0.40.1-3)!
"""

import argparse
import json
import os
import shutil
import struct
import sys
import time
from pathlib import Path
import numpy as np


DTYPE_BYTES = {
    "BF16": 2,
    "F16": 2,
    "F32": 4,
    "I16": 2,
    "I32": 4,
    "U8": 1,
}


def read_st_header(path: Path):
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len))
    return 8 + hdr_len, hdr


def write_safetensors(path: Path, tensors: list[tuple[str, str, list[int], bytes | memoryview]]):
    """Write a safetensors file with zero extra dependencies."""
    header = {}
    offset = 0
    for name, dtype, shape, data in tensors:
        n = len(data)
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + n],
        }
        offset += n
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    # Pad header to 8-byte alignment for clean mmap
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    if pad:
        hdr_bytes += b" " * pad
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for _, _, _, data in tensors:
            f.write(data)


def slice_2d_rows(buf: memoryview, dtype: str, shape: list[int], r0: int, rc: int) -> bytes:
    es = DTYPE_BYTES[dtype]
    row_b = shape[1] * es
    return bytes(buf[r0 * row_b : (r0 + rc) * row_b])


def slice_2d_cols(buf: memoryview, dtype: str, shape: list[int], c0: int, cc: int) -> bytes:
    es = DTYPE_BYTES[dtype]
    rows, cols = shape
    arr = np.frombuffer(buf, dtype=np.uint8).reshape(rows, cols * es)
    return arr[:, c0 * es : (c0 + cc) * es].tobytes()


def slice_wqkv(buf: memoryview, dtype: str, shape: list[int], rank: int, world: int,
               nq: int, nkv: int, hd: int) -> tuple[list[int], bytes]:
    es = DTYPE_BYTES[dtype]
    hidden = shape[1]
    q_tot, kv_tot = nq * hd, nkv * hd
    lq, lkv = q_tot // world, kv_tot // world
    row_b = hidden * es
    parts = [
        buf[(rank * lq) * row_b : ((rank + 1) * lq) * row_b],
        buf[(q_tot + rank * lkv) * row_b : (q_tot + (rank + 1) * lkv) * row_b],
        buf[(q_tot + kv_tot + rank * lkv) * row_b : (q_tot + kv_tot + (rank + 1) * lkv) * row_b],
    ]
    return [lq + 2 * lkv, hidden], b"".join(bytes(p) for p in parts)


def shard_dense_files(src_dir: Path, out_dirs: list[Path], cfg: dict, world: int):
    nq = cfg["num_attention_heads"]
    nkv = cfg["num_key_value_heads"]
    hd = cfg["head_dim"]
    dense_files = sorted(src_dir.glob("model-dense-*.safetensors"))
    print(f"[shard] Sharding {len(dense_files)} dense files across {world} ranks...", flush=True)

    for idx, sf in enumerate(dense_files):
        if all((out_dirs[r] / sf.name).exists() for r in range(world)):
            continue
        t0 = time.time()
        data_off, hdr = read_st_header(sf)
        raw = sf.read_bytes()
        mv = memoryview(raw)[data_off:]

        per_rank = [[] for _ in range(world)]
        for name, meta in hdr.items():
            if name == "__metadata__":
                continue
            dtype = meta["dtype"]
            shape = meta["shape"]
            b0, b1 = meta["data_offsets"]
            tmv = mv[b0:b1]

            if name in ("tok_embeddings.weight", "output.weight"):
                rc = shape[0] // world
                for r in range(world):
                    per_rank[r].append((name, dtype, [rc, shape[1]], slice_2d_rows(tmv, dtype, shape, r * rc, rc)))
            elif name.endswith(".attention.wqkv.weight"):
                for r in range(world):
                    ns, nb = slice_wqkv(tmv, dtype, shape, r, world, nq, nkv, hd)
                    per_rank[r].append((name, dtype, ns, nb))
            elif name.endswith(".attention.wo.weight"):
                cc = shape[1] // world
                for r in range(world):
                    per_rank[r].append((name, dtype, [shape[0], cc], slice_2d_cols(tmv, dtype, shape, r * cc, cc)))
            elif name.endswith(".feed_forward.up.weight"):
                rc = shape[0] // world
                for r in range(world):
                    per_rank[r].append((name, dtype, [rc, shape[1]], slice_2d_rows(tmv, dtype, shape, r * rc, rc)))
            elif name.endswith(".feed_forward.down.weight"):
                cc = shape[1] // world
                for r in range(world):
                    per_rank[r].append((name, dtype, [shape[0], cc], slice_2d_cols(tmv, dtype, shape, r * cc, cc)))
            elif name.endswith(".feed_forward.shared_up_proj"):
                # Native Ergo [in, out] -> col-shard across out
                cc = shape[1] // world
                for r in range(world):
                    per_rank[r].append((name, dtype, [shape[0], cc], slice_2d_cols(tmv, dtype, shape, r * cc, cc)))
            elif name.endswith(".feed_forward.shared_down_proj"):
                # Native Ergo [in, out] -> row-shard across in
                rc = shape[0] // world
                for r in range(world):
                    per_rank[r].append((name, dtype, [rc, shape[1]], slice_2d_rows(tmv, dtype, shape, r * rc, rc)))
            elif name.endswith(".feed_forward.expert_output_norm.scale"):
                rc = shape[0] // world
                for r in range(world):
                    per_rank[r].append((name, dtype, [rc, shape[1]], slice_2d_rows(tmv, dtype, shape, r * rc, rc)))
            else:
                # Replicated (norms, residual scales, gate_kernel, router_bias, shared_expert_output_norm)
                for r in range(world):
                    per_rank[r].append((name, dtype, shape, tmv))

        for r in range(world):
            write_safetensors(out_dirs[r] / sf.name, per_rank[r])
        print(f"  [{idx+1}/{len(dense_files)}] {sf.name} done in {time.time()-t0:.1f}s", flush=True)


def shard_expert_files(src_dir: Path, out_dirs: list[Path], cfg: dict, world: int):
    num_experts = cfg["num_experts"]
    per_rank_e = num_experts // world
    expert_files = sorted(src_dir.glob("model-experts-*.safetensors"))
    print(f"[shard] Sharding {len(expert_files)} EXL3 expert files across {world} ranks ({per_rank_e} experts/rank)...", flush=True)

    for idx, sf in enumerate(expert_files):
        if all((out_dirs[r] / sf.name).exists() for r in range(world)):
            continue
        t0 = time.time()
        data_off, hdr = read_st_header(sf)
        raw = sf.read_bytes()
        mv = memoryview(raw)[data_off:]

        per_rank = [[] for _ in range(world)]
        for name, meta in hdr.items():
            if name == "__metadata__":
                continue
            # Parse expert index from `model.layers.L.mlp.experts.E.xxx`
            parts = name.split(".")
            e_idx = int(parts[parts.index("experts") + 1])
            r = e_idx // per_rank_e
            b0, b1 = meta["data_offsets"]
            per_rank[r].append((name, meta["dtype"], meta["shape"], mv[b0:b1]))

        for r in range(world):
            write_safetensors(out_dirs[r] / sf.name, per_rank[r])
        if (idx + 1) % 8 == 0 or idx + 1 == len(expert_files):
            print(f"  [{idx+1}/{len(expert_files)}] {sf.name} done ({time.time()-t0:.1f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="Full downloaded Ergo model directory")
    ap.add_argument("--out", required=True, help="Output base directory (creates rank_0..rank_{W-1})")
    ap.add_argument("--world", type=int, default=4)
    args = ap.parse_args()

    src_dir = Path(args.src)
    out_base = Path(args.out)
    cfg = json.loads((src_dir / "config.json").read_text())

    out_dirs = []
    for r in range(args.world):
        d = out_base / f"rank_{r}"
        d.mkdir(parents=True, exist_ok=True)
        for meta_file in ("config.json", "generation_config.json", "tokenizer.json",
                          "tokenizer_config.json", "quantization_details.json"):
            if (src_dir / meta_file).exists():
                shutil.copy2(src_dir / meta_file, d / meta_file)
        out_dirs.append(d)

    # Also copy metadata to out_base so config.json exists at root
    for meta_file in ("config.json", "generation_config.json", "tokenizer.json",
                      "tokenizer_config.json", "quantization_details.json"):
        if (src_dir / meta_file).exists():
            shutil.copy2(src_dir / meta_file, out_base / meta_file)

    t0 = time.time()
    shard_dense_files(src_dir, out_dirs, cfg, args.world)
    shard_expert_files(src_dir, out_dirs, cfg, args.world)
    print(f"[shard] ALL DONE in {time.time()-t0:.1f}s! Pre-sharded directories ready at {out_base}/rank_*", flush=True)


if __name__ == "__main__":
    main()
