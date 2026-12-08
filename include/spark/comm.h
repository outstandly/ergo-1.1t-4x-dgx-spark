#pragma once

#include "spark/types.h"
#include <cstdint>
#include <memory>
#include <string>

namespace spark {

// Pluggable distributed communication backend.
// Guarantees fixed rank-order summation (rank 0 + rank 1 + ... + rank W-1)
// so every rank produces bit-identical results!
class CommBackend {
public:
    virtual ~CommBackend() = default;

    virtual int rank() const = 0;
    virtual int world_size() const = 0;

    // All-reduce sum of count elements (BF16 or FP32) from src -> dst on CUDA stream.
    // src and dst may alias.
    virtual void all_reduce_sum(const void* src, void* dst, size_t count, DType dtype,
                                cudaStream_t stream) = 0;

    // All-gather count elements per rank: dst has world_size * count elements.
    virtual void all_gather(const void* src, void* dst, size_t count, DType dtype,
                            cudaStream_t stream) = 0;

    // Zero-D2D-copy host AllGather: gathers `count` device elements per rank directly into host buffer `dst_host`
    // (`world_size * count` elements) without extra GPU D2D copies or cudaStreamSynchronize!
    virtual void all_gather_host(const void* src_dev, void* dst_host, size_t count, DType dtype,
                                 cudaStream_t stream) {
        all_gather(src_dev, dst_host, count, dtype, stream);
        SPARK_CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    // Broadcast raw host bytes from rank 0 to all ranks (control plane: token IDs, commands).
    virtual void broadcast_host(void* buf, size_t bytes) = 0;

    // Host barrier across all ranks.
    virtual void barrier() = 0;

    // Optional toggle for sub-chunk RDMA pipelining (disabled on background comm_shared_ to avoid preempting EXL3).
    virtual void set_pipelined(bool /*enable*/) {}
};

// Single-GPU no-op communicator (zero overhead)
std::unique_ptr<CommBackend> create_single_comm();

// Direct RoCEv2 (libibverbs) One-Shot AllReduce communicator over switched 100 GbE fabric
// Uses GB10 unified pinned mapped memory (cudaHostAllocMapped + ibv_reg_mr) for zero-copy RDMA!
std::unique_ptr<CommBackend> create_roce_comm(
    int rank,
    int world_size,
    const std::string& master_ip,
    int master_port,
    const std::string& hca_name = "rocep1s0f0",
    int gid_index = 3,
    size_t max_chunk_bytes = 128 * 1024 * 1024);

}  // namespace spark
