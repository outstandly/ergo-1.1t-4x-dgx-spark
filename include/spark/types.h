#pragma once

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cublasLt.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace spark {

#define SPARK_CUDA_CHECK(expr)                                                               \
    do {                                                                                     \
        cudaError_t _err = (expr);                                                           \
        if (_err != cudaSuccess) {                                                           \
            char _buf[512];                                                                  \
            std::snprintf(_buf, sizeof(_buf), "CUDA error at %s:%d: %s (%d)",                \
                          __FILE__, __LINE__, cudaGetErrorString(_err), (int)_err);          \
            throw std::runtime_error(_buf);                                                  \
        }                                                                                    \
    } while (0)

#define SPARK_CUBLAS_CHECK(expr)                                                             \
    do {                                                                                     \
        cublasStatus_t _st = (expr);                                                         \
        if (_st != CUBLAS_STATUS_SUCCESS) {                                                  \
            char _buf[512];                                                                  \
            std::snprintf(_buf, sizeof(_buf), "cuBLASLt error at %s:%d: status %d",          \
                          __FILE__, __LINE__, (int)_st);                                     \
            throw std::runtime_error(_buf);                                                  \
        }                                                                                    \
    } while (0)

enum class DType : uint8_t {
    BF16 = 0,
    FP16 = 1,
    FP32 = 2,
    INT16 = 3,
    INT32 = 4,
    UINT8 = 5,
    FP8_E4M3 = 6,
};

inline size_t dtype_size(DType dt) {
    switch (dt) {
        case DType::BF16:
        case DType::FP16:
        case DType::INT16: return 2;
        case DType::FP32:
        case DType::INT32: return 4;
        case DType::UINT8:
        case DType::FP8_E4M3: return 1;
    }
    return 0;
}

inline const char* dtype_name(DType dt) {
    switch (dt) {
        case DType::BF16: return "BF16";
        case DType::FP16: return "F16";
        case DType::FP32: return "F32";
        case DType::INT16: return "I16";
        case DType::INT32: return "I32";
        case DType::UINT8: return "U8";
        case DType::FP8_E4M3: return "F8_E4M3";
    }
    return "UNKNOWN";
}

// Owning GPU buffer (regular cudaMalloc or unified/pinned mapped memory)
class DeviceBuffer {
public:
    DeviceBuffer() = default;
    ~DeviceBuffer() { free(); }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    DeviceBuffer(DeviceBuffer&& o) noexcept
        : ptr_(o.ptr_), host_ptr_(o.host_ptr_), bytes_(o.bytes_), mapped_(o.mapped_) {
        o.ptr_ = nullptr;
        o.host_ptr_ = nullptr;
        o.bytes_ = 0;
        o.mapped_ = false;
    }

    DeviceBuffer& operator=(DeviceBuffer&& o) noexcept {
        if (this != &o) {
            free();
            ptr_ = o.ptr_;
            host_ptr_ = o.host_ptr_;
            bytes_ = o.bytes_;
            mapped_ = o.mapped_;
            o.ptr_ = nullptr;
            o.host_ptr_ = nullptr;
            o.bytes_ = 0;
            o.mapped_ = false;
        }
        return *this;
    }

    void alloc(size_t bytes, bool mapped_host = false) {
        free();
        if (bytes == 0) return;
        bytes_ = bytes;
        mapped_ = mapped_host;
        if (mapped_host) {
            SPARK_CUDA_CHECK(cudaHostAlloc(&host_ptr_, bytes, cudaHostAllocMapped));
            SPARK_CUDA_CHECK(cudaHostGetDevicePointer(&ptr_, host_ptr_, 0));
        } else {
            SPARK_CUDA_CHECK(cudaMalloc(&ptr_, bytes));
            host_ptr_ = nullptr;
        }
    }

    void zero(cudaStream_t stream = nullptr) {
        if (ptr_ && bytes_ > 0) {
            SPARK_CUDA_CHECK(cudaMemsetAsync(ptr_, 0, bytes_, stream));
        }
    }

    void free() {
        if (mapped_) {
            if (host_ptr_) cudaFreeHost(host_ptr_);
        } else {
            if (ptr_) cudaFree(ptr_);
        }
        ptr_ = nullptr;
        host_ptr_ = nullptr;
        bytes_ = 0;
        mapped_ = false;
    }

    void* data() const { return ptr_; }
    void* host_data() const { return host_ptr_; }
    template <typename T> T* as() const { return static_cast<T*>(ptr_); }
    template <typename T> T* host_as() const { return static_cast<T*>(host_ptr_); }
    size_t bytes() const { return bytes_; }
    bool empty() const { return ptr_ == nullptr; }

private:
    void* ptr_ = nullptr;
    void* host_ptr_ = nullptr;
    size_t bytes_ = 0;
    bool mapped_ = false;
};

struct FP8Weight {
    DeviceBuffer w_fp8;   // __nv_fp8_e4m3 row-major [N, K]
    DeviceBuffer scale;   // float [N] per-output-channel scale (amax / 448.0f)
    int N = 0;
    int K = 0;
    bool empty() const { return w_fp8.empty(); }
};

struct TensorView {
    void* ptr = nullptr;
    DType dtype = DType::BF16;
    std::vector<int64_t> shape;

    int64_t numel() const {
        if (shape.empty()) return 0;
        int64_t n = 1;
        for (auto d : shape) n *= d;
        return n;
    }
    size_t nbytes() const { return static_cast<size_t>(numel()) * dtype_size(dtype); }
    template <typename T> T* as() const { return static_cast<T*>(ptr); }
};

}  // namespace spark
