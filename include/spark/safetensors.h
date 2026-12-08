#pragma once

#include "spark/types.h"
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace spark {

struct SafeTensorInfo {
    std::string name;
    DType dtype;
    std::vector<int64_t> shape;
    uint64_t data_begin = 0;  // offset from start of tensor data section
    uint64_t data_end = 0;
    size_t nbytes() const { return static_cast<size_t>(data_end - data_begin); }
};

// Lightweight header-only safetensors handle (reads only JSON header; streams data via pread + DONTNEED
// so unified-memory GB10 never duplicates 92 GiB into Linux page cache!).
class SafeTensorsFile {
public:
    SafeTensorsFile() = default;
    ~SafeTensorsFile();

    SafeTensorsFile(const SafeTensorsFile&) = delete;
    SafeTensorsFile& operator=(const SafeTensorsFile&) = delete;
    SafeTensorsFile(SafeTensorsFile&& o) noexcept;
    SafeTensorsFile& operator=(SafeTensorsFile&& o) noexcept;

    void open(const std::string& path);
    void close();

    bool has(const std::string& name) const { return tensors_.count(name) > 0; }
    const SafeTensorInfo& info(const std::string& name) const;
    // Read [offset_in_tensor, offset_in_tensor + len) directly from file into host buffer
    void pread_tensor(const std::string& name, void* dst, size_t offset_in_tensor, size_t len) const;
    // Advise Linux to drop page cache for this file once finished loading
    void drop_page_cache() const;

    const std::unordered_map<std::string, SafeTensorInfo>& all() const { return tensors_; }
    const std::string& path() const { return path_; }

private:
    std::string path_;
    int fd_ = -1;
    size_t file_size_ = 0;
    uint64_t data_offset_ = 0;
    std::unordered_map<std::string, SafeTensorInfo> tensors_;
};

// Multi-file streaming checkpoint reader (supports full HF dirs & pre-sharded rank_0..rank_3 dirs!)
class CheckpointReader {
public:
    CheckpointReader();
    ~CheckpointReader();

    void open_dir(const std::string& dir, int rank = -1);
    bool has(const std::string& name) const;
    const SafeTensorInfo& info(const std::string& name) const;
    void pread_tensor(const std::string& name, void* dst, size_t offset_in_tensor, size_t len) const;
    void drop_all_page_caches() const;

    // Fast streaming GPU loaders (use reusable pinned staging buffer, zero page-cache bloat!)
    void load_to_gpu(const std::string& name, DeviceBuffer& dst, cudaStream_t stream = nullptr) const;
    void load_rows_to_gpu(const std::string& name, int64_t row_start, int64_t row_count,
                          DeviceBuffer& dst, cudaStream_t stream = nullptr) const;
    void load_cols_to_gpu(const std::string& name, int64_t col_start, int64_t col_count,
                          DeviceBuffer& dst, cudaStream_t stream = nullptr) const;

private:
    void ensure_staging(size_t bytes) const;

    std::string dir_;
    std::vector<SafeTensorsFile> files_;
    std::unordered_map<std::string, size_t> tensor_to_file_;
    mutable void* pinned_stage_ = nullptr;
    mutable size_t pinned_cap_ = 0;
    mutable size_t stage_off_ = 0;
    mutable cudaStream_t last_stream_ = nullptr;
};

}  // namespace spark
