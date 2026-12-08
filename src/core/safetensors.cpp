#include "spark/safetensors.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cstring>
#include <filesystem>
#include <stdexcept>

namespace fs = std::filesystem;

namespace spark {
namespace {

DType parse_st_dtype(const std::string& s) {
    if (s == "BF16") return DType::BF16;
    if (s == "F16") return DType::FP16;
    if (s == "F32") return DType::FP32;
    if (s == "I16") return DType::INT16;
    if (s == "I32") return DType::INT32;
    if (s == "U8") return DType::UINT8;
    if (s == "F8_E4M3") return DType::FP8_E4M3;
    throw std::runtime_error("Unsupported safetensors dtype: " + s);
}

void pread_full(int fd, void* dst, size_t len, off_t off) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    while (len > 0) {
        ssize_t n = ::pread(fd, p, len, off);
        if (n <= 0) throw std::runtime_error("pread failed on safetensors file");
        p += n;
        off += n;
        len -= static_cast<size_t>(n);
    }
}

class HeaderParser {
public:
    HeaderParser(const char* data, size_t len) : d_(data), len_(len), pos_(0) {}

    void parse(std::unordered_map<std::string, SafeTensorInfo>& out) {
        skip_ws();
        expect('{');
        skip_ws();
        if (peek() == '}') return;
        while (pos_ < len_) {
            skip_ws();
            std::string key = parse_str();
            skip_ws();
            expect(':');
            skip_ws();
            if (key == "__metadata__") {
                skip_any();
            } else {
                SafeTensorInfo info;
                info.name = key;
                parse_tensor_obj(info);
                out[key] = std::move(info);
            }
            skip_ws();
            if (peek() == ',') { ++pos_; continue; }
            if (peek() == '}') { ++pos_; break; }
            throw std::runtime_error("Malformed safetensors JSON header near offset " + std::to_string(pos_));
        }
    }

private:
    void skip_ws() {
        while (pos_ < len_ && std::isspace(static_cast<unsigned char>(d_[pos_]))) ++pos_;
    }
    char peek() const { return pos_ < len_ ? d_[pos_] : '\0'; }
    void expect(char c) {
        if (peek() != c) throw std::runtime_error(std::string("Expected '") + c + "' in safetensors header");
        ++pos_;
    }
    std::string parse_str() {
        expect('"');
        std::string s;
        while (pos_ < len_) {
            char c = d_[pos_++];
            if (c == '"') return s;
            if (c == '\\' && pos_ < len_) s.push_back(d_[pos_++]);
            else s.push_back(c);
        }
        throw std::runtime_error("Unterminated string in safetensors header");
    }
    uint64_t parse_u64() {
        skip_ws();
        uint64_t v = 0;
        while (pos_ < len_ && std::isdigit(static_cast<unsigned char>(d_[pos_]))) {
            v = v * 10 + static_cast<uint64_t>(d_[pos_++] - '0');
        }
        return v;
    }
    void skip_any() {
        skip_ws();
        char c = peek();
        if (c == '"') { parse_str(); }
        else if (c == '{') {
            ++pos_; skip_ws(); if (peek() == '}') { ++pos_; return; }
            while (pos_ < len_) {
                skip_ws(); parse_str(); skip_ws(); expect(':'); skip_any(); skip_ws();
                if (peek() == ',') { ++pos_; continue; }
                if (peek() == '}') { ++pos_; break; }
            }
        } else if (c == '[') {
            ++pos_; skip_ws(); if (peek() == ']') { ++pos_; return; }
            while (pos_ < len_) {
                skip_any(); skip_ws();
                if (peek() == ',') { ++pos_; continue; }
                if (peek() == ']') { ++pos_; break; }
            }
        } else {
            while (pos_ < len_ && d_[pos_] != ',' && d_[pos_] != '}' && d_[pos_] != ']' &&
                   !std::isspace(static_cast<unsigned char>(d_[pos_]))) ++pos_;
        }
    }
    void parse_tensor_obj(SafeTensorInfo& info) {
        expect('{');
        skip_ws();
        while (pos_ < len_) {
            skip_ws();
            std::string k = parse_str();
            skip_ws(); expect(':'); skip_ws();
            if (k == "dtype") info.dtype = parse_st_dtype(parse_str());
            else if (k == "shape") {
                expect('['); skip_ws();
                if (peek() != ']') {
                    while (true) {
                        info.shape.push_back(static_cast<int64_t>(parse_u64()));
                        skip_ws();
                        if (peek() == ',') { ++pos_; continue; }
                        break;
                    }
                }
                expect(']');
            } else if (k == "data_offsets") {
                expect('[');
                info.data_begin = parse_u64();
                skip_ws(); expect(',');
                info.data_end = parse_u64();
                skip_ws(); expect(']');
            } else {
                skip_any();
            }
            skip_ws();
            if (peek() == ',') { ++pos_; continue; }
            if (peek() == '}') { ++pos_; break; }
        }
    }
    const char* d_;
    size_t len_;
    size_t pos_;
};

}  // namespace

SafeTensorsFile::~SafeTensorsFile() { close(); }

SafeTensorsFile::SafeTensorsFile(SafeTensorsFile&& o) noexcept
    : path_(std::move(o.path_)),
      fd_(o.fd_),
      file_size_(o.file_size_),
      data_offset_(o.data_offset_),
      tensors_(std::move(o.tensors_)) {
    o.fd_ = -1;
    o.file_size_ = 0;
    o.data_offset_ = 0;
}

SafeTensorsFile& SafeTensorsFile::operator=(SafeTensorsFile&& o) noexcept {
    if (this != &o) {
        close();
        path_ = std::move(o.path_);
        fd_ = o.fd_;
        file_size_ = o.file_size_;
        data_offset_ = o.data_offset_;
        tensors_ = std::move(o.tensors_);
        o.fd_ = -1;
        o.file_size_ = 0;
        o.data_offset_ = 0;
    }
    return *this;
}

void SafeTensorsFile::open(const std::string& path) {
    close();
    path_ = path;
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) throw std::runtime_error("Failed to open safetensors file: " + path);

    struct stat st {};
    if (::fstat(fd_, &st) != 0) { close(); throw std::runtime_error("fstat failed: " + path); }
    file_size_ = static_cast<size_t>(st.st_size);
    if (file_size_ < 8) { close(); throw std::runtime_error("Safetensors file too small: " + path); }

    uint64_t hdr_len = 0;
    pread_full(fd_, &hdr_len, 8, 0);
    if (8 + hdr_len > file_size_) { close(); throw std::runtime_error("Invalid safetensors header: " + path); }
    data_offset_ = 8 + hdr_len;

    std::string hdr_buf(static_cast<size_t>(hdr_len), '\0');
    pread_full(fd_, hdr_buf.data(), static_cast<size_t>(hdr_len), 8);
    HeaderParser parser(hdr_buf.data(), hdr_buf.size());
    parser.parse(tensors_);
}

void SafeTensorsFile::close() {
    if (fd_ >= 0) {
        drop_page_cache();
        ::close(fd_);
        fd_ = -1;
    }
    file_size_ = 0;
    data_offset_ = 0;
    tensors_.clear();
}

void SafeTensorsFile::drop_page_cache() const {
    if (fd_ >= 0 && file_size_ > 0) {
#if defined(__linux__)
        ::posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED);
#endif
    }
}

const SafeTensorInfo& SafeTensorsFile::info(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) throw std::runtime_error("Tensor not found in " + path_ + ": " + name);
    return it->second;
}

void SafeTensorsFile::pread_tensor(const std::string& name, void* dst, size_t offset_in_tensor, size_t len) const {
    const auto& inf = info(name);
    off_t off = static_cast<off_t>(data_offset_ + inf.data_begin + offset_in_tensor);
    pread_full(fd_, dst, len, off);
}

CheckpointReader::CheckpointReader() = default;

CheckpointReader::~CheckpointReader() {
    if (last_stream_) {
        cudaStreamSynchronize(last_stream_);
        last_stream_ = nullptr;
    }
    drop_all_page_caches();
    if (pinned_stage_) {
        cudaFreeHost(pinned_stage_);
        pinned_stage_ = nullptr;
        pinned_cap_ = 0;
    }
}

void CheckpointReader::ensure_staging(size_t bytes) const {
    if (bytes <= pinned_cap_) return;
    if (last_stream_) cudaStreamSynchronize(last_stream_);
    if (pinned_stage_) cudaFreeHost(pinned_stage_);
    size_t alloc_b = std::max<size_t>(bytes, 64 * 1024 * 1024);
    SPARK_CUDA_CHECK(cudaHostAlloc(&pinned_stage_, alloc_b, cudaHostAllocDefault));
    pinned_cap_ = alloc_b;
    stage_off_ = 0;
}

void CheckpointReader::open_dir(const std::string& dir, int rank) {
    dir_ = dir;
    files_.clear();
    tensor_to_file_.clear();

    fs::path scan_dir = dir;
    if (rank >= 0) {
        fs::path rank_sub = fs::path(dir) / ("rank_" + std::to_string(rank));
        if (fs::exists(rank_sub) && fs::is_directory(rank_sub)) scan_dir = rank_sub;
    }

    std::vector<std::string> paths;
    for (const auto& entry : fs::directory_iterator(scan_dir)) {
        if (entry.is_regular_file() && entry.path().extension() == ".safetensors") {
            paths.push_back(entry.path().string());
        }
    }
    std::sort(paths.begin(), paths.end());
    if (paths.empty()) throw std::runtime_error("No .safetensors files found in: " + scan_dir.string());

    files_.reserve(paths.size());
    for (size_t i = 0; i < paths.size(); ++i) {
        SafeTensorsFile f;
        f.open(paths[i]);
        for (const auto& kv : f.all()) tensor_to_file_[kv.first] = i;
        files_.push_back(std::move(f));
    }
}

bool CheckpointReader::has(const std::string& name) const {
    return tensor_to_file_.count(name) > 0;
}

const SafeTensorInfo& CheckpointReader::info(const std::string& name) const {
    auto it = tensor_to_file_.find(name);
    if (it == tensor_to_file_.end()) throw std::runtime_error("Tensor not found: " + name);
    return files_[it->second].info(name);
}

void CheckpointReader::pread_tensor(const std::string& name, void* dst, size_t offset_in_tensor, size_t len) const {
    auto it = tensor_to_file_.find(name);
    if (it == tensor_to_file_.end()) throw std::runtime_error("Tensor not found: " + name);
    files_[it->second].pread_tensor(name, dst, offset_in_tensor, len);
}

void CheckpointReader::drop_all_page_caches() const {
    for (const auto& f : files_) f.drop_page_cache();
}

void CheckpointReader::load_to_gpu(const std::string& name, DeviceBuffer& dst, cudaStream_t stream) const {
    const auto& inf = info(name);
    const size_t n = inf.nbytes();
    dst.alloc(n);
    const size_t chunk = std::min<size_t>(n, 64 * 1024 * 1024);
    ensure_staging(chunk);
    last_stream_ = stream;
    size_t off = 0;
    while (off < n) {
        size_t len = std::min(chunk, n - off);
        size_t aligned_len = (len + 255) & ~size_t(255);
        if (stage_off_ + aligned_len > pinned_cap_) {
            SPARK_CUDA_CHECK(cudaStreamSynchronize(stream));
            stage_off_ = 0;
        }
        uint8_t* stage_ptr = static_cast<uint8_t*>(pinned_stage_) + stage_off_;
        pread_tensor(name, stage_ptr, off, len);
        SPARK_CUDA_CHECK(cudaMemcpyAsync(dst.as<uint8_t>() + off, stage_ptr, len,
                                         cudaMemcpyHostToDevice, stream));
        stage_off_ += aligned_len;
        off += len;
    }
}

void CheckpointReader::load_rows_to_gpu(const std::string& name, int64_t row_start, int64_t row_count,
                                        DeviceBuffer& dst, cudaStream_t stream) const {
    const auto& inf = info(name);
    int64_t cols = inf.shape[1];
    size_t row_bytes = static_cast<size_t>(cols) * dtype_size(inf.dtype);
    size_t copy_bytes = static_cast<size_t>(row_count) * row_bytes;
    size_t base_off = static_cast<size_t>(row_start) * row_bytes;
    dst.alloc(copy_bytes);

    const size_t chunk = std::min<size_t>(copy_bytes, 64 * 1024 * 1024);
    ensure_staging(chunk);
    last_stream_ = stream;
    size_t off = 0;
    while (off < copy_bytes) {
        size_t len = std::min(chunk, copy_bytes - off);
        size_t aligned_len = (len + 255) & ~size_t(255);
        if (stage_off_ + aligned_len > pinned_cap_) {
            SPARK_CUDA_CHECK(cudaStreamSynchronize(stream));
            stage_off_ = 0;
        }
        uint8_t* stage_ptr = static_cast<uint8_t*>(pinned_stage_) + stage_off_;
        pread_tensor(name, stage_ptr, base_off + off, len);
        SPARK_CUDA_CHECK(cudaMemcpyAsync(dst.as<uint8_t>() + off, stage_ptr, len,
                                         cudaMemcpyHostToDevice, stream));
        stage_off_ += aligned_len;
        off += len;
    }
}

void CheckpointReader::load_cols_to_gpu(const std::string& name, int64_t col_start, int64_t col_count,
                                        DeviceBuffer& dst, cudaStream_t stream) const {
    const auto& inf = info(name);
    int64_t rows = inf.shape[0];
    int64_t cols = inf.shape[1];
    size_t es = dtype_size(inf.dtype);
    size_t src_pitch = static_cast<size_t>(cols) * es;
    size_t dst_pitch = static_cast<size_t>(col_count) * es;
    size_t total_src = static_cast<size_t>(rows) * src_pitch;
    dst.alloc(static_cast<size_t>(rows) * dst_pitch);

    // Read full 2D matrix into staging (chunked by rows if > 64 MiB) and 2D-slice onto GPU
    int64_t rows_per_chunk = std::max<int64_t>(1, (64 * 1024 * 1024) / src_pitch);
    ensure_staging(static_cast<size_t>(std::min(rows, rows_per_chunk)) * src_pitch);
    if (stage_off_ > 0) {
        SPARK_CUDA_CHECK(cudaStreamSynchronize(stream));
        stage_off_ = 0;
    }
    last_stream_ = stream;
    int64_t r = 0;
    while (r < rows) {
        int64_t rc = std::min(rows_per_chunk, rows - r);
        pread_tensor(name, pinned_stage_, static_cast<size_t>(r) * src_pitch, static_cast<size_t>(rc) * src_pitch);
        SPARK_CUDA_CHECK(cudaMemcpy2DAsync(
            dst.as<uint8_t>() + static_cast<size_t>(r) * dst_pitch, dst_pitch,
            static_cast<const uint8_t*>(pinned_stage_) + static_cast<size_t>(col_start) * es, src_pitch,
            dst_pitch, static_cast<size_t>(rc), cudaMemcpyHostToDevice, stream));
        SPARK_CUDA_CHECK(cudaStreamSynchronize(stream));
        r += rc;
    }
    (void)total_src;
}

}  // namespace spark
