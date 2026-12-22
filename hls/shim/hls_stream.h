// Minimal stand-in for Vitis <hls_stream.h>, for local C simulation only.
// An unbounded queue: C simulation runs the stages one after another, so a stream
// must hold everything its producer writes. FIFO depth is only checked by co-simulation.
#ifndef HLS_STREAM_SHIM_H
#define HLS_STREAM_SHIM_H

#include <cstdio>
#include <cstdlib>
#include <deque>
#include <string>

namespace hls {

template <typename T>
class stream {
public:
    stream() : name_("unnamed") {}
    explicit stream(const char* name) : name_(name) {}

    stream(const stream&) = delete;
    stream& operator=(const stream&) = delete;

    ~stream() {
        if (!q_.empty())
            std::fprintf(stderr, "WARNING: hls::stream '%s' destroyed with %zu leftover token(s)\n",
                         name_.c_str(), q_.size());
    }

    // Reading an empty stream would block forever in hardware.
    T read() {
        if (q_.empty()) {
            std::fprintf(stderr, "ERROR: hls::stream '%s' read while empty (would block forever)\n",
                         name_.c_str());
            std::abort();
        }
        T v = q_.front();
        q_.pop_front();
        return v;
    }

    bool read_nb(T& v) {
        if (q_.empty()) return false;
        v = q_.front();
        q_.pop_front();
        return true;
    }

    void write(const T& v) { q_.push_back(v); }

private:
    std::string   name_;
    std::deque<T> q_;
};

} // namespace hls

#endif // HLS_STREAM_SHIM_H
