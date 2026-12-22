// Minimal stand-in for Vitis <ap_int.h>, for local C simulation only:
// ap_uint<W> with range() on whole 32-bit words.
#ifndef AP_INT_SHIM_H
#define AP_INT_SHIM_H

#include <cassert>
#include <cstdint>

template <int W>
class ap_uint {
    static_assert(W % 32 == 0, "shim supports whole 32-bit words only");
    uint32_t w_[W / 32];

public:
    struct ref {
        uint32_t& r;
        operator uint32_t() const { return r; }
        ref& operator=(uint32_t v) { r = v; return *this; }
    };
    ref range(int hi, int lo) {
        assert(hi - lo == 31 && lo % 32 == 0);
        return ref{w_[lo / 32]};
    }
    uint32_t range(int hi, int lo) const {
        assert(hi - lo == 31 && lo % 32 == 0);
        return w_[lo / 32];
    }
};

#endif // AP_INT_SHIM_H
