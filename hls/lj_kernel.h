// lj_kernel.h -- constants, DDR layouts, stream tokens and top function of lj_forces.
// Field-by-field description: docs/interface.md.
#ifndef LJ_KERNEL_H
#define LJ_KERNEL_H

#include <stdint.h>
#include <ap_int.h>
#include <hls_stream.h>

#define MAX_N      4096                         // max atoms
#define MAX_NC     8                            // max cells per box side
#define MAX_CELLS  (MAX_NC * MAX_NC * MAX_NC)

// Filter lanes = candidates tested per cycle. Power of two; override with -DNF=8.
#ifndef NF
#define NF 16
#endif

#if (NF < 1) || (NF > 32) || ((NF & (NF - 1)) != 0)
#error "NF must be a power of two in [1, 32]"
#endif

#define BANK_DEPTH (MAX_N / NF)   // words per position bank

#define FILTER_SHIFT  15   // coarse filter works in units of L/2^17
#define ACC_FRAC_BITS 24   // accumulator fraction bits

// ---- DDR layouts: one 128-bit AXI beat each ----

typedef ap_uint<128> axi_word_t;
#define CS_WORDS ((MAX_CELLS + 1 + 3) / 4)   // cell_start buffer, in beats

// posq element. x, y, z = floor(frac(coordinate / L) * 2^32); cell = cx | cy<<8 | cz<<16.
struct pos_t {
    uint32_t x;
    uint32_t y;
    uint32_t z;
    uint32_t cell;
};

// force element: force on the atom and its potential energy.
struct force_t {
    float fx;
    float fy;
    float fz;
    float pe;
};

// ---- Stream tokens. `end` closes an atom; `last` marks the final atom's end token. ----

// cell_fetch -> cand_gen: scan sorted slots [jb, je) of one neighbor cell.
struct job_t {
    uint16_t i;      // home atom (sorted slot)
    uint16_t jb;     // first candidate slot; end job: next home atom, i + 1
    uint16_t je;     // one past the last slot
    uint16_t extra;  // bundles after the first = ceil((je-jb)/NF) - 1
    bool     more;   // extra != 0
    bool     empty;  // jb == je
    bool     end;    // end of atom
    bool     last;   // end of the final atom
};

// cand_gen -> filter_bank: NF candidates. Lane b holds the one stored in bank b.
struct bundle_t {
    uint32_t xi, yi, zi;       // home atom
    uint32_t xj[NF];           // candidates, one per lane
    uint32_t yj[NF];
    uint32_t zj[NF];
    uint32_t valid;            // bit b: lane b is a real candidate (j < je, j != i)
    bool     end;              // end of atom
    bool     last;
};

// filter_bank -> merge -> force_calc: minimum-image separation, units of L/2^32.
struct pair_t {
    int32_t dx, dy, dz;
    bool    end;
    bool    last;
};

// force_calc -> accumulate: contribution of one pair.
struct contrib_t {
    float fx, fy, fz, pe;
    bool  end;
    bool  last;
};

// Top function. The DDR ports are raw 128-bit words because HLS does not infer
// bursts for structs.
void lj_forces(const axi_word_t* posq,       // [n] pos_t, sorted by cell
               const axi_word_t* cell_start, // [ceil((nc^3+1)/4)] int32 x4
               axi_word_t*       force,      // [n] force_t, same order as posq
               int          n,           // number of atoms, 1..MAX_N
               int          nc,          // cells per side, 3..MAX_NC
               float        scale,       // float32(L / 2^32)
               float        rc2,         // float32(rc^2)
               unsigned     thr,         // coarse-filter threshold
               float        sigma2,      // float32(sigma^2)
               float        eps,         // float32(epsilon)
               float        ecut);       // float32(V(rc))

#endif // LJ_KERNEL_H
