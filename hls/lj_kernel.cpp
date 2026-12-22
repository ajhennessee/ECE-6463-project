// lj_kernel.cpp -- Lennard-Jones force accelerator (Vitis HLS dataflow kernel).
// Interface: docs/interface.md. Architecture: docs/design.md.
//
//   posq, cell_start --m_axi--> load --> px/py/pz banks, cc, cs (on-chip buffers)
//   cell_fetch -> cand_gen -> filter_bank -> merge -> force_calc -> accumulate -> store
//   store --m_axi--> force
//
// Each atom's tokens finish with an `end` marker; the final atom's marker also has
// `last` set, which stops the stage. Only load, cell_fetch and store need n.
#include "lj_kernel.h"

#ifndef __SYNTHESIS__
#include <cassert>
#endif

// -----------------------------------------------------------------------------
// 1. load: copy the DDR inputs into on-chip buffers.
// Rate: 1 atom (one 128-bit beat) per cycle, then 4 cell_start entries per 4 cycles.
// Separate loops, one pointer each, so HLS infers a burst for each.
// -----------------------------------------------------------------------------
static void load(const axi_word_t* posq, const axi_word_t* cell_start, int n, int nc,
                 uint32_t px[MAX_N], uint32_t py[MAX_N], uint32_t pz[MAX_N],
                 uint32_t cc[MAX_N], uint16_t cs[MAX_CELLS + 4])
{
load_pos:
    for (int s = 0; s < n; s++) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=27 max=4096 avg=500
        const axi_word_t w = posq[s];   // one 128-bit beat = one pos_t
        px[s] = w.range(31, 0);         // bank s % NF
        py[s] = w.range(63, 32);
        pz[s] = w.range(95, 64);
        cc[s] = w.range(127, 96);
    }

    // nc^3 + 1 int32 entries, 4 per beat; the last beat is padded. II=4: one cs write port.
    const int nwords = (nc * nc * nc + 1 + 3) / 4;
load_cs:
    for (int w = 0; w < nwords; w++) {
#pragma HLS PIPELINE II=4
#pragma HLS LOOP_TRIPCOUNT min=7 max=129 avg=32
        const axi_word_t v = cell_start[w];
        for (int k = 0; k < 4; k++) {
#pragma HLS UNROLL
            const uint32_t e = v.range(32 * k + 31, 32 * k);
            cs[4 * w + k] = (uint16_t)e;   // slot numbers 0..MAX_N
        }
    }
}

// -----------------------------------------------------------------------------
// 2. cell_fetch: for each home atom, one job per neighbor cell (27), then an end job.
// Rate: 1 job per cycle, 28 cycles per atom.
// (kx, ky, kz) counts through the 27 offsets, x fastest. Two cs reads per cycle.
// -----------------------------------------------------------------------------
static void cell_fetch(const uint32_t cc[MAX_N], const uint16_t cs[MAX_CELLS + 4],
                       int n, int nc, hls::stream<job_t>& jobs)
{
    int i  = 0;        // home atom
    int kx = 0, ky = 0, kz = 0;   // neighbor offset + 1, each 0..2
    bool end_phase = false;       // 28th job of the atom

    const int total = n * 28;
cell_loop:
    for (int t = 0; t < total; t++) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=756 max=114688 avg=14000
        const uint32_t code = cc[i];
        const int cx = code & 0xFF;
        const int cy = (code >> 8) & 0xFF;
        const int cz = (code >> 16) & 0xFF;

        // Periodic wrap: offsets are -1/0/+1, so compare and select is enough.
        int nx = cx + kx - 1;  nx = (nx < 0) ? nc - 1 : (nx >= nc ? 0 : nx);
        int ny = cy + ky - 1;  ny = (ny < 0) ? nc - 1 : (ny >= nc ? 0 : ny);
        int nz = cz + kz - 1;  nz = (nz < 0) ? nc - 1 : (nz >= nc ? 0 : nz);
        const int c = nx + nc * (ny + nc * nz);

        const uint16_t jb  = cs[c];
        const uint16_t je  = cs[c + 1];
        const uint16_t len = je - jb;
        // Bundles after the first: ceil(len/NF) - 1.
        const uint16_t extra = (len == 0) ? 0 : (uint16_t)((len - 1) / NF);

        job_t job;
        job.i     = (uint16_t)i;
        job.jb    = end_phase ? (uint16_t)(i + 1) : jb;   // end job: next home atom
        job.je    = je;
        job.extra = end_phase ? (uint16_t)0 : extra;
        job.more  = !end_phase && extra != 0;
        job.empty = !end_phase && len == 0;
        job.end   = end_phase;
        job.last  = (t == total - 1);
        jobs.write(job);

        // Next neighbor cell, then the end job, then the next atom.
        if (end_phase) {
            end_phase = false;
            i++;
        } else if (kx < 2) {
            kx++;
        } else {
            kx = 0;
            if (ky < 2) {
                ky++;
            } else {
                ky = 0;
                if (kz < 2) kz++;
                else { kz = 0; end_phase = true; }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 3. cand_gen: expand each job [jb, je) into bundles of NF candidate positions.
// Rate: 1 bundle per cycle. Cycles per atom: sum over cells of max(1, ceil(n/NF)), + 1.
// NF consecutive slots hit each of the NF banks once, so lane b always reads bank b.
// The end-job cycle, when the banks are otherwise idle, prefetches home atom i+1.
// The bundle count comes from cell_fetch, so the loop-carried state is only flags and
// small counters; address and valid logic is feed-forward and can be pipelined.
// -----------------------------------------------------------------------------
static void cand_gen(const uint32_t px[MAX_N], const uint32_t py[MAX_N],
                     const uint32_t pz[MAX_N],
                     hls::stream<job_t>& jobs, hls::stream<bundle_t>& bundles)
{
    // Home atom 0; later ones are prefetched.
    uint32_t xi = px[0], yi = py[0], zi = pz[0];
    job_t    cur  = job_t();   // current job
    bool     busy = false;     // more windows of `cur` to emit
    uint16_t left = 0;         // how many more
    uint16_t win  = 0;         // index of the next window
    bool     last = false;

cand_loop:
    do {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=28 max=245760 avg=27500
        uint16_t w = 0;             // window index for this cycle
        if (busy) {
            w    = win;
            busy = (left != 1);
            left = left - 1;
        } else {
            cur  = jobs.read();
            busy = cur.more;
            left = cur.extra;
        }
        win  = w + 1;
        last = cur.last;            // end jobs take one cycle

        const job_t    job    = cur;
        const unsigned wstart = (unsigned)job.jb + (unsigned)w * NF;

        // One read per bank.
        uint32_t bx[NF], by[NF], bz[NF];
#pragma HLS ARRAY_PARTITION variable=bx type=complete
#pragma HLS ARRAY_PARTITION variable=by type=complete
#pragma HLS ARRAY_PARTITION variable=bz type=complete
        uint32_t valid = 0;
        for (int b = 0; b < NF; b++) {
#pragma HLS UNROLL
            // The slot in [wstart, wstart+NF) that lives in bank b.
            const unsigned off  = ((unsigned)b - wstart) & (NF - 1);
            const unsigned slot = wstart + off;
            // The mask keeps windows past MAX_N in bounds; those lanes are invalid.
            const unsigned addr = (slot / NF) & (BANK_DEPTH - 1);
            const unsigned idx  = addr * NF + (unsigned)b;   // idx % NF == b
            bx[b] = px[idx];
            by[b] = py[idx];
            bz[b] = pz[idx];
            const bool v = !job.end && (slot < job.je) && (slot != job.i);
            valid |= (uint32_t)v << b;
        }

        if (!job.empty) {
            bundle_t bd;
            bd.xi = xi; bd.yi = yi; bd.zi = zi;
            for (int b = 0; b < NF; b++) {
#pragma HLS UNROLL
                bd.xj[b] = bx[b]; bd.yj[b] = by[b]; bd.zj[b] = bz[b];
            }
            bd.valid = valid;
            bd.end   = job.end;
            bd.last  = job.last;
            bundles.write(bd);
        }

        if (job.end) {
            // Latch the prefetched home atom.
            const unsigned nb = job.jb & (NF - 1);
            xi = bx[nb]; yi = by[nb]; zi = bz[nb];
        }
    } while (!last);
}

// -----------------------------------------------------------------------------
// 4. filter_bank: NF integer lanes test r^2 <= rc^2 at reduced precision.
// Rate: 1 bundle (NF candidates) per cycle. 3 DSP per lane.
// Conservative: never drops a true neighbor; force_calc zeroes the few extras.
// An end bundle writes an end token to every lane.
// -----------------------------------------------------------------------------
static void filter_bank(unsigned thr, hls::stream<bundle_t>& bundles,
                        hls::stream<pair_t> lanes[NF])
{
    bool last = false;
filter_loop:
    do {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=28 max=245760 avg=27500
        const bundle_t bd = bundles.read();
        for (int b = 0; b < NF; b++) {
#pragma HLS UNROLL
            // Wrapping subtraction gives the minimum image.
            const int32_t dqx = (int32_t)(bd.xi - bd.xj[b]);
            const int32_t dqy = (int32_t)(bd.yi - bd.yj[b]);
            const int32_t dqz = (int32_t)(bd.zi - bd.zj[b]);
            // Units of L/2^17, 17-bit signed.
            const int32_t sx = dqx >> FILTER_SHIFT;
            const int32_t sy = dqy >> FILTER_SHIFT;
            const int32_t sz = dqz >> FILTER_SHIFT;
            const int64_t r2s = (int64_t)sx * sx + (int64_t)sy * sy + (int64_t)sz * sz;
            const bool pass = ((bd.valid >> b) & 1u) && (r2s <= (int64_t)thr);

            pair_t tok;
            tok.dx = dqx; tok.dy = dqy; tok.dz = dqz;
            tok.end = bd.end; tok.last = bd.last;
            if (bd.end || pass)
                lanes[b].write(tok);
        }
        last = bd.last;
    } while (!last);
}

// -----------------------------------------------------------------------------
// 5. merge: NF lane FIFOs into one stream, round-robin.
// Rate: 1 token per cycle while two or more lanes have data. A consumed head register
// is refilled one cycle later, so a lone lane delivers every other cycle.
// Per cycle: if all heads are end tokens, forward one and clear them all; otherwise
// forward one data head. A waiting end token blocks its lane, so atoms never mix.
// x & ~(x - 1) isolates the lowest set bit, which selects a lane in one short path.
// No deadlock at any FIFO depth: every lane gets its end token before atom i+1.
// -----------------------------------------------------------------------------
#if NF <= 16
typedef uint16_t mask_t;   // one bit per lane
#else
typedef uint32_t mask_t;
#endif

static void merge(hls::stream<pair_t> lanes[NF], hls::stream<pair_t>& out)
{
    const mask_t ALL = (mask_t)(0xFFFFFFFFu >> (32 - NF));
    pair_t head[NF];     // next token of each lane
#pragma HLS ARRAY_PARTITION variable=head type=complete
    // hv: head holds a token. hdata: it is a data token. Static, so they are reset
    // registers with no init mux in the critical path; all false again after `last`.
    static bool hv[NF], hdata[NF];
#pragma HLS ARRAY_PARTITION variable=hv    type=complete
#pragma HLS ARRAY_PARTITION variable=hdata type=complete
#pragma HLS RESET variable=hv
#pragma HLS RESET variable=hdata
    // Lanes after the previous winner. Affects fairness only.
    static mask_t above = 0;
#pragma HLS RESET variable=above
    bool   last  = false;

merge_loop:
    do {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=28 max=1000000 avg=30000
        // Lane masks: data token, end token, data token after the previous winner.
        mask_t hd = 0, he = 0, hi = 0;
        for (int b = 0; b < NF; b++) {
#pragma HLS UNROLL
            hd |= (mask_t)((mask_t)hdata[b] << b);
            he |= (mask_t)((mask_t)(hv[b] && !hdata[b]) << b);
            hi |= (mask_t)((mask_t)(hdata[b] && ((above >> b) & 1)) << b);
        }
        const bool all_end = (he == ALL);

        // One-hot grant: lowest lane after the previous winner, else lowest lane.
        const mask_t hi_m1  = hi - 1;
        const mask_t hd_m1  = hd - 1;
        const bool   use_hi = (hi != 0);
        const mask_t grant  = use_hi ? (mask_t)(hi & ~hi_m1) : (mask_t)(hd & ~hd_m1);
        const bool   any    = (hd != 0);
        above = use_hi ? (mask_t)(ALL & ~(hi ^ hi_m1)) : (mask_t)(ALL & ~(hd ^ hd_m1));

        // AND-OR mux of the head registers.
        uint32_t dx = 0, dy = 0, dz = 0;
        for (int b = 0; b < NF; b++) {
#pragma HLS UNROLL
            const uint32_t m = ((grant >> b) & 1) ? 0xFFFFFFFFu : 0u;
            dx |= (uint32_t)head[b].dx & m;
            dy |= (uint32_t)head[b].dy & m;
            dz |= (uint32_t)head[b].dz & m;
        }
        pair_t t;
        t.dx = (int32_t)dx; t.dy = (int32_t)dy; t.dz = (int32_t)dz;
        t.end  = all_end;
        t.last = all_end && head[0].last;
        last   = t.last;
        if (all_end || any)
            out.write(t);

        // Refill empty heads; clear consumed ones.
        for (int b = 0; b < NF; b++) {
#pragma HLS UNROLL
            if (!hv[b]) {
                pair_t r;
                const bool got = lanes[b].read_nb(r);
                if (got) head[b] = r;
                hv[b]    = got;
                hdata[b] = got && !r.end;
            } else if (all_end || ((grant >> b) & 1)) {
                hv[b]    = false;
                hdata[b] = false;
            }
        }
    } while (!last);
}

// -----------------------------------------------------------------------------
// 6. force_calc: float32 LJ force and energy of one pair.
// Rate: 1 pair per cycle. No feedback, so latency does not limit throughput.
// Operation order matches golden/kernel_model.py bit for bit. r2 >= rc2 gives 0.
// -----------------------------------------------------------------------------
static void force_calc(float scale, float rc2, float sigma2, float eps, float ecut,
                       hls::stream<pair_t>& in, hls::stream<contrib_t>& out)
{
    const float c24 = 24.0f * eps;
    const float c4  = 4.0f * eps;
    bool last = false;

force_loop:
    do {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=28 max=500000 avg=30000
        const pair_t p = in.read();

        const float dx = (float)p.dx * scale;
        const float dy = (float)p.dy * scale;
        const float dz = (float)p.dz * scale;
        const float r2 = (dx * dx + dy * dy) + dz * dz;
        const bool  valid = r2 < rc2;
        const float inv_r2 = 1.0f / r2;
        const float s    = sigma2 * inv_r2;
        const float sr6  = (s * s) * s;
        const float sr12 = sr6 * sr6;
        const float coef = (c24 * ((2.0f * sr12) - sr6)) * inv_r2;
        const float pe   = (c4 * (sr12 - sr6)) - ecut;

        contrib_t c;
        const bool use = valid && !p.end;
        c.fx  = use ? coef * dx : 0.0f;
        c.fy  = use ? coef * dy : 0.0f;
        c.fz  = use ? coef * dz : 0.0f;
        c.pe  = use ? pe        : 0.0f;
        c.end  = p.end;
        c.last = p.last;
        out.write(c);

        last = p.last;
    } while (!last);
}

// v * 2^k by adding k to the exponent field: exact, no DSP. Zero passes through.
static inline float scale_pow2(float v, int k)
{
#pragma HLS INLINE
    union { float f; uint32_t u; } x;
    x.f = v;
    const uint32_t e = (x.u >> 23) & 0xFF;
    if (e != 0)
        x.u = (x.u & 0x807FFFFFu) | (((e + (uint32_t)k) & 0xFF) << 23);
    return x.f;
}

// float32 -> int64 with 24 fraction bits, truncated toward zero.
static inline int64_t to_fixed(float v)
{
#pragma HLS INLINE
    return (int64_t)scale_pow2(v, ACC_FRAC_BITS);
}

// -----------------------------------------------------------------------------
// 7. accumulate: sum each atom's contributions; emit and clear on the end token.
// Rate: 1 contribution per cycle. The loop-carried int64 add takes one cycle; a float
// add would not. Integer sums are also independent of the order merge delivers pairs.
// -----------------------------------------------------------------------------
static void accumulate(hls::stream<contrib_t>& in, hls::stream<force_t>& out)
{
    int64_t ax = 0, ay = 0, az = 0, ae = 0;
    bool last = false;

acc_loop:
    do {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=28 max=500000 avg=30000
        const contrib_t c = in.read();
        if (c.end) {
            force_t f;
            f.fx = scale_pow2((float)ax, -ACC_FRAC_BITS);
            f.fy = scale_pow2((float)ay, -ACC_FRAC_BITS);
            f.fz = scale_pow2((float)az, -ACC_FRAC_BITS);
            f.pe = scale_pow2((float)ae, -(ACC_FRAC_BITS + 1));   // pair energy is shared: 1/2
            out.write(f);
            ax = 0; ay = 0; az = 0; ae = 0;
        } else {
            ax += to_fixed(c.fx);
            ay += to_fixed(c.fy);
            az += to_fixed(c.fz);
            ae += to_fixed(c.pe);
        }
        last = c.last;
    } while (!last);
}

// -----------------------------------------------------------------------------
// 8. store: write each result to DDR, one 128-bit beat per atom, in bursts.
// Starts when atom 0 is done, while later atoms are still being computed.
// -----------------------------------------------------------------------------
static inline uint32_t float_bits(float v)
{
#pragma HLS INLINE
    union { float f; uint32_t u; } x;
    x.f = v;
    return x.u;
}

static void store(int n, hls::stream<force_t>& in, axi_word_t* force)
{
store_loop:
    for (int i = 0; i < n; i++) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=27 max=4096 avg=500
        const force_t f = in.read();
        axi_word_t w;   // layout of force_t
        w.range(31, 0)   = float_bits(f.fx);
        w.range(63, 32)  = float_bits(f.fy);
        w.range(95, 64)  = float_bits(f.fz);
        w.range(127, 96) = float_bits(f.pe);
        force[i] = w;
    }
}

// -----------------------------------------------------------------------------
// Top: channels and process calls only. Each channel has one producer and one consumer.
// -----------------------------------------------------------------------------
void lj_forces(const axi_word_t* posq, const axi_word_t* cell_start, axi_word_t* force,
               int n, int nc, float scale, float rc2, unsigned thr,
               float sigma2, float eps, float ecut)
{
    // DDR ports. depth= only sizes the co-simulation memory.
#pragma HLS INTERFACE m_axi port=posq       offset=slave bundle=gmem0 depth=4096 max_read_burst_length=64  num_read_outstanding=4
#pragma HLS INTERFACE m_axi port=cell_start offset=slave bundle=gmem0 depth=129  max_read_burst_length=64  num_read_outstanding=4
#pragma HLS INTERFACE m_axi port=force      offset=slave bundle=gmem1 depth=4096 max_write_burst_length=64 num_write_outstanding=4
    // Control registers.
#pragma HLS INTERFACE s_axilite port=n
#pragma HLS INTERFACE s_axilite port=nc
#pragma HLS INTERFACE s_axilite port=scale
#pragma HLS INTERFACE s_axilite port=rc2
#pragma HLS INTERFACE s_axilite port=thr
#pragma HLS INTERFACE s_axilite port=sigma2
#pragma HLS INTERFACE s_axilite port=eps
#pragma HLS INTERFACE s_axilite port=ecut
#pragma HLS INTERFACE s_axilite port=return

#pragma HLS DATAFLOW

    // On-chip buffers. NF cyclic banks: NF consecutive slots readable per cycle.
    uint32_t px[MAX_N];
    uint32_t py[MAX_N];
    uint32_t pz[MAX_N];
    uint32_t cc[MAX_N];
    uint16_t cs[MAX_CELLS + 4];   // whole beats
#pragma HLS ARRAY_PARTITION variable=px type=cyclic factor=NF dim=1
#pragma HLS ARRAY_PARTITION variable=py type=cyclic factor=NF dim=1
#pragma HLS ARRAY_PARTITION variable=pz type=cyclic factor=NF dim=1

    // FIFOs. `lanes` absorbs bursts of up to NF pairs per cycle; `jobs` holds about one
    // atom. All are shallow and wide, so LUT shift registers (srl) replace block RAM.
    hls::stream<job_t>     jobs("jobs");
    hls::stream<bundle_t>  bundles("bundles");
    hls::stream<pair_t>    lanes[NF];
    hls::stream<pair_t>    merged("merged");
    hls::stream<contrib_t> contribs("contribs");
    hls::stream<force_t>   results("results");
#pragma HLS STREAM variable=jobs     depth=32
#pragma HLS STREAM variable=bundles  depth=4
#pragma HLS STREAM variable=lanes    depth=32
#pragma HLS STREAM variable=merged   depth=16
#pragma HLS STREAM variable=contribs depth=16
#pragma HLS STREAM variable=results  depth=16
#pragma HLS BIND_STORAGE variable=jobs     type=fifo impl=srl
#pragma HLS BIND_STORAGE variable=bundles  type=fifo impl=srl
#pragma HLS BIND_STORAGE variable=lanes    type=fifo impl=srl
#pragma HLS BIND_STORAGE variable=merged   type=fifo impl=srl
#pragma HLS BIND_STORAGE variable=contribs type=fifo impl=srl
#pragma HLS BIND_STORAGE variable=results  type=fifo impl=srl

    load(posq, cell_start, n, nc, px, py, pz, cc, cs);
    cell_fetch(cc, cs, n, nc, jobs);
    cand_gen(px, py, pz, jobs, bundles);
    filter_bank(thr, bundles, lanes);
    merge(lanes, merged);
    force_calc(scale, rc2, sigma2, eps, ecut, merged, contribs);
    accumulate(contribs, results);
    store(n, results, force);
}
