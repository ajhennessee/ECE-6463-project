// tb_lj_kernel.cpp -- self-checking testbench for lj_forces (C-sim and co-simulation).
//
// Usage: tb_lj_kernel <vectors/case_dir>     (file format: docs/verification.md)
//
// Runs the kernel twice and returns 0 only if, for the case:
//   - both calls write exactly n records, and nothing after them
//   - both calls give identical results
//   - max|dF| / rms|F_ref| < 1e-4 and |dPE| / |PE_ref| < 1e-5 against float64
// Bit-exactness against the Python model is printed; `make` and pytest require it.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "lj_kernel.h"

static bool read_file(const std::string& path, std::vector<unsigned char>& buf)
{
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    std::fseek(f, 0, SEEK_END);
    long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    buf.resize((size_t)sz);
    size_t got = sz > 0 ? std::fread(buf.data(), 1, (size_t)sz, f) : 0;
    std::fclose(f);
    return got == (size_t)sz;
}

template <typename T>
static bool read_array(const std::string& path, std::vector<T>& out, size_t count)
{
    std::vector<unsigned char> buf;
    if (!read_file(path, buf)) return false;
    if (buf.size() != count * sizeof(T)) {
        std::fprintf(stderr, "ERROR: %s has %zu bytes, expected %zu\n", path.c_str(), buf.size(),
                     count * sizeof(T));
        std::exit(2);
    }
    out.resize(count);
    std::memcpy(out.data(), buf.data(), buf.size());   // little-endian host
    return true;
}

// Order-preserving map from float bits to integers; differences are in ULPs.
static int64_t ordered(float f)
{
    int32_t i;
    std::memcpy(&i, &f, 4);
    return i < 0 ? (int64_t)INT32_MIN - (int64_t)i : (int64_t)i;
}

int main(int argc, char** argv)
{
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <vectors/case_dir>\n", argv[0]);
        return 2;
    }
    const std::string dir = argv[1];

    // ---- params.txt ----
    std::map<std::string, std::string> P;
    {
        FILE* f = std::fopen((dir + "/params.txt").c_str(), "r");
        if (!f) { std::fprintf(stderr, "ERROR: cannot open %s/params.txt\n", dir.c_str()); return 2; }
        char k[128], v[128];
        while (std::fscanf(f, "%127s %127s", k, v) == 2) P[k] = v;
        std::fclose(f);
    }
    const char* need[] = {"n", "nc", "scale", "rc2", "thr", "sigma2", "eps", "ecut"};
    for (const char* key : need)
        if (!P.count(key)) { std::fprintf(stderr, "ERROR: params.txt missing '%s'\n", key); return 2; }

    // strtof recovers the exact float32 written by the generator.
    const int      n      = std::atoi(P["n"].c_str());
    const int      nc     = std::atoi(P["nc"].c_str());
    const float    scale  = std::strtof(P["scale"].c_str(), nullptr);
    const float    rc2    = std::strtof(P["rc2"].c_str(), nullptr);
    const unsigned thr    = (unsigned)std::strtoul(P["thr"].c_str(), nullptr, 10);
    const float    sigma2 = std::strtof(P["sigma2"].c_str(), nullptr);
    const float    eps    = std::strtof(P["eps"].c_str(), nullptr);
    const float    ecut   = std::strtof(P["ecut"].c_str(), nullptr);

    if (n < 1 || n > MAX_N || nc < 3 || nc > MAX_NC) {
        std::fprintf(stderr, "ERROR: n=%d / nc=%d outside kernel limits (MAX_N=%d, MAX_NC=%d)\n",
                     n, nc, MAX_N, MAX_NC);
        return 2;
    }
    const int ncells = nc * nc * nc;

    std::printf("== case %s ==\n", dir.c_str());
    std::printf("INFO: n=%d nc=%d NF=%d thr=%u scale=%.9g rc2=%.9g sigma2=%.9g eps=%.9g ecut=%.9g\n",
                n, nc, NF, thr, scale, rc2, sigma2, eps, ecut);

    // ---- input buffers ----
    std::vector<uint32_t> posq_raw;
    std::vector<int32_t>  cs;
    if (!read_array(dir + "/posq.bin", posq_raw, (size_t)n * 4) ||
        !read_array(dir + "/cell_start.bin", cs, (size_t)ncells + 1)) {
        std::fprintf(stderr, "ERROR: cannot read posq.bin / cell_start.bin\n");
        return 2;
    }
    // Full-size buffers: co-simulation always copies depth= words (see the m_axi pragmas).
    std::vector<pos_t> posq(MAX_N);
    for (int s = 0; s < n; s++) {
        posq[s].x = posq_raw[4 * s + 0];
        posq[s].y = posq_raw[4 * s + 1];
        posq[s].z = posq_raw[4 * s + 2];
        posq[s].cell = posq_raw[4 * s + 3];
    }
    if (cs[ncells] != n) {
        std::fprintf(stderr, "ERROR: cell_start[nc^3]=%d != n\n", cs[ncells]);
        return 2;
    }

    cs.resize(CS_WORDS * 4, 0);

    // Candidate statistics.
    long long cand = 0;
    for (int s = 0; s < n; s++) {
        const int cx = posq[s].cell & 0xFF, cy = (posq[s].cell >> 8) & 0xFF, cz = (posq[s].cell >> 16) & 0xFF;
        for (int k = 0; k < 27; k++) {
            const int x = (cx + k % 3 - 1 + nc) % nc, y = (cy + (k / 3) % 3 - 1 + nc) % nc,
                      z = (cz + k / 9 - 1 + nc) % nc;
            const int c = x + nc * (y + nc * z);
            cand += cs[c + 1] - cs[c];
        }
    }
    std::printf("INFO: candidates/atom (incl. self) = %.1f\n", (double)cand / n);

    // ---- run the kernel twice (back-to-back calls also check its static state) ----
    const uint32_t UNWRITTEN = 0x7FC0DEADu;   // a NaN the kernel never produces
    std::vector<force_t> out(MAX_N), out2(MAX_N);
    std::vector<uint32_t> fill(4 * MAX_N, UNWRITTEN);
    std::memcpy(out.data(), fill.data(), sizeof(force_t) * MAX_N);
    std::memcpy(out2.data(), fill.data(), sizeof(force_t) * MAX_N);
    for (force_t* dst : {out.data(), out2.data()})
        lj_forces(reinterpret_cast<const axi_word_t*>(posq.data()),
                  reinterpret_cast<const axi_word_t*>(cs.data()),
                  reinterpret_cast<axi_word_t*>(dst), n, nc, scale, rc2, thr, sigma2, eps, ecut);

    // ---- output count and repeatability ----
    int  written = 0;
    bool in_order = true;   // records 0..n-1 written, the rest untouched
    for (int s = 0; s < MAX_N; s++) {
        const bool w = std::memcmp(&out[s], fill.data(), sizeof(force_t)) != 0;
        written += w;
        if (w != (s < n)) in_order = false;
    }
    const bool count_ok  = in_order && written == n;
    const bool repeat_ok = std::memcmp(out.data(), out2.data(), sizeof(force_t) * (size_t)n) == 0;
    std::printf("INFO: %d of %d records written, second call %s\n", written, n,
                repeat_ok ? "identical" : "DIFFERENT");

    {
        FILE* f = std::fopen((dir + "/hls_force.bin").c_str(), "wb");
        if (f) { std::fwrite(out.data(), sizeof(force_t), (size_t)n, f); std::fclose(f); }
        else std::fprintf(stderr, "WARN: could not write hls_force.bin\n");
    }
    const float* hf = reinterpret_cast<const float*>(out.data());

    // ---- bit-exactness against the Python kernel model ----
    std::vector<float> model;
    if (read_array(dir + "/model_force.bin", model, (size_t)n * 4)) {
        long diff = 0;
        int64_t max_ulp = 0;
        for (size_t w = 0; w < (size_t)n * 4; w++) {
            if (std::memcmp(&hf[w], &model[w], 4) != 0) {
                diff++;
                int64_t u = std::llabs(ordered(hf[w]) - ordered(model[w]));
                if (u > max_ulp) max_ulp = u;
            }
        }
        if (diff == 0)
            std::printf("INFO: bit-exact vs model_force.bin (%d words)\n", n * 4);
        else
            std::printf("WARN: %ld of %d words differ from model_force.bin, max %lld ULP\n",
                        diff, n * 4, (long long)max_ulp);
    } else {
        std::printf("WARN: model_force.bin not found, bit-exact check skipped\n");
    }

    // ---- accuracy against the float64 reference ----
    std::vector<double> ref;
    if (!read_array(dir + "/ref_force.bin", ref, (size_t)n * 4)) {
        std::fprintf(stderr, "ERROR: cannot read ref_force.bin\n");
        return 2;
    }
    double sum_f2 = 0, max_df = 0, pe_ref = 0, pe_hls = 0;
    bool finite = true;
    for (int s = 0; s < n; s++) {
        for (int a = 0; a < 3; a++) {
            const double r = ref[4 * s + a], h = hf[4 * s + a];
            if (!std::isfinite(h)) finite = false;
            sum_f2 += r * r;
            max_df = std::fmax(max_df, std::fabs(h - r));
        }
        if (!std::isfinite(hf[4 * s + 3])) finite = false;
        pe_ref += ref[4 * s + 3];
        pe_hls += hf[4 * s + 3];
    }
    const double rms   = std::sqrt(sum_f2 / (3.0 * n));
    const double f_err = rms > 0 ? max_df / rms : max_df;
    const double pe_err = pe_ref != 0 ? std::fabs(pe_hls - pe_ref) / std::fabs(pe_ref)
                                      : std::fabs(pe_hls - pe_ref);
    std::printf("INFO: rms|F_ref| = %.6e   max|dF| = %.3e   max|dF|/rms = %.3e  (limit 1e-4)\n",
                rms, max_df, f_err);
    std::printf("INFO: PE_ref = %.10e  PE_hls = %.10e  |dPE|/|PE| = %.3e  (limit 1e-5)\n",
                pe_ref, pe_hls, pe_err);

    const bool pass = count_ok && repeat_ok && finite && f_err < 1e-4 && pe_err < 1e-5;
    if (!count_ok) std::printf("FAIL: expected exactly %d output records\n", n);
    if (!finite) std::printf("FAIL: non-finite values in kernel output\n");
    std::printf("%s: %s\n", pass ? "PASS" : "FAIL", dir.c_str());
    return pass ? 0 : 1;
}
