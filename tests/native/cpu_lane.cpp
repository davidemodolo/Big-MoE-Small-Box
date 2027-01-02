// CPU-only check and benchmark of the CPU lane's trellis kernels (ft_n135.h) on random tiles; no checkpoint, torch or GPU.
//   cpu_lane check                      every decoder this CPU has against a scalar reference, bit for bit
//   cpu_lane bench CPUS [SECONDS]       ms per expert at DeepSeek-V4.1-Flash's shapes (CPUS: comma-separated, first = caller)
#include "ft_n135.h"
using namespace n135;

// the format's definition: weight i's 16-bit state is ring bits [S(i) - 16, S(i)), stored MSB-first in 32-bit words
static int ref_state(const uint8_t* tile, int f, int i)
{
    const int bits = TF_TB[f] * 8; int v = 0;
    for (int b = 0; b < 16; ++b)
    {
        const int q = (tf_s(f, i) - 16 + b + bits) % bits;
        uint32_t w; std::memcpy(&w, tile + q / 32 * 4, 4);
        v = v << 1 | (w >> (31 - q % 32) & 1);
    }
    return v;
}

static int check()
{
    std::mt19937_64 rng(7);
    const int k = 256, n = 160, kt = k / 16, nt = n / 16;
    int bad = 0;
    for (int f = 0; f < TF_N; ++f)
    {
        const size_t bytes = size_t(kt) * nt * TF_TB[f];
        // the tiles end at an unreadable page: a load past the last tile faults
        const size_t map = (bytes + 4095) / 4096 * 4096;
        uint8_t* mm = static_cast<uint8_t*>(mmap(nullptr, map + 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
        mprotect(mm + map, 4096, PROT_NONE);
        uint8_t* tr = mm + map - bytes;
        for (size_t i = 0; i < bytes; ++i) tr[i] = uint8_t(rng());
        std::vector<int> sums(size_t(kt) * nt * 256);           // [row tile][col tile][r * 16 + c]
        for (int r = 0; r < kt; ++r) for (int t = 0; t < nt; ++t) for (int i = 0; i < 256; ++i)
            sums[(size_t(r) * nt + t) * 256 + PERM[i]] = bytesum(uint16_t(ref_state(tr + (size_t(r) * nt + t) * TF_TB[f], f, i)));
        Mat mat{ tr, nullptr, nullptr, k, n, 0, TF_TB[f], f };
        for (int m = 1; m <= 8; ++m)
        {
            std::vector<std::vector<int16_t>> xq(m); std::vector<std::vector<float>> xt(m), qs(m);
            std::vector<const void*> xp; std::vector<const float*> qp;
            for (int i = 0; i < m; ++i)
            {
                xq[i].resize(k * 2); xt[i].resize(k); qs[i].resize(k / 128);
                for (auto& v : xt[i]) v = float(int64_t(rng() % 2000001) - 1000000) * 1e-5f;
                float s = 0;
                for (int b = 0; b < k / 128; ++b) qs[i][b] = quant_block_p16(&xt[i][b * 128], &xq[i][b * 256], &s);
                xp.push_back(xq[i].data()); qp.push_back(qs[i].data());
            }
            for (int r0 = 0; r0 < kt; r0 += 8) for (int R = 8; r0 + R <= kt; R += 8)
            for (int t0 : { 0, 3 })
            {
                const int C = nt - t0;
                std::vector<float> ref(size_t(m) * C * 16);
                for (int i = 0; i < m; ++i) for (int c = 0; c < C * 16; ++c)
                {
                    float acc[4] = {};
                    for (int r = r0; r < r0 + R; r += 8)
                        for (int l = 0; l < 4; ++l)
                        {
                            int64_t a = 0;
                            for (int rr = r; rr < r + 8; ++rr) for (int q = 0; q < 4; ++q)
                            {
                                const int row = 2 * q + (l & 1) + (l & 2) * 4;
                                a += int64_t(sums[(size_t(rr) * nt + t0 + c / 16) * 256 + row * 16 + c % 16])
                                     * int(std::nearbyint(xt[i][rr * 16 + row] * (1.0f / qs[i][r / 8])));
                            }
                            acc[l] = std::fma(float(a), qs[i][r / 8], acc[l]);
                        }
                    ref[size_t(i) * C * 16 + c] = (acc[0] + acc[1]) + (acc[2] + acc[3]);
                }
                const bool v0 = vbmi_ok, a0 = avxvnni_ok;
                for (int path = 0; path < 3; ++path)            // AVX2, AVX-VNNI, AVX-512 VBMI
                {
                    if ((path == 1 && !a0) || (path == 2 && !v0)) continue;
                    vbmi_ok = path == 2; avxvnni_ok = path == 1;
                    std::vector<float> y(ref.size());
                    rect_m(3, m, mat, r0, R, t0, C, xp.data(), qp.data(), y.data(), size_t(C) * 16);
                    if (std::memcmp(y.data(), ref.data(), ref.size() * 4))
                    { ++bad; printf("MISMATCH format %d path %d m %d r0 %d R %d t0 %d\n", f, path, m, r0, R, t0); }
                }
                vbmi_ok = v0; avxvnni_ok = a0;
            }
        }
        munmap(mm, map + 4096);
    }
    printf("%s (avxvnni %d, vbmi %d)\n", bad ? "FAILED" : "ok", int(avxvnni_ok), int(vbmi_ok));
    return bad != 0;
}

static int bench(const std::string& spec, double secs)
{
    std::vector<int> cpus; std::stringstream ss(spec); std::string t;
    while (std::getline(ss, t, ',')) cpus.push_back(std::stoi(t));
    Pool pool; pool.start(int(cpus.size()), cpus);
    const int H = 5120, I = 2304, E = 192;                       // ~1.8 GB: far beyond any L3, as in the RAM tier
    g_act_limit = 10.0f;
    std::mt19937_64 rng(3);
    std::vector<uint16_t> scale(H, f2h(0.01f));
    for (int f : { TF_K2, TF_K25 })
    {
        const size_t mb = size_t(H) / 16 * (I / 16) * TF_TB[f];
        uint64_t* all = static_cast<uint64_t*>(big_alloc(mb * 3 * E));
        for (size_t i = 0; i < mb * 3 * E / 8; ++i) all[i] = rng();
        Layer L; L.H = H; L.I = I; L.ex.resize(E);
        for (int e = 0; e < E; ++e)
        {
            const uint8_t* b = reinterpret_cast<uint8_t*>(all) + mb * 3 * e;
            L.ex[e] = { { b, scale.data(), scale.data(), H, I, 0, TF_TB[f], f }, { b + mb, scale.data(), scale.data(), H, I, 0, TF_TB[f], f },
                        { b + 2 * mb, scale.data(), scale.data(), I, H, 0, TF_TB[f], f } };
        }
        for (auto [m, picks] : { std::pair{ 1, 1 }, { 1, 4 }, { 1, 12 }, { 2, 4 }, { 3, 4 } })
        {
            std::vector<float> x(size_t(m) * H), out(size_t(m) * H);
            for (auto& v : x) v = float(int(rng() % 2001) - 1000) * 1e-3f;
            std::vector<double> ms; int e = 0; const double t0 = now();
            while (now() - t0 < secs)
            {
                std::vector<std::vector<std::pair<int, float>>> route(m);
                for (int j = 0; j < picks; ++j, e = (e + 1) % E) for (int i = 0; i < m; ++i) route[i].push_back({ e, 1.0f / picks });
                const double a = now();
                moe_forward4(pool, L, x.data(), m, route, out.data(), 2);
                ms.push_back((now() - a) * 1e3 / picks);
            }
            std::sort(ms.begin(), ms.end());
            printf("K %s  %d token(s)/expert, %2d experts a call: median %.3f  p95 %.3f ms per expert\n", f == TF_K2 ? "2  " : "2.5", m, picks, ms[ms.size() / 2], ms[ms.size() * 95 / 100]);
        }
        free(all);
    }
    pool.stop();
    return 0;
}

int main(int argc, char** argv)
{
    init_perm(); init_tables(); init_p16(); configure_env();
    if (argc > 2 && !strcmp(argv[1], "bench")) return bench(argv[2], argc > 3 ? atof(argv[3]) : 2.0);
    return check();
}
