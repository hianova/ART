#include <metal_stdlib>
using namespace metal;

struct ArtObsCell64 {
    float lum;
    float edge_mag;
    float abs_gx;
    float abs_gy;
    float sat;
    uint  is_clip;
    uint  zone;
    uint  pad0;
};

struct ArtStatsOut {
    float tile_energy[64];
    float tile_lum[64];
    uint  zone_hist[10];
    uint  clip_count;
    float sum_wx;
    float sum_wy;
    float sum_w;
    float jxx;
    float jyy;
    float jortho;
    float jdiag;
    float sat_sum;
    float lum_sum;
};

inline float art_block_lum(texture2d<half, access::read> img, int bx, int by) {
    int cx = clamp(bx, 0, 63);
    int cy = clamp(by, 0, 63);
    float a = 0.0f;
    for (int yy = 0; yy < 2; ++yy) {
        for (int xx = 0; xx < 2; ++xx) {
            half4 c = img.read(uint2(uint(cx * 4 + xx * 2 + 1), uint(cy * 4 + yy * 2 + 1)));
            a += float(0.299h * c.r + 0.587h * c.g + 0.114h * c.b);
        }
    }
    return a * 0.25f;
}

kernel void k_art_vision_prep(texture2d<half, access::read> img [[texture(0)]],
                              device ArtObsCell64 *cells [[buffer(0)]],
                              uint2 tid [[thread_position_in_threadgroup]],
                              uint2 gid [[thread_position_in_grid]]) {
    threadgroup float tg_lum[10][10];
    float lum = 0.0f;
    float sat = 0.0f;
    uint clip_acc = 0u;
    if (gid.x < 64u && gid.y < 64u) {
        float lum_acc = 0.0f;
        float sat_acc = 0.0f;
        for (uint dy = 0u; dy < 4u; ++dy) {
            for (uint dx = 0u; dx < 4u; ++dx) {
                uint2 p = uint2(gid.x * 4u + dx, gid.y * 4u + dy);
                half4 c = img.read(p);
                float r = float(c.r), g = float(c.g), b = float(c.b);
                float y = 0.299f * r + 0.587f * g + 0.114f * b;
                lum_acc += y;
                float mx = max(r, max(g, b));
                float mn = min(r, min(g, b));
                sat_acc += (mx > 1e-4f) ? ((mx - mn) / mx) : 0.0f;
                if (y <= 0.025f || y >= 0.975f) {
                    clip_acc++;
                }
            }
        }
        lum = lum_acc * (1.0f / 16.0f);
        sat = sat_acc * (1.0f / 16.0f);
    }

    int ix = int(gid.x);
    int iy = int(gid.y);
    tg_lum[tid.y + 1u][tid.x + 1u] = lum;
    if (tid.x == 0u) tg_lum[tid.y + 1u][0u] = art_block_lum(img, ix - 1, iy);
    if (tid.x == 7u) tg_lum[tid.y + 1u][9u] = art_block_lum(img, ix + 1, iy);
    if (tid.y == 0u) tg_lum[0u][tid.x + 1u] = art_block_lum(img, ix, iy - 1);
    if (tid.y == 7u) tg_lum[9u][tid.x + 1u] = art_block_lum(img, ix, iy + 1);
    if (tid.x == 0u && tid.y == 0u) tg_lum[0u][0u] = art_block_lum(img, ix - 1, iy - 1);
    if (tid.x == 7u && tid.y == 0u) tg_lum[0u][9u] = art_block_lum(img, ix + 1, iy - 1);
    if (tid.x == 0u && tid.y == 7u) tg_lum[9u][0u] = art_block_lum(img, ix - 1, iy + 1);
    if (tid.x == 7u && tid.y == 7u) tg_lum[9u][9u] = art_block_lum(img, ix + 1, iy + 1);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (gid.x >= 64u || gid.y >= 64u) {
        return;
    }

    float p00 = tg_lum[tid.y][tid.x];
    float p01 = tg_lum[tid.y][tid.x + 1u];
    float p02 = tg_lum[tid.y][tid.x + 2u];
    float p10 = tg_lum[tid.y + 1u][tid.x];
    float p12 = tg_lum[tid.y + 1u][tid.x + 2u];
    float p20 = tg_lum[tid.y + 2u][tid.x];
    float p21 = tg_lum[tid.y + 2u][tid.x + 1u];
    float p22 = tg_lum[tid.y + 2u][tid.x + 2u];

    float gx = abs((p02 + 2.0f * p12 + p22) - (p00 + 2.0f * p10 + p20));
    float gy = abs((p20 + 2.0f * p21 + p22) - (p00 + 2.0f * p01 + p02));
    uint z = clamp(uint(lum * 10.0f), 0u, 9u);

    uint idx = gid.y * 64u + gid.x;
    cells[idx] = ArtObsCell64{lum, gx + gy, gx, gy, sat, clip_acc, z, 0u};
}

kernel void k_art_reduce_tiles(device const ArtObsCell64 *cells [[buffer(0)]],
                               device ArtStatsOut *out [[buffer(1)]],
                               uint gid [[thread_position_in_grid]]) {
    /* 64 threads (one per 8x8 tile of 64x64 grid); thread 0 also aggregates globals */
    if (gid < 64u) {
        uint tx = gid & 7u;
        uint ty = gid >> 3u;
        float e_sum = 0.0f;
        float l_sum = 0.0f;
        for (uint ly = 0u; ly < 8u; ++ly) {
            uint y = ty * 8u + ly;
            for (uint lx = 0u; lx < 8u; ++lx) {
                uint x = tx * 8u + lx;
                ArtObsCell64 c = cells[y * 64u + x];
                e_sum += c.edge_mag;
                l_sum += c.lum;
            }
        }
        out->tile_energy[gid] = e_sum * (1.0f / 64.0f);
        out->tile_lum[gid] = l_sum * (1.0f / 64.0f);
    }

    if (gid == 0u) {
        for (uint z = 0u; z < 10u; ++z) {
            out->zone_hist[z] = 0u;
        }
        uint clip_c = 0u;
        float swx = 0.0f, swy = 0.0f, sw = 0.0f;
        float jxx = 0.0f, jyy = 0.0f, jortho = 0.0f, jdiag = 0.0f;
        float sat_s = 0.0f, lum_s = 0.0f;

        for (uint y = 0u; y < 64u; ++y) {
            for (uint x = 0u; x < 64u; ++x) {
                ArtObsCell64 c = cells[y * 64u + x];
                out->zone_hist[min(c.zone, 9u)]++;
                clip_c += c.is_clip;
                float w = c.edge_mag;
                sw += w;
                swx += w * ((float(x) + 0.5f) / 64.0f);
                swy += w * ((float(y) + 0.5f) / 64.0f);
                jxx += c.abs_gx * c.abs_gx;
                jyy += c.abs_gy * c.abs_gy;
                if (c.abs_gx >= 2.0f * c.abs_gy || c.abs_gy >= 2.0f * c.abs_gx) {
                    jortho += w;
                } else {
                    jdiag += w;
                }
                sat_s += c.sat;
                lum_s += c.lum;
            }
        }
        out->clip_count = clip_c;
        out->sum_wx = swx;
        out->sum_wy = swy;
        out->sum_w = sw;
        out->jxx = jxx;
        out->jyy = jyy;
        out->jortho = jortho;
        out->jdiag = jdiag;
        out->sat_sum = sat_s;
        out->lum_sum = lum_s;
    }
}
