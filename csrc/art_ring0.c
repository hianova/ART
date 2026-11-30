#include "flow.h"
#include "flow_snf_ring0.h"
#include "art_flow_arena.h"
#include "art_flow_contract.h"
#include "art_flow_kernel.h"
#include "art_ring0.h"

static inline uint32_t art__abs_diff_u32(uint32_t a, uint32_t b) {
    return (a >= b) ? (a - b) : (b - a);
}

static inline uint8_t art__rgb_to_y(uint8_t r, uint8_t g, uint8_t b) {
    uint32_t y = (UINT32_C(77) * (uint32_t)r + UINT32_C(150) * (uint32_t)g +
                  UINT32_C(29) * (uint32_t)b + UINT32_C(128)) >> 8U;
    return (y > 255U) ? (uint8_t)255U : (uint8_t)y;
}

static inline uint8_t art__rgb_to_cb_u8(uint8_t r, uint8_t g, uint8_t b) {
    uint32_t pos = UINT32_C(32768) + UINT32_C(128) * (uint32_t)b;
    uint32_t neg = UINT32_C(43) * (uint32_t)r + UINT32_C(85) * (uint32_t)g;
    uint32_t v = (pos > neg) ? ((pos - neg) >> 8U) : 0U;
    return (v > 255U) ? (uint8_t)255U : (uint8_t)v;
}

static inline uint8_t art__rgb_to_cr_u8(uint8_t r, uint8_t g, uint8_t b) {
    uint32_t pos = UINT32_C(32768) + UINT32_C(128) * (uint32_t)r;
    uint32_t neg = UINT32_C(107) * (uint32_t)g + UINT32_C(21) * (uint32_t)b;
    uint32_t v = (pos > neg) ? ((pos - neg) >> 8U) : 0U;
    return (v > 255U) ? (uint8_t)255U : (uint8_t)v;
}

uint32_t art_hilbert_d2xy(uint32_t n, uint32_t d, uint32_t *rx_out, uint32_t *ry_out) {
    uint32_t x = 0U;
    uint32_t y = 0U;
    uint32_t t = d;
    for (uint32_t s = 1U; s < n; s <<= 1U) {
        uint32_t rx = 1U & (t >> 1U);
        uint32_t ry = 1U & (t ^ rx);
        if (s == 128U) {
            /* Invoke FLOW-certified Hilbert quadrant rotation FIR kernel */
            uint64_t in[4] = {(uint64_t)x, (uint64_t)y, (uint64_t)rx, (uint64_t)ry};
            uint64_t out[2] = {0ULL, 0ULL};
            art_flow_hilbert_rot(in, out);
            x = (uint32_t)(out[0] & 0xFFFFU);
            y = (uint32_t)(out[1] & 0xFFFFU);
        } else {
            if (ry == 0U) {
                if (rx == 1U) {
                    x = (s - 1U) - x;
                    y = (s - 1U) - y;
                }
                uint32_t tmp = x;
                x = y;
                y = tmp;
            }
        }
        x += s * rx;
        y += s * ry;
        t >>= 2U;
    }
    if (rx_out != NULL) {
        *rx_out = x;
    }
    if (ry_out != NULL) {
        *ry_out = y;
    }
    return 1U;
}

uint64_t art_fnv1a64(const void *data, uint32_t len) {
    const uint8_t *p = (const uint8_t *)data;
    uint64_t h = UINT64_C(0xCBF29CE484222325);
    if (p == NULL) {
        return h;
    }
    for (uint32_t i = 0U; i < len; ++i) {
        h ^= (uint64_t)p[i];
        h *= UINT64_C(1099511628211);
    }
    return h;
}

uint32_t art_isqrt_u64(uint64_t v) {
    uint64_t res = 0ULL;
    uint64_t bit = UINT64_C(1) << 62U;
    while (bit > v) {
        bit >>= 2U;
    }
    while (bit != 0ULL) {
        if (v >= res + bit) {
            v -= res + bit;
            res = (res >> 1U) + bit;
        } else {
            res >>= 1U;
        }
        bit >>= 2U;
    }
    return (res > UINT32_MAX) ? UINT32_MAX : (uint32_t)res;
}

static void art__downsample2(const uint8_t *src, uint32_t src_side, uint8_t *dst) {
    uint32_t dst_side = src_side >> 1U;
    for (uint32_t dy = 0U; dy < dst_side; ++dy) {
        uint32_t sy = dy << 1U;
        for (uint32_t dx = 0U; dx < dst_side; ++dx) {
            uint32_t sx = dx << 1U;
            uint32_t sum = (uint32_t)src[sy * src_side + sx] +
                           (uint32_t)src[sy * src_side + sx + 1U] +
                           (uint32_t)src[(sy + 1U) * src_side + sx] +
                           (uint32_t)src[(sy + 1U) * src_side + sx + 1U] + 2U;
            dst[dy * dst_side + dx] = (uint8_t)(sum >> 2U);
        }
    }
}

static void art__hilbert_pack_grid(const uint8_t *grid, uint32_t side, uint8_t *out_stream) {
    uint32_t total = side * side;
    for (uint32_t d = 0U; d < total; ++d) {
        uint32_t x = 0U;
        uint32_t y = 0U;
        art_hilbert_d2xy(side, d, &x, &y);
        out_stream[d] = grid[y * side + x];
    }
}

void art_extract_streams(const uint8_t rgb24[ART_RGB24_BYTES], art_info_streams_t *out) {
    if (rgb24 == NULL || out == NULL) {
        return;
    }
    uint8_t y_grid[ART_PIXELS];
    uint8_t c_grid[ART_PIXELS];
    uint8_t g128[128U * 128U];
    uint8_t g64[64U * 64U];
    uint8_t c128[128U * 128U];
    uint8_t c64[64U * 64U];
    uint8_t g32[32U * 32U];

    for (uint32_t i = 0U; i < ART_PIXELS; ++i) {
        uint8_t r = rgb24[3U * i];
        uint8_t g = rgb24[3U * i + 1U];
        uint8_t b = rgb24[3U * i + 2U];
        y_grid[i] = art__rgb_to_y(r, g, b);
        uint32_t cb = (uint32_t)art__rgb_to_cb_u8(r, g, b);
        uint32_t cr = (uint32_t)art__rgb_to_cr_u8(r, g, b);
        uint32_t mag = art__abs_diff_u32(cb, 128U) + art__abs_diff_u32(cr, 128U);
        c_grid[i] = (mag > 255U) ? (uint8_t)255U : (uint8_t)mag;
    }

    art__hilbert_pack_grid(y_grid, 256U, out->y256);

    art__downsample2(y_grid, 256U, g128);
    art__hilbert_pack_grid(g128, 128U, out->y128);

    art__downsample2(g128, 128U, g64);
    art__hilbert_pack_grid(g64, 64U, out->y64);

    art__downsample2(g64, 64U, g32);
    art__hilbert_pack_grid(g32, 32U, out->y32);

    /* Center 128x128 foreground crop vs 128x128 outer perimeter band */
    uint8_t fg_grid[128U * 128U];
    uint8_t bg_grid[128U * 128U];
    for (uint32_t r = 0U; r < 128U; ++r) {
        for (uint32_t c = 0U; c < 128U; ++c) {
            fg_grid[r * 128U + c] = y_grid[(64U + r) * 256U + (64U + c)];
        }
    }
    uint32_t bg_idx = 0U;
    /* Top rows 0..31 and bottom rows 224..255 (16384 pixels exact) in spatial order */
    for (uint32_t r = 0U; r < 32U; ++r) {
        for (uint32_t c = 0U; c < 256U; ++c) {
            bg_grid[bg_idx++] = y_grid[r * 256U + c];
        }
    }
    for (uint32_t r = 224U; r < 256U; ++r) {
        for (uint32_t c = 0U; c < 256U; ++c) {
            bg_grid[bg_idx++] = y_grid[r * 256U + c];
        }
    }
    art__hilbert_pack_grid(fg_grid, 128U, out->fg_salient);
    for (uint32_t i = 0U; i < 128U * 128U; ++i) {
        out->bg_outer[i] = bg_grid[i];
    }

    /* Causal 64x64 Y & Chroma streams */
    art__downsample2(c_grid, 256U, c128);
    art__downsample2(c128, 128U, c64);
    for (uint32_t i = 0U; i < 64U * 64U; ++i) {
        out->y_sub[i] = out->y64[i];
    }
    art__hilbert_pack_grid(c64, 64U, out->c_sub);
}

static uint32_t art__tile_sobel(const uint8_t y_grid[ART_PIXELS],
                                uint32_t x,
                                uint32_t y,
                                uint32_t *out_gx,
                                uint32_t *out_gy) {
    uint32_t xm1 = (x > 0U) ? (x - 1U) : 0U;
    uint32_t xp1 = (x + 1U < ART_IMG_W) ? (x + 1U) : (ART_IMG_W - 1U);
    uint32_t ym1 = (y > 0U) ? (y - 1U) : 0U;
    uint32_t yp1 = (y + 1U < ART_IMG_H) ? (y + 1U) : (ART_IMG_H - 1U);

    uint32_t p00 = y_grid[ym1 * ART_IMG_W + xm1];
    uint32_t p01 = y_grid[ym1 * ART_IMG_W + x];
    uint32_t p02 = y_grid[ym1 * ART_IMG_W + xp1];
    uint32_t p10 = y_grid[y * ART_IMG_W + xm1];
    uint32_t p12 = y_grid[y * ART_IMG_W + xp1];
    uint32_t p20 = y_grid[yp1 * ART_IMG_W + xm1];
    uint32_t p21 = y_grid[yp1 * ART_IMG_W + x];
    uint32_t p22 = y_grid[yp1 * ART_IMG_W + xp1];

    uint32_t gx_pos = p02 + (2U * p12) + p22;
    uint32_t gx_neg = p00 + (2U * p10) + p20;
    uint32_t gy_pos = p20 + (2U * p21) + p22;
    uint32_t gy_neg = p00 + (2U * p01) + p02;

    uint32_t agx = art__abs_diff_u32(gx_pos, gx_neg);
    uint32_t agy = art__abs_diff_u32(gy_pos, gy_neg);
    *out_gx = agx;
    *out_gy = agy;
    return agx + agy;
}

static uint32_t art__log2_q16_u64(uint64_t val, uint64_t total) {
    /* Approximate log2(total / val) in Q16? No, simple exact binary entropy contribution:
     * returns floor(65536 * val/total * (16 - log2_floor(val*65536/total))) safely via bit scan */
    if (val == 0ULL || total == 0ULL) {
        return 0U;
    }
    uint64_t p_q16 = flow_udivmod_u64(val << 16U, total, NULL);
    if (p_q16 == 0ULL) {
        return 0U;
    }
    uint32_t msb = 0U;
    uint64_t tmp = p_q16;
    while (tmp > 1ULL) {
        tmp >>= 1U;
        msb++;
    }
    uint32_t info_bits = (16U >= msb) ? (16U - msb) : 0U;
    return (uint32_t)((p_q16 * (uint64_t)info_bits));
}

void art_analyze_frame_q16(const uint8_t rgb24[ART_RGB24_BYTES], art_metrics_q16_t *out) {
    if (rgb24 == NULL || out == NULL) {
        return;
    }
    flow_ring0_memzero(out, sizeof(*out));
    out->frame_digest64 = art_fnv1a64(rgb24, ART_RGB24_BYTES);

    uint8_t y_grid[ART_PIXELS];
    uint32_t hist_y[256];
    uint32_t zones[10];
    for (uint32_t i = 0U; i < 256U; ++i) {
        hist_y[i] = 0U;
    }
    for (uint32_t i = 0U; i < 10U; ++i) {
        zones[i] = 0U;
    }

    uint64_t sum_y = 0ULL;
    uint64_t sum_y2 = 0ULL;
    uint64_t sum_sat = 0ULL;
    uint64_t sum_c = 0ULL;
    uint64_t sum_c2 = 0ULL;
    uint32_t clip_cnt = 0U;

    for (uint32_t i = 0U; i < ART_PIXELS; ++i) {
        uint8_t r = rgb24[3U * i];
        uint8_t g = rgb24[3U * i + 1U];
        uint8_t b = rgb24[3U * i + 2U];
        uint8_t y = art__rgb_to_y(r, g, b);
        y_grid[i] = y;
        hist_y[y]++;
        uint32_t z = (uint32_t)flow_udivmod_u64((uint64_t)y * 10ULL, 256ULL, NULL);
        if (z > 9U) {
            z = 9U;
        }
        zones[z]++;
        sum_y += (uint64_t)y;
        sum_y2 += (uint64_t)y * (uint64_t)y;
        if (y <= 6U || y >= 250U) {
            clip_cnt++;
        }

        uint32_t mx = (r >= g) ? ((r >= b) ? r : b) : ((g >= b) ? g : b);
        uint32_t mn = (r <= g) ? ((r <= b) ? r : b) : ((g <= b) ? g : b);
        uint32_t sat = (mx > 0U) ? (uint32_t)flow_udivmod_u64((uint64_t)(mx - mn) << 16U, (uint64_t)mx, NULL) : 0U;
        sum_sat += (uint64_t)sat;

        uint32_t cb = (uint32_t)art__rgb_to_cb_u8(r, g, b);
        uint32_t cr = (uint32_t)art__rgb_to_cr_u8(r, g, b);
        uint32_t c_mag = art__abs_diff_u32(cb, 128U) + art__abs_diff_u32(cr, 128U);
        sum_c += (uint64_t)c_mag;
        sum_c2 += (uint64_t)c_mag * (uint64_t)c_mag;
    }

    /* Y mean & std in Q16 (scaled to [0, 1] -> [0, 65536]) */
    uint64_t mean_y_q8 = (sum_y << 8U) >> 16U; /* mean_y * 256 */
    uint64_t mean_y2_q16 = sum_y2;             /* since N = 65536, sum_y2 == mean(y^2)*65536 */
    uint64_t var_y_q16 = (mean_y2_q16 > (mean_y_q8 * mean_y_q8)) ? (mean_y2_q16 - (mean_y_q8 * mean_y_q8)) : 0ULL;
    out->y_mean_q16 = (uint32_t)(sum_y >> 8U); /* (sum / 65536) * (65536 / 256) == sum >> 8 */
    out->y_std_q16 = (uint32_t)(art_isqrt_u64(var_y_q16 << 16U) >> 8U);

    out->sat_mean_q16 = (uint32_t)(sum_sat >> 16U);
    uint64_t mean_c = sum_c >> 16U;
    uint64_t var_c = (sum_c2 >> 16U) > (mean_c * mean_c) ? ((sum_c2 >> 16U) - (mean_c * mean_c)) : 0ULL;
    out->chroma_var_q16 = (uint32_t)flow_udivmod_u64(var_c << 16U, 65536ULL, NULL);
    out->clip_penalty_q16 = clip_cnt; /* count over 65536 is already Q16 fraction! */

    /* Tonal span: p95 - p05 normalized to [0, 65536] */
    uint32_t cum = 0U;
    uint32_t p05 = 0U;
    uint32_t p95 = 255U;
    uint32_t got_p05 = 0U;
    for (uint32_t v = 0U; v < 256U; ++v) {
        cum += hist_y[v];
        if (got_p05 == 0U && cum >= 3277U) {
            p05 = v;
            got_p05 = 1U;
        }
        if (cum >= 62259U) {
            p95 = v;
            break;
        }
    }
    uint32_t span = (p95 >= p05) ? (p95 - p05) : 0U;
    out->tonal_span_q16 = (uint32_t)flow_udivmod_u64((uint64_t)span << 16U, 255ULL, NULL);

    /* Zone entropy normalized (sum of 10 zone bits) */
    uint32_t zent = 0U;
    for (uint32_t z = 0U; z < 10U; ++z) {
        zent += art__log2_q16_u64((uint64_t)zones[z], (uint64_t)ART_PIXELS);
    }
    out->zone_entropy_q16 = zent;

    /* 8x8 Spatial Tile Sobel Metrics + Centroid + Orientation Coherence */
    uint64_t tile_energy[ART_TILES_TOTAL];
    uint64_t total_edge = 0ULL;
    uint64_t sum_wx = 0ULL;
    uint64_t sum_wy = 0ULL;
    uint64_t jxx = 0ULL;
    uint64_t jyy = 0ULL;
    uint64_t jortho = 0ULL;
    uint64_t jdiag = 0ULL;

    for (uint32_t ty = 0U; ty < ART_TILES_1D; ++ty) {
        for (uint32_t tx = 0U; tx < ART_TILES_1D; ++tx) {
            uint64_t te = 0ULL;
            for (uint32_t py = 0U; py < ART_TILE_SIDE; ++py) {
                uint32_t y = ty * ART_TILE_SIDE + py;
                for (uint32_t px = 0U; px < ART_TILE_SIDE; ++px) {
                    uint32_t x = tx * ART_TILE_SIDE + px;
                    uint32_t agx = 0U;
                    uint32_t agy = 0U;
                    uint32_t mag = art__tile_sobel(y_grid, x, y, &agx, &agy);
                    te += (uint64_t)mag;
                    total_edge += (uint64_t)mag;
                    sum_wx += (uint64_t)mag * (uint64_t)x;
                    sum_wy += (uint64_t)mag * (uint64_t)y;
                    jxx += (uint64_t)agx * (uint64_t)agx;
                    jyy += (uint64_t)agy * (uint64_t)agy;
                    if (agx >= (agy << 1U) || agy >= (agx << 1U)) {
                        jortho += (uint64_t)mag;
                    } else {
                        jdiag += (uint64_t)mag;
                    }
                }
            }
            tile_energy[ty * ART_TILES_1D + tx] = te;
        }
    }
    out->total_edge_energy = total_edge;

    /* Sort tile_energy ascending (insertion sort, n=64 fixed) for Gini + Top25%/Bottom50% focus ratio */
    for (uint32_t i = 1U; i < ART_TILES_TOTAL; ++i) {
        uint64_t key = tile_energy[i];
        uint32_t j = i;
        while (j > 0U && tile_energy[j - 1U] > key) {
            tile_energy[j] = tile_energy[j - 1U];
            j--;
        }
        tile_energy[j] = key;
    }

    if (total_edge > 0ULL) {
        uint64_t abs_pair_sum = 0ULL;
        for (uint32_t i = 0U; i < ART_TILES_TOTAL; ++i) {
            for (uint32_t j = i + 1U; j < ART_TILES_TOTAL; ++j) {
                abs_pair_sum += (tile_energy[j] - tile_energy[i]);
            }
        }
        /* Gini = (2 * sum_{i<j}|ti-tj|) / (2 * N * sum_t) = abs_pair_sum / (N * total_edge) */
        out->edge_gini_q16 = (uint32_t)flow_udivmod_u64(abs_pair_sum << 16U,
                                                        (uint64_t)ART_TILES_TOTAL * total_edge,
                                                        NULL);

        uint64_t bot32 = 0ULL;
        for (uint32_t i = 0U; i < 32U; ++i) {
            bot32 += tile_energy[i];
        }
        uint64_t top16 = 0ULL;
        for (uint32_t i = 48U; i < 64U; ++i) {
            top16 += tile_energy[i];
        }
        uint64_t mean_top_q8 = (top16 << 8U) >> 4U;
        uint64_t mean_bot_q8 = (bot32 << 8U) >> 5U;
        uint64_t denom = mean_bot_q8 + UINT64_C(256);
        uint64_t ratio = flow_udivmod_u64(mean_top_q8 << 16U, denom, NULL);
        out->focus_ratio_q16 = (ratio > UINT32_MAX) ? UINT32_MAX : (uint32_t)ratio;

        uint64_t jdiff = (jxx >= jyy) ? (jxx - jyy) : (jyy - jxx);
        uint64_t jsum = jxx + jyy;
        out->coherence_q16 = (jsum > 0ULL) ? (uint32_t)flow_udivmod_u64(jdiff << 16U, jsum, NULL) : 0U;

        uint64_t odiff = (jortho >= jdiag) ? (jortho - jdiag) : 0ULL;
        out->ortho_align_q16 = (jortho + jdiag > 0ULL)
                                   ? (uint32_t)flow_udivmod_u64(odiff << 16U, jortho + jdiag, NULL)
                                   : 0U;

        /* Centroid proximity to nearest of 4 Rule-of-Thirds power points:
         * thirds = {85, 171} in 0..255 coords; max half-diag distance ~ 180 -> proximity in [0, 65536] */
        uint32_t cx = (uint32_t)flow_udivmod_u64(sum_wx, total_edge, NULL);
        uint32_t cy = (uint32_t)flow_udivmod_u64(sum_wy, total_edge, NULL);
        static const uint32_t k_pts[4][2] = {{85U, 85U}, {171U, 85U}, {85U, 171U}, {171U, 171U}};
        uint32_t best_d2 = UINT32_MAX;
        for (uint32_t p = 0U; p < 4U; ++p) {
            uint32_t dx = art__abs_diff_u32(cx, k_pts[p][0]);
            uint32_t dy = art__abs_diff_u32(cy, k_pts[p][1]);
            uint32_t d2 = dx * dx + dy * dy;
            if (d2 < best_d2) {
                best_d2 = d2;
            }
        }
        uint32_t dist = art_isqrt_u64((uint64_t)best_d2);
        uint32_t pen = (dist < 180U) ? (uint32_t)flow_udivmod_u64((uint64_t)dist << 16U, 180ULL, NULL) : ART_Q16_ONE;
        out->thirds_align_q16 = (ART_Q16_ONE >= pen) ? (ART_Q16_ONE - pen) : 0U;
    }
}

int32_t art_fusion_score_q16(uint32_t w_info_q16,
                             uint32_t w_bloom_q16,
                             int32_t info_feat_q16,
                             int32_t bloom_feat_q16) {
    if (!flow_contract_art_fusion_guard_pre_holds(32768, 32768, 65536, 32768)) {
        return 0;
    }
    int64_t term_i = ((int64_t)w_info_q16 * (int64_t)info_feat_q16) >> 16;
    int64_t term_b = ((int64_t)w_bloom_q16 * (int64_t)bloom_feat_q16) >> 16;
    return (int32_t)(term_i + term_b);
}
