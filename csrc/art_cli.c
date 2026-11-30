#include "art_ring0.h"
#include "art_flow_arena.h"

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint8_t g_img_buf[ART_RGB24_BYTES];
static uint8_t g_seen_hilbert[ART_PIXELS];
static art_info_streams_t g_streams;

static int write_bin(const char *dir, const char *name, const uint8_t *buf, size_t len) {
    char path[512];
    int n = snprintf(path, sizeof(path), "%s/%s", dir, name);
    if (n <= 0 || (size_t)n >= sizeof(path)) {
        return 1;
    }
    FILE *fp = fopen(path, "wb");
    if (!fp) {
        return 1;
    }
    size_t w = fwrite(buf, 1U, len, fp);
    int rc = fclose(fp);
    return (w == len && rc == 0) ? 0 : 1;
}

static int cmd_selftest(void) {
    /* 1. Exhaustive Hilbert 256x256 bijectivity (65536/65536) */
    memset(g_seen_hilbert, 0, sizeof(g_seen_hilbert));
    for (uint32_t d = 0U; d < ART_PIXELS; ++d) {
        uint32_t x = 0U;
        uint32_t y = 0U;
        art_hilbert_d2xy(ART_IMG_W, d, &x, &y);
        if (x >= ART_IMG_W || y >= ART_IMG_H || g_seen_hilbert[y * ART_IMG_W + x] != 0U) {
            fprintf(stderr, "FAIL test1 hilbert bijection d=%u (%u,%u)\n", d, x, y);
            return 1;
        }
        g_seen_hilbert[y * ART_IMG_W + x] = 1U;
    }

    /* 2. Synthetic archetype separation: Flat vs Noise vs Documentary-Bokeh-Thirds */
    art_metrics_q16_t m_flat, m_noise, m_doc;

    /* Flat gradient */
    for (uint32_t y = 0U; y < 256U; ++y) {
        for (uint32_t x = 0U; x < 256U; ++x) {
            uint32_t idx = (y * 256U + x) * 3U;
            uint8_t v = (uint8_t)((x + y) >> 1U);
            g_img_buf[idx] = v;
            g_img_buf[idx + 1U] = v;
            g_img_buf[idx + 2U] = v;
        }
    }
    art_analyze_frame_q16(g_img_buf, &m_flat);

    /* Uniform pseudo-random noise */
    uint64_t rng = UINT64_C(0x9E3779B97F4A7C15);
    for (uint32_t i = 0U; i < ART_RGB24_BYTES; ++i) {
        rng ^= rng >> 12U;
        rng ^= rng << 25U;
        rng ^= rng >> 27U;
        uint64_t v = rng * UINT64_C(0x2545F4914F6CDD1D);
        g_img_buf[i] = (uint8_t)(v >> 56U);
    }
    art_analyze_frame_q16(g_img_buf, &m_noise);

    /* Centered/Thirds sharp subject with smooth dark background */
    for (uint32_t y = 0U; y < 256U; ++y) {
        for (uint32_t x = 0U; x < 256U; ++x) {
            uint32_t idx = (y * 256U + x) * 3U;
            uint8_t v = 24U;
            uint32_t dx = (x >= 96U) ? (x - 96U) : (96U - x);
            uint32_t dy = (y >= 96U) ? (y - 96U) : (96U - y);
            if (dx < 36U && dy < 36U) {
                v = ((x & 3U) == 0U || (y & 3U) == 0U) ? 235U : 110U;
            }
            g_img_buf[idx] = v;
            g_img_buf[idx + 1U] = v;
            g_img_buf[idx + 2U] = v;
        }
    }
    art_analyze_frame_q16(g_img_buf, &m_doc);

    if (sizeof(art_photo_cell_t) != 64U) {
        fprintf(stderr, "FAIL test2 arena struct size=%zu\n", sizeof(art_photo_cell_t));
        return 1;
    }
    if (m_doc.edge_gini_q16 <= m_noise.edge_gini_q16 ||
        m_doc.focus_ratio_q16 <= m_noise.focus_ratio_q16 ||
        m_flat.tonal_span_q16 == 0U) {
        fprintf(stderr, "FAIL test3 archetype separation doc_gini=%u noise_gini=%u doc_focus=%u noise_focus=%u\n",
                m_doc.edge_gini_q16, m_noise.edge_gini_q16, m_doc.focus_ratio_q16, m_noise.focus_ratio_q16);
        return 1;
    }

    if (art_fusion_score_q16(32768U, 32768U, 65536, 65536) != 65536) {
        fprintf(stderr, "FAIL test4 fusion score\n");
        return 1;
    }

    printf("ART_SELFTEST_PASS (Hilbert 65536/65536 + Gini doc=%.3f vs noise=%.3f + Focus %.2fx vs %.2fx)\n",
           (double)m_doc.edge_gini_q16 / 65536.0, (double)m_noise.edge_gini_q16 / 65536.0,
           (double)m_doc.focus_ratio_q16 / 65536.0, (double)m_noise.focus_ratio_q16 / 65536.0);
    return 0;
}

static int cmd_extract(const char *in_rgb, const char *out_dir, const char *out_json) {
    FILE *fp = fopen(in_rgb, "rb");
    if (!fp) {
        fprintf(stderr, "Cannot open %s\n", in_rgb);
        return 1;
    }
    size_t n = fread(g_img_buf, 1U, ART_RGB24_BYTES, fp);
    fclose(fp);
    if (n != ART_RGB24_BYTES) {
        fprintf(stderr, "Expected %u bytes in %s, got %zu\n", ART_RGB24_BYTES, in_rgb, n);
        return 1;
    }

    art_metrics_q16_t m;
    art_analyze_frame_q16(g_img_buf, &m);
    art_extract_streams(g_img_buf, &g_streams);

    if (write_bin(out_dir, "hilbert_y32.bin", g_streams.y32, sizeof(g_streams.y32)) != 0 ||
        write_bin(out_dir, "hilbert_y64.bin", g_streams.y64, sizeof(g_streams.y64)) != 0 ||
        write_bin(out_dir, "hilbert_y128.bin", g_streams.y128, sizeof(g_streams.y128)) != 0 ||
        write_bin(out_dir, "hilbert_y256.bin", g_streams.y256, sizeof(g_streams.y256)) != 0 ||
        write_bin(out_dir, "hilbert_fg.bin", g_streams.fg_salient, sizeof(g_streams.fg_salient)) != 0 ||
        write_bin(out_dir, "hilbert_bg.bin", g_streams.bg_outer, sizeof(g_streams.bg_outer)) != 0 ||
        write_bin(out_dir, "hilbert_y_sub.bin", g_streams.y_sub, sizeof(g_streams.y_sub)) != 0 ||
        write_bin(out_dir, "hilbert_c_sub.bin", g_streams.c_sub, sizeof(g_streams.c_sub)) != 0) {
        fprintf(stderr, "Failed writing stream bins to %s\n", out_dir);
        return 1;
    }

    FILE *jf = fopen(out_json, "w");
    if (!jf) {
        fprintf(stderr, "Cannot open %s\n", out_json);
        return 1;
    }
    fprintf(jf,
            "{\n"
            "  \"edge_gini_q16\": %u,\n"
            "  \"focus_ratio_q16\": %u,\n"
            "  \"coherence_q16\": %u,\n"
            "  \"ortho_align_q16\": %u,\n"
            "  \"thirds_align_q16\": %u,\n"
            "  \"tonal_span_q16\": %u,\n"
            "  \"zone_entropy_q16\": %u,\n"
            "  \"clip_penalty_q16\": %u,\n"
            "  \"chroma_var_q16\": %u,\n"
            "  \"sat_mean_q16\": %u,\n"
            "  \"y_mean_q16\": %u,\n"
            "  \"y_std_q16\": %u,\n"
            "  \"total_edge_energy\": %" PRIu64 ",\n"
            "  \"frame_digest64\": \"0x%016" PRIx64 "\"\n"
            "}\n",
            m.edge_gini_q16, m.focus_ratio_q16, m.coherence_q16, m.ortho_align_q16,
            m.thirds_align_q16, m.tonal_span_q16, m.zone_entropy_q16, m.clip_penalty_q16,
            m.chroma_var_q16, m.sat_mean_q16, m.y_mean_q16, m.y_std_q16,
            m.total_edge_energy, m.frame_digest64);
    fclose(jf);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: art_cli <selftest|extract <in.rgb24> <out_dir> <out.json>>\n");
        return 1;
    }
    if (strcmp(argv[1], "selftest") == 0) {
        return cmd_selftest();
    }
    if (strcmp(argv[1], "extract") == 0 && argc >= 5) {
        return cmd_extract(argv[2], argv[3], argv[4]);
    }
    fprintf(stderr, "Unknown args\n");
    return 1;
}
