#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct ArtObsCell64 {
    float lum;
    float edge_mag;
    float abs_gx;
    float abs_gy;
    float sat;
    uint32_t is_clip;
    uint32_t zone;
    uint32_t pad0;
};

struct ArtStatsOut {
    float tile_energy[64];
    float tile_lum[64];
    uint32_t zone_hist[10];
    uint32_t clip_count;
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

struct ArtBloomMetrics {
    double edge_gini;
    double focus_ratio;
    double grad_coherence;
    double ortho_align;
    double thirds_align;
    double tonal_span;
    double zone_entropy;
    double clip_ratio;
    double fg_bg_lum_contrast;
    double mean_sat;
    double mean_lum;
    double fg_cx;
    double fg_cy;
    double gpu_ms;
    uint32_t max_tg;
};

static bool run_gpu_frame(id<MTLDevice> dev,
                          id<MTLCommandQueue> queue,
                          id<MTLComputePipelineState> psoPrep,
                          id<MTLComputePipelineState> psoRed,
                          id<MTLTexture> tex,
                          id<MTLBuffer> cellBuf,
                          id<MTLBuffer> outBuf,
                          const uint8_t *rgba8,
                          ArtBloomMetrics *out) {
    MTLRegion region = MTLRegionMake2D(0, 0, 256, 256);
    [tex replaceRegion:region mipmapLevel:0 withBytes:rgba8 bytesPerRow:256 * 4];

    @autoreleasepool {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        [enc setComputePipelineState:psoPrep];
        [enc setTexture:tex atIndex:0];
        [enc setBuffer:cellBuf offset:0 atIndex:0];
        [enc dispatchThreads:MTLSizeMake(64, 64, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];

        [enc setComputePipelineState:psoRed];
        [enc setBuffer:cellBuf offset:0 atIndex:0];
        [enc setBuffer:outBuf offset:0 atIndex:1];
        [enc dispatchThreads:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            return false;
        }

        double gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        if (gpu_ms < 0.0 || !std::isfinite(gpu_ms)) {
            gpu_ms = 0.0;
        }

        const auto *cells = reinterpret_cast<const ArtObsCell64 *>([cellBuf contents]);
        const auto *st = reinterpret_cast<const ArtStatsOut *>([outBuf contents]);

        /* Pair tile energy & luminance to compute FG (top 16 edge tiles) vs BG (bottom 32 edge tiles) */
        std::vector<std::pair<double, double>> tiles(64);
        double total_tile_e = 0.0;
        for (int i = 0; i < 64; ++i) {
            double e = static_cast<double>(st->tile_energy[i]);
            tiles[i] = {e, static_cast<double>(st->tile_lum[i])};
            total_tile_e += e;
        }
        std::sort(tiles.begin(), tiles.end(), [](const auto &a, const auto &b) {
            return a.first < b.first;
        });

        double gini = 0.0;
        double focus_ratio = 1.0;
        double fg_bg_contrast = 0.0;
        if (total_tile_e > 1e-12) {
            double pair_diff = 0.0;
            for (int i = 0; i < 64; ++i) {
                for (int j = i + 1; j < 64; ++j) {
                    pair_diff += (tiles[j].first - tiles[i].first);
                }
            }
            gini = pair_diff / (64.0 * total_tile_e);

            double bot_e = 0.0, bot_l = 0.0;
            for (int i = 0; i < 32; ++i) {
                bot_e += tiles[i].first;
                bot_l += tiles[i].second;
            }
            double top_e = 0.0, top_l = 0.0;
            for (int i = 48; i < 64; ++i) {
                top_e += tiles[i].first;
                top_l += tiles[i].second;
            }
            focus_ratio = (top_e / 16.0) / ((bot_e / 32.0) + 0.01);
            fg_bg_contrast = std::fabs((top_l / 16.0) - (bot_l / 32.0));
        }

        std::vector<double> lums(4096);
        for (int i = 0; i < 4096; ++i) {
            lums[i] = static_cast<double>(cells[i].lum);
        }
        std::sort(lums.begin(), lums.end());
        double tonal_span = lums[static_cast<size_t>(4095 * 0.95)] - lums[static_cast<size_t>(4095 * 0.05)];

        double zent = 0.0;
        for (int z = 0; z < 10; ++z) {
            double p = static_cast<double>(st->zone_hist[z]) / 4096.0;
            if (p > 1e-12) {
                zent -= p * std::log2(p);
            }
        }

        double jsum = static_cast<double>(st->jxx) + static_cast<double>(st->jyy);
        double coh = (jsum > 1e-12) ? (std::fabs(static_cast<double>(st->jxx) - static_cast<double>(st->jyy)) / jsum) : 0.0;

        double osum = static_cast<double>(st->jortho) + static_cast<double>(st->jdiag);
        double ortho = (osum > 1e-12) ? (std::max(0.0, static_cast<double>(st->jortho) - static_cast<double>(st->jdiag)) / osum) : 0.0;

        double cx = (st->sum_w > 1e-12f) ? static_cast<double>(st->sum_wx / st->sum_w) : 0.5;
        double cy = (st->sum_w > 1e-12f) ? static_cast<double>(st->sum_wy / st->sum_w) : 0.5;
        static const double kPts[4][2] = {{1.0 / 3.0, 1.0 / 3.0}, {2.0 / 3.0, 1.0 / 3.0},
                                          {1.0 / 3.0, 2.0 / 3.0}, {2.0 / 3.0, 2.0 / 3.0}};
        double best_d = 10.0;
        for (int k = 0; k < 4; ++k) {
            double dx = cx - kPts[k][0];
            double dy = cy - kPts[k][1];
            double d = std::sqrt(dx * dx + dy * dy);
            if (d < best_d) best_d = d;
        }
        double thirds = std::max(0.0, 1.0 - best_d / 0.70710678);

        out->edge_gini = gini;
        out->focus_ratio = focus_ratio;
        out->grad_coherence = coh;
        out->ortho_align = ortho;
        out->thirds_align = thirds;
        out->tonal_span = tonal_span;
        out->zone_entropy = zent;
        out->clip_ratio = static_cast<double>(st->clip_count) / 65536.0;
        out->fg_bg_lum_contrast = fg_bg_contrast;
        out->mean_sat = static_cast<double>(st->sat_sum) / 4096.0;
        out->mean_lum = static_cast<double>(st->lum_sum) / 4096.0;
        out->fg_cx = cx;
        out->fg_cy = cy;
        out->gpu_ms = gpu_ms;
        out->max_tg = static_cast<uint32_t>(std::min([psoPrep maxTotalThreadsPerThreadgroup],
                                                     [psoRed maxTotalThreadsPerThreadgroup]));
        (void)dev;
    }
    return true;
}

static bool load_rgba8(const char *path, std::vector<uint8_t> &buf) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return false;
    buf.resize(256 * 256 * 4);
    size_t n = fread(buf.data(), 1, buf.size(), fp);
    fclose(fp);
    return n == buf.size();
}

static void print_metrics_json(FILE *fp, const char *name, const ArtBloomMetrics &m, bool comma) {
    fprintf(fp,
            "    {\n"
            "      \"id\": \"%s\",\n"
            "      \"edge_gini\": %.6f,\n"
            "      \"focus_ratio\": %.6f,\n"
            "      \"grad_coherence\": %.6f,\n"
            "      \"ortho_align\": %.6f,\n"
            "      \"thirds_align\": %.6f,\n"
            "      \"tonal_span\": %.6f,\n"
            "      \"zone_entropy\": %.6f,\n"
            "      \"clip_ratio\": %.6f,\n"
            "      \"fg_bg_lum_contrast\": %.6f,\n"
            "      \"mean_sat\": %.6f,\n"
            "      \"mean_lum\": %.6f,\n"
            "      \"fg_cx\": %.6f,\n"
            "      \"fg_cy\": %.6f,\n"
            "      \"gpu_ms\": %.6f,\n"
            "      \"max_tg\": %u\n"
            "    }%s\n",
            name, m.edge_gini, m.focus_ratio, m.grad_coherence, m.ortho_align,
            m.thirds_align, m.tonal_span, m.zone_entropy, m.clip_ratio,
            m.fg_bg_lum_contrast, m.mean_sat, m.mean_lum, m.fg_cx, m.fg_cy,
            m.gpu_ms, m.max_tg, comma ? "," : "");
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: art_metal_vision <--selftest | --metallib <lib> ... | <in.rgba8> --json <out> | --batch <manifest> --out-json <out>>\n");
        return 1;
    }

    const char *shader_path = "shaders/art_vision.metal";
    bool selftest = false;
    const char *single_in = nullptr;
    const char *batch_in = nullptr;
    const char *out_json = nullptr;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--selftest") == 0) {
            selftest = true;
        } else if (strcmp(argv[i], "--shader") == 0 && i + 1 < argc) {
            shader_path = argv[++i];
        } else if (strcmp(argv[i], "--batch") == 0 && i + 1 < argc) {
            batch_in = argv[++i];
        } else if ((strcmp(argv[i], "--json") == 0 || strcmp(argv[i], "--out-json") == 0) && i + 1 < argc) {
            out_json = argv[++i];
        } else if (argv[i][0] != '-') {
            single_in = argv[i];
        }
    }

    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) {
        fprintf(stderr, "No Metal GPU device found\n");
        return 1;
    }
    id<MTLCommandQueue> queue = [dev newCommandQueue];
    NSError *err = nil;
    NSString *srcPath = [NSString stringWithUTF8String:shader_path];
    NSString *srcText = [NSString stringWithContentsOfFile:srcPath encoding:NSUTF8StringEncoding error:&err];
    if (!srcText) {
        fprintf(stderr, "Failed reading Metal shader %s: %s\n", shader_path,
                err ? [[err localizedDescription] UTF8String] : "unknown");
        return 1;
    }
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    id<MTLLibrary> lib = [dev newLibraryWithSource:srcText options:opts error:&err];
    if (!lib) {
        fprintf(stderr, "Failed compiling Metal shader %s: %s\n", shader_path,
                err ? [[err localizedDescription] UTF8String] : "unknown");
        return 1;
    }

    id<MTLFunction> fnPrep = [lib newFunctionWithName:@"k_art_vision_prep"];
    id<MTLFunction> fnRed = [lib newFunctionWithName:@"k_art_reduce_tiles"];
    id<MTLComputePipelineState> psoPrep = [dev newComputePipelineStateWithFunction:fnPrep error:&err];
    id<MTLComputePipelineState> psoRed = [dev newComputePipelineStateWithFunction:fnRed error:&err];
    if (!psoPrep || !psoRed) {
        fprintf(stderr, "Pipeline creation failed\n");
        return 1;
    }

    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                  width:256
                                                                                 height:256
                                                                              mipmapped:NO];
    td.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> tex = [dev newTextureWithDescriptor:td];
    id<MTLBuffer> cellBuf = [dev newBufferWithLength:4096 * sizeof(ArtObsCell64)
                                             options:MTLResourceStorageModeShared];
    id<MTLBuffer> outBuf = [dev newBufferWithLength:sizeof(ArtStatsOut)
                                            options:MTLResourceStorageModeShared];

    if (selftest) {
        std::vector<uint8_t> noise(256 * 256 * 4, 255);
        std::vector<uint8_t> doc(256 * 256 * 4, 255);
        uint64_t rng = UINT64_C(0x9E3779B97F4A7C15);
        for (uint32_t i = 0; i < 256 * 256; ++i) {
            rng ^= rng >> 12U;
            rng ^= rng << 25U;
            rng ^= rng >> 27U;
            uint8_t v = static_cast<uint8_t>((rng * UINT64_C(0x2545F4914F6CDD1D)) >> 56U);
            noise[i * 4 + 0] = v;
            noise[i * 4 + 1] = v;
            noise[i * 4 + 2] = v;

            uint32_t x = i & 255U, y = i >> 8U;
            uint32_t dx = (x >= 96U) ? (x - 96U) : (96U - x);
            uint32_t dy = (y >= 96U) ? (y - 96U) : (96U - y);
            uint8_t dv = 24U;
            if (dx < 36U && dy < 36U) {
                dv = ((x & 3U) == 0U || (y & 3U) == 0U) ? 235U : 110U;
            }
            doc[i * 4 + 0] = dv;
            doc[i * 4 + 1] = dv;
            doc[i * 4 + 2] = dv;
        }

        ArtBloomMetrics m_noise{}, m_doc{};
        if (!run_gpu_frame(dev, queue, psoPrep, psoRed, tex, cellBuf, outBuf, noise.data(), &m_noise) ||
            !run_gpu_frame(dev, queue, psoPrep, psoRed, tex, cellBuf, outBuf, doc.data(), &m_doc)) {
            fprintf(stderr, "Metal selftest execution failed\n");
            return 1;
        }
        if (m_doc.max_tg < 512U || m_doc.edge_gini <= m_noise.edge_gini || m_doc.focus_ratio <= m_noise.focus_ratio) {
            fprintf(stderr, "Metal selftest gate failed: tg=%u gini(doc=%.3f, noise=%.3f) focus(doc=%.2f, noise=%.2f)\n",
                    m_doc.max_tg, m_doc.edge_gini, m_noise.edge_gini, m_doc.focus_ratio, m_noise.focus_ratio);
            return 1;
        }
        printf("ART_BLOOM_METAL_SELFTEST_PASS (device=%s, max_tg=%u, doc_gini=%.3f vs noise=%.3f, doc_focus=%.2fx vs %.2fx, gpu_ms=%.3f)\n",
               [[dev name] UTF8String], m_doc.max_tg, m_doc.edge_gini, m_noise.edge_gini,
               m_doc.focus_ratio, m_noise.focus_ratio, m_doc.gpu_ms);
        return 0;
    }

    if (batch_in) {
        FILE *mf = fopen(batch_in, "r");
        if (!mf) {
            fprintf(stderr, "Cannot open batch manifest %s\n", batch_in);
            return 1;
        }
        std::vector<std::pair<std::string, std::string>> items;
        char id_buf[256], path_buf[1024];
        while (fscanf(mf, "%255s %1023s", id_buf, path_buf) == 2) {
            items.emplace_back(id_buf, path_buf);
        }
        fclose(mf);

        FILE *outf = out_json ? fopen(out_json, "w") : stdout;
        if (!outf) return 1;
        fprintf(outf, "{\n  \"device\": \"%s\",\n  \"results\": [\n", [[dev name] UTF8String]);
        std::vector<uint8_t> pix;
        double total_gpu_ms = 0.0;
        for (size_t idx = 0; idx < items.size(); ++idx) {
            if (!load_rgba8(items[idx].second.c_str(), pix)) {
                fprintf(stderr, "Failed loading %s\n", items[idx].second.c_str());
                return 1;
            }
            ArtBloomMetrics m{};
            if (!run_gpu_frame(dev, queue, psoPrep, psoRed, tex, cellBuf, outBuf, pix.data(), &m)) {
                return 1;
            }
            total_gpu_ms += m.gpu_ms;
            print_metrics_json(outf, items[idx].first.c_str(), m, idx + 1 < items.size());
        }
        fprintf(outf, "  ],\n  \"total_gpu_ms\": %.6f\n}\n", total_gpu_ms);
        if (out_json) fclose(outf);
        return 0;
    }

    if (single_in) {
        std::vector<uint8_t> pix;
        if (!load_rgba8(single_in, pix)) {
            fprintf(stderr, "Failed loading %s\n", single_in);
            return 1;
        }
        ArtBloomMetrics m{};
        if (!run_gpu_frame(dev, queue, psoPrep, psoRed, tex, cellBuf, outBuf, pix.data(), &m)) {
            return 1;
        }
        FILE *outf = out_json ? fopen(out_json, "w") : stdout;
        if (!outf) return 1;
        fprintf(outf, "{\n  \"results\": [\n");
        print_metrics_json(outf, single_in, m, false);
        fprintf(outf, "  ]\n}\n");
        if (out_json) fclose(outf);
        return 0;
    }

    return 1;
}
