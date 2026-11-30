#!/usr/bin/env python3
"""
Zero-shot validation of canonical public-domain world paintings on ART's
256x256 metadata-stripped INFO (Algorithmic MDL) + BLOOM (Apple M1 Metal 3)
pipeline, compared 3-way against Award Documentary (n=30) and Web Snapshots (n=30).
"""
from __future__ import annotations

import json
import math
import pathlib
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))

import photo_study  # noqa: E402

ART_METAL = ROOT / "build" / "art_metal_vision"
SHADER_PATH = ROOT / "shaders" / "art_vision.metal"
CORPUS_DIR = ROOT / "build" / "corpus"
RGB_DIR = CORPUS_DIR / "masterpieces_rgb24"
RGBA_DIR = CORPUS_DIR / "masterpieces_rgba8"
RAW_DIR = CORPUS_DIR / "masterpieces_raw"
MANIFEST_PATH = ROOT / "docs" / "MASTERPIECES_MANIFEST.json"
PHOTO_STUDY_JSON = ROOT / "build" / "art_study_results.json"
OUT_JSON = ROOT / "build" / "masterpiece_results.json"

USER_AGENT = "ART-Research-Project/1.0 (local documentary-vs-painting study; macOS)"

# Curated public-domain canonical paintings with exact Wikimedia Commons title + search fallback.
MASTERPIECE_SPECS: List[Dict[str, str]] = [
    {
        "id": "mp_01",
        "title": "Mona Lisa",
        "artist": "Leonardo da Vinci",
        "year": "1503",
        "movement": "High Renaissance",
        "file_title": "File:Mona Lisa, by Leonardo da Vinci, from C2RMF retouched.jpg",
        "search_query": "Mona Lisa Leonardo da Vinci C2RMF",
    },
    {
        "id": "mp_02",
        "title": "Girl with a Pearl Earring",
        "artist": "Johannes Vermeer",
        "year": "1665",
        "movement": "Dutch Golden Age",
        "file_title": "File:1665 Girl with a Pearl Earring.jpg",
        "search_query": "Girl with a Pearl Earring Vermeer Mauritshuis",
    },
    {
        "id": "mp_03",
        "title": "The Milkmaid",
        "artist": "Johannes Vermeer",
        "year": "1658",
        "movement": "Dutch Golden Age",
        "file_title": "File:Johannes Vermeer - Het melkmeisje - Google Art Project.jpg",
        "search_query": "Johannes Vermeer Het melkmeisje Rijksmuseum",
    },
    {
        "id": "mp_04",
        "title": "The Night Watch",
        "artist": "Rembrandt van Rijn",
        "year": "1642",
        "movement": "Dutch Golden Age",
        "file_title": "File:The Night Watch - HD.jpg",
        "search_query": "Night Watch Rembrandt Rijksmuseum",
    },
    {
        "id": "mp_05",
        "title": "The Starry Night",
        "artist": "Vincent van Gogh",
        "year": "1889",
        "movement": "Post-Impressionism",
        "file_title": "File:Van Gogh - Starry Night - Google Art Project.jpg",
        "search_query": "Van Gogh Starry Night MoMA",
    },
    {
        "id": "mp_06",
        "title": "Sunflowers",
        "artist": "Vincent van Gogh",
        "year": "1888",
        "movement": "Post-Impressionism",
        "file_title": "File:Vincent Willem van Gogh 127.jpg",
        "search_query": "Van Gogh Sunflowers National Gallery",
    },
    {
        "id": "mp_07",
        "title": "The Great Wave off Kanagawa",
        "artist": "Katsushika Hokusai",
        "year": "1831",
        "movement": "Ukiyo-e",
        "file_title": "File:Great Wave off Kanagawa2.jpg",
        "search_query": "Great Wave off Kanagawa Hokusai",
    },
    {
        "id": "mp_08",
        "title": "The Birth of Venus",
        "artist": "Sandro Botticelli",
        "year": "1485",
        "movement": "Early Renaissance",
        "file_title": "File:Sandro Botticelli - La nascita di Venere - Google Art Project - edited.jpg",
        "search_query": "Botticelli Birth of Venus Uffizi",
    },
    {
        "id": "mp_09",
        "title": "Wanderer above the Sea of Fog",
        "artist": "Caspar David Friedrich",
        "year": "1818",
        "movement": "Romanticism",
        "file_title": "File:Caspar David Friedrich - Wanderer above the sea of fog.jpg",
        "search_query": "Caspar David Friedrich Wanderer sea fog",
    },
    {
        "id": "mp_10",
        "title": "The Scream",
        "artist": "Edvard Munch",
        "year": "1893",
        "movement": "Expressionism",
        "file_title": "File:Edvard Munch, 1893, The Scream, oil, tempera and pastel on cardboard, 91 x 73 cm, National Gallery of Norway.jpg",
        "search_query": "Edvard Munch 1893 The Scream",
    },
    {
        "id": "mp_11",
        "title": "Las Meninas",
        "artist": "Diego Velazquez",
        "year": "1656",
        "movement": "Baroque",
        "file_title": "File:Las Meninas, by Diego Velázquez, from Prado in Google Earth.jpg",
        "search_query": "Las Meninas Velazquez Prado",
    },
    {
        "id": "mp_12",
        "title": "Impression, Sunrise",
        "artist": "Claude Monet",
        "year": "1872",
        "movement": "Impressionism",
        "file_title": "File:Monet - Impression, Sunrise.jpg",
        "search_query": "Monet Impression Sunrise",
    },
    {
        "id": "mp_13",
        "title": "Liberty Leading the People",
        "artist": "Eugene Delacroix",
        "year": "1830",
        "movement": "Romanticism",
        "file_title": "File:Eugène Delacroix - Le 28 Juillet. La Liberté guidant le peuple.jpg",
        "search_query": "Delacroix Liberty Leading the People",
    },
    {
        "id": "mp_14",
        "title": "The Kiss",
        "artist": "Gustav Klimt",
        "year": "1908",
        "movement": "Art Nouveau",
        "file_title": "File:The Kiss - Gustav Klimt - Google Cultural Institute.jpg",
        "search_query": "The Kiss Gustav Klimt Belvedere",
    },
    {
        "id": "mp_15",
        "title": "American Gothic",
        "artist": "Grant Wood",
        "year": "1930",
        "movement": "Regionalism",
        "file_title": "File:Grant Wood - American Gothic - Google Art Project.jpg",
        "search_query": "Grant Wood American Gothic",
    },
    {
        "id": "mp_16",
        "title": "A Sunday on La Grande Jatte",
        "artist": "Georges Seurat",
        "year": "1884",
        "movement": "Neo-Impressionism",
        "file_title": "File:A Sunday on La Grande Jatte, Georges Seurat, 1884.jpg",
        "search_query": "Sunday on La Grande Jatte Georges Seurat 1884",
    },
]


def fetch_with_retry(url: str, timeout: int = 25, max_retries: int = 4) -> bytes:
    for attempt in range(max_retries):
        time.sleep(0.5 if attempt == 0 else min(12.0, 2.0 * (2 ** (attempt - 1))))
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < max_retries:
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                if retry_after and retry_after.isdigit():
                    time.sleep(min(15.0, float(retry_after)))
                continue
            raise
    raise RuntimeError(f"Unreachable retry loop for {url}")


def commons_api(params: Dict[str, str]) -> dict:
    params = dict(params)
    params["format"] = "json"
    url = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(params)
    return json.loads(fetch_with_retry(url, timeout=20).decode("utf-8"))


def query_image_info(file_title: str) -> Optional[Dict[str, str]]:
    data = commons_api(
        {
            "action": "query",
            "titles": file_title,
            "prop": "imageinfo",
            "iiprop": "url|mime|size",
            "iiurlwidth": "512",
        }
    )
    pages = data.get("query", {}).get("pages", {})
    for page in pages.values():
        if "missing" in page:
            continue
        infos = page.get("imageinfo") or []
        if not infos:
            continue
        info = infos[0]
        mime = info.get("mime", "")
        if mime not in ("image/jpeg", "image/png", "image/webp"):
            continue
        dl_url = info.get("thumburl") or info.get("url")
        if not dl_url:
            continue
        return {
            "commons_title": page.get("title", file_title),
            "url": dl_url,
            "mime": mime,
            "orig_width": str(info.get("width", "")),
            "orig_height": str(info.get("height", "")),
        }
    return None


def resolve_painting_url(spec: Dict[str, str]) -> Optional[Dict[str, str]]:
    info = query_image_info(spec["file_title"])
    if info is not None:
        return info
    sr = commons_api(
        {
            "action": "query",
            "list": "search",
            "srnamespace": "6",
            "srsearch": spec["search_query"],
            "srlimit": "6",
        }
    )
    for hit in sr.get("query", {}).get("search", []):
        title = hit.get("title", "")
        if not title.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        info = query_image_info(title)
        if info is not None:
            return info
    return None


def download_and_normalize(item_id: str, url: str) -> Tuple[pathlib.Path, pathlib.Path]:
    RGB_DIR.mkdir(parents=True, exist_ok=True)
    RGBA_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    rgb_out = RGB_DIR / f"{item_id}.rgb24"
    rgba_out = RGBA_DIR / f"{item_id}.rgba8"
    if (
        rgb_out.exists()
        and rgba_out.exists()
        and rgb_out.stat().st_size == 256 * 256 * 3
        and rgba_out.stat().st_size == 256 * 256 * 4
    ):
        return rgb_out, rgba_out

    raw_path = RAW_DIR / f"{item_id}.img"
    if not raw_path.exists() or raw_path.stat().st_size < 1024:
        raw_path.write_bytes(fetch_with_retry(url, timeout=30))

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(raw_path),
            "-vf",
            "scale=256:256:flags=lanczos",
            "-map_metadata",
            "-1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            str(rgb_out),
        ],
        check=True,
    )
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(raw_path),
            "-vf",
            "scale=256:256:flags=lanczos",
            "-map_metadata",
            "-1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgba",
            str(rgba_out),
        ],
        check=True,
    )
    assert rgb_out.stat().st_size == 256 * 256 * 3
    assert rgba_out.stat().st_size == 256 * 256 * 4
    return rgb_out, rgba_out


def ensure_masterpieces_corpus() -> List[Dict[str, str]]:
    existing_by_id: Dict[str, Dict[str, str]] = {}
    if MANIFEST_PATH.exists():
        try:
            old = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
            for row in old.get("items", []):
                existing_by_id[row["id"]] = row
        except Exception:
            existing_by_id = {}

    items: List[Dict[str, str]] = []
    for spec in MASTERPIECE_SPECS:
        item_id = spec["id"]
        rgb_path = RGB_DIR / f"{item_id}.rgb24"
        rgba_path = RGBA_DIR / f"{item_id}.rgba8"
        cached = existing_by_id.get(item_id)
        if (
            rgb_path.exists()
            and rgba_path.exists()
            and rgb_path.stat().st_size == 256 * 256 * 3
            and rgba_path.stat().st_size == 256 * 256 * 4
        ):
            if cached:
                items.append(cached)
            else:
                items.append(
                    {
                        "id": item_id,
                        "title": spec["title"],
                        "artist": spec["artist"],
                        "year": spec["year"],
                        "movement": spec["movement"],
                        "commons_title": spec["file_title"],
                        "url": "https://commons.wikimedia.org/wiki/" + urllib.parse.quote(spec["file_title"]),
                        "orig_width": "cached",
                        "orig_height": "cached",
                    }
                )
            continue

        try:
            resolved = resolve_painting_url(spec)
        except Exception as exc:
            print(f"[warn] Resolve failed for {item_id} ({spec['title']}): {exc}", file=sys.stderr)
            continue
        if resolved is None:
            print(f"[warn] Could not resolve {item_id} ({spec['title']}), skipping.", file=sys.stderr)
            continue
        try:
            download_and_normalize(item_id, resolved["url"])
        except Exception as exc:
            print(f"[warn] Download/normalize failed for {item_id} ({spec['title']}): {exc}", file=sys.stderr)
            continue

        entry = {
            "id": item_id,
            "title": spec["title"],
            "artist": spec["artist"],
            "year": spec["year"],
            "movement": spec["movement"],
            "commons_title": resolved["commons_title"],
            "url": resolved["url"],
            "orig_width": resolved["orig_width"],
            "orig_height": resolved["orig_height"],
        }
        items.append(entry)
        print(f"[ok] {item_id}: {spec['title']} ({spec['artist']}, {spec['year']})")

        manifest = {
            "corpus": "world_masterpieces_256x256_normalized",
            "normalization": "256x256 lanczos raw rgb24/rgba8 metadata-stripped",
            "count": len(items),
            "items": items,
        }
        MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    manifest = {
        "corpus": "world_masterpieces_256x256_normalized",
        "normalization": "256x256 lanczos raw rgb24/rgba8 metadata-stripped",
        "count": len(items),
        "items": items,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return items


def mean_std(vals: Sequence[float]) -> Tuple[float, float]:
    n = len(vals)
    if n == 0:
        return 0.0, 0.0
    m = sum(vals) / n
    var = sum((v - m) ** 2 for v in vals) / n
    return m, math.sqrt(var)


def bloom_json_to_features(row: Dict[str, float]) -> Dict[str, float]:
    return {
        "bloom_edge_gini": float(row["edge_gini"]),
        "bloom_focus_ratio": float(row["focus_ratio"]),
        "bloom_grad_coherence": float(row["grad_coherence"]),
        "bloom_ortho_align": float(row["ortho_align"]),
        "bloom_thirds_align": float(row["thirds_align"]),
        "bloom_tonal_span": float(row["tonal_span"]),
        "bloom_zone_entropy": float(row["zone_entropy"]),
        "bloom_clip_ratio": float(row["clip_ratio"]),
        "bloom_fg_bg_contrast": float(row["fg_bg_lum_contrast"]),
        "bloom_mean_sat": float(row["mean_sat"]),
    }


def compare_two_groups(a: Sequence[float], b: Sequence[float]) -> Dict[str, float]:
    d = photo_study.cohen_d(a, b)
    raw_auc = photo_study.roc_auc(list(a) + list(b), [1] * len(a) + [0] * len(b))
    abs_auc = max(raw_auc, 1.0 - raw_auc)
    p = photo_study.perm_p_value(a, b, n_perm=2000)
    return {
        "cohen_d": round(d, 3),
        "raw_auc": round(raw_auc, 4),
        "abs_auc": round(abs_auc, 4),
        "perm_p": round(p, 4),
    }


def main() -> int:
    t0 = time.time()
    if not PHOTO_STUDY_JSON.exists():
        raise FileNotFoundError(f"Missing baseline study JSON: {PHOTO_STUDY_JSON}. Run `make study` first.")

    items = ensure_masterpieces_corpus()
    if len(items) < 15:
        raise RuntimeError(f"Expected at least 15 paintings, got {len(items)}")

    # 1. Extract BLOOM GPU metrics in one batch on Metal 3
    with tempfile.TemporaryDirectory(prefix="art_mp_") as td_str:
        td = pathlib.Path(td_str)
        batch_txt = td / "batch.txt"
        metal_json = td / "metal.json"
        batch_lines = [f"{it['id']} {RGBA_DIR / (it['id'] + '.rgba8')}" for it in items]
        batch_txt.write_text("\n".join(batch_lines) + "\n", encoding="utf-8")

        subprocess.run(
            [
                str(ART_METAL),
                "--shader",
                str(SHADER_PATH),
                "--batch",
                str(batch_txt),
                "--out-json",
                str(metal_json),
            ],
            check=True,
        )
        metal_data = json.loads(metal_json.read_text(encoding="utf-8"))

        bloom_by_id = {row["id"]: bloom_json_to_features(row) for row in metal_data["results"]}
        paintings: List[Dict[str, object]] = []
        for it in items:
            item_id = it["id"]
            info_feats = photo_study.run_single_info_and_cli(RGB_DIR / f"{item_id}.rgb24", td)
            rec: Dict[str, object] = dict(it)
            rec.update(info_feats)
            rec.update(bloom_by_id[item_id])
            paintings.append(rec)

    # 2. Load Documentary (n=30) & Web (n=30) baseline features + feature sets
    study = json.loads(PHOTO_STUDY_JSON.read_text(encoding="utf-8"))
    photos: List[Dict[str, object]] = study["photos"]
    award_photos = [p for p in photos if int(p["label"]) == 1]
    web_photos = [p for p in photos if int(p["label"]) == 0]

    info_top3_feats = study["ablation"]["INFO_top3"]["features"]
    bloom_top3_feats = study["ablation"]["BLOOM_top3"]["features"]
    fusion_top3_feats = study["ablation"]["FUSION_top3"]["features"]
    all_feats = list(photo_study.INFO_FEATURES) + list(photo_study.BLOOM_FEATURES)

    model_specs: Dict[str, List[str]] = {
        "INFO_top3": info_top3_feats,
        "BLOOM_top3": bloom_top3_feats,
        "FUSION_top3": fusion_top3_feats,
        "FUSION_all": all_feats,
    }

    train_y = [int(p["label"]) for p in photos]
    model_summary: Dict[str, Dict[str, float]] = {}

    for mname, feat_list in model_specs.items():
        train_x = [[float(p[f]) for f in feat_list] for p in photos]
        mp_x = [[float(mp[f]) for f in feat_list] for mp in paintings]
        # Score masterpieces zero-shot AND in-sample photos for distribution comparison
        mp_probs = photo_study.fit_predict_logistic(train_x, train_y, mp_x)
        train_probs = photo_study.fit_predict_logistic(train_x, train_y, train_x)

        score_key = f"score_{mname}"
        for mp, pr in zip(paintings, mp_probs):
            mp[score_key] = round(pr, 4)
        for p, pr in zip(photos, train_probs):
            p[score_key] = pr

        mp_scores = [float(mp[score_key]) for mp in paintings]
        aw_scores = [float(p[score_key]) for p in award_photos]
        wb_scores = [float(p[score_key]) for p in web_photos]

        mp_m, mp_s = mean_std(mp_scores)
        aw_m, aw_s = mean_std(aw_scores)
        wb_m, wb_s = mean_std(wb_scores)

        vs_aw = compare_two_groups(mp_scores, aw_scores)
        vs_wb = compare_two_groups(mp_scores, wb_scores)
        frac_award_like = sum(1 for s in mp_scores if s >= 0.5) / len(mp_scores)

        model_summary[mname] = {
            "mp_mean": round(mp_m, 4),
            "mp_std": round(mp_s, 4),
            "award_mean": round(aw_m, 4),
            "award_std": round(aw_s, 4),
            "web_mean": round(wb_m, 4),
            "web_std": round(wb_s, 4),
            "pct_classified_award": round(frac_award_like * 100.0, 2),
            "mp_vs_award_d": vs_aw["cohen_d"],
            "mp_vs_award_p": vs_aw["perm_p"],
            "mp_vs_award_auc": vs_aw["abs_auc"],
            "mp_vs_web_d": vs_wb["cohen_d"],
            "mp_vs_web_p": vs_wb["perm_p"],
            "mp_vs_web_auc": vs_wb["abs_auc"],
        }

    # 3. 3-way per-feature statistical comparison
    feature_3way: List[Dict[str, object]] = []
    for feat in all_feats:
        engine = "INFO" if feat.startswith("info_") else "BLOOM"
        mp_vals = [float(mp[feat]) for mp in paintings]
        aw_vals = [float(p[feat]) for p in award_photos]
        wb_vals = [float(p[feat]) for p in web_photos]

        mp_m, mp_s = mean_std(mp_vals)
        aw_m, aw_s = mean_std(aw_vals)
        wb_m, wb_s = mean_std(wb_vals)

        vs_aw = compare_two_groups(mp_vals, aw_vals)
        vs_wb = compare_two_groups(mp_vals, wb_vals)
        feature_3way.append(
            {
                "engine": engine,
                "feature": feat,
                "mp_mean": round(mp_m, 4),
                "mp_std": round(mp_s, 4),
                "award_mean": round(aw_m, 4),
                "award_std": round(aw_s, 4),
                "web_mean": round(wb_m, 4),
                "web_std": round(wb_s, 4),
                "mp_vs_award_d": vs_aw["cohen_d"],
                "mp_vs_award_auc": vs_aw["abs_auc"],
                "mp_vs_award_p": vs_aw["perm_p"],
                "mp_vs_web_d": vs_wb["cohen_d"],
                "mp_vs_web_auc": vs_wb["abs_auc"],
                "mp_vs_web_p": vs_wb["perm_p"],
            }
        )

    feature_3way.sort(
        key=lambda r: max(abs(float(r["mp_vs_award_d"])), abs(float(r["mp_vs_web_d"]))),
        reverse=True,
    )

    elapsed = round(time.time() - t0, 2)
    out = {
        "metal_device": metal_data.get("device", "Apple M1"),
        "metal_total_gpu_ms": round(float(metal_data.get("total_gpu_ms", 0.0)), 4),
        "elapsed_sec": elapsed,
        "sample_counts": {
            "masterpieces": len(paintings),
            "award_documentary": len(award_photos),
            "web_snapshots": len(web_photos),
        },
        "model_zero_shot": model_summary,
        "feature_3way": feature_3way,
        "paintings": paintings,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(
        f"\n=== ART World Masterpieces Verification (n={len(paintings)}, Metal={out['metal_device']}, gpu_ms={out['metal_total_gpu_ms']:.2f}, elapsed={elapsed:.2f}s) ==="
    )
    print("\n--- Zero-Shot Models (Trained on Award=1 vs Web=0, Applied to Paintings) ---")
    for mname, ms in model_summary.items():
        print(
            f"  {mname:12s} | MP={ms['mp_mean']:.3f}+/-{ms['mp_std']:.3f} (>=0.5: {ms['pct_classified_award']:5.1f}%)"
            f" | Award={ms['award_mean']:.3f} | Web={ms['web_mean']:.3f}"
            f" | vsAward d={ms['mp_vs_award_d']:+.3f} (p={ms['mp_vs_award_p']:.4f})"
            f" | vsWeb d={ms['mp_vs_web_d']:+.3f} (p={ms['mp_vs_web_p']:.4f})"
        )

    print("\n--- Top 10 Separating Features Across 3 Domains (Sorted by max |Cohen's d|) ---")
    for row in feature_3way[:10]:
        print(
            f"  [{row['engine']:5s}] {row['feature']:22s} | MP={row['mp_mean']:6.3f} | Award={row['award_mean']:6.3f} | Web={row['web_mean']:6.3f}"
            f" | MP-Aw d={row['mp_vs_award_d']:+.3f} (p={row['mp_vs_award_p']:.4f})"
            f" | MP-Wb d={row['mp_vs_web_d']:+.3f} (p={row['mp_vs_web_p']:.4f})"
        )

    print("\n--- Per-Painting Zero-Shot Scores ---")
    for mp in sorted(paintings, key=lambda r: float(r["score_FUSION_top3"]), reverse=True):
        print(
            f"  {mp['id']} | {str(mp['title']):30s} | {str(mp['artist']):22s}"
            f" | FUSION_top3={mp['score_FUSION_top3']:.3f}"
            f" | INFO_top3={mp['score_INFO_top3']:.3f}"
            f" | BLOOM_top3={mp['score_BLOOM_top3']:.3f}"
            f" | bpb32={mp['info_bpb_32']:.2f}"
            f" | fg_bg={mp['info_fg_bg_gap']:+.2f}"
            f" | ortho={mp['bloom_ortho_align']:.3f}"
            f" | span={mp['bloom_tonal_span']:.3f}"
            f" | sat={mp['bloom_mean_sat']:.3f}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
