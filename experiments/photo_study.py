#!/usr/bin/env python3
"""ART Empirical Documentary Photography Study: INFO (Algorithmic MDL) vs BLOOM (Metal 3 GPU Spatial-Optical)."""

from __future__ import annotations

import json
import math
import os
import pathlib
import random
import subprocess
import tempfile
import time
from typing import Dict, List, Sequence, Tuple

ROOT = pathlib.Path(__file__).resolve().parent.parent
DOCS_ROOT = ROOT.parent
INFO_BIN = pathlib.Path(os.environ.get("INFO_BIN", str(DOCS_ROOT / "INFO" / "build" / "info")))
ART_CLI = ROOT / "build" / "art_cli"
ART_METAL = ROOT / "build" / "art_metal_vision"
MANIFEST_PATH = ROOT / "docs" / "CORPUS_MANIFEST.json"
CORPUS_DIR = ROOT / "build" / "corpus"
OUT_JSON = ROOT / "build" / "art_study_results.json"

INFO_FEATURES = [
    "info_bpb_32",
    "info_bpb_64",
    "info_bpb_128",
    "info_bpb_256",
    "info_scale_gap",
    "info_fg_bpb",
    "info_bg_bpb",
    "info_fg_bg_gap",
    "info_ncd_fg_bg",
    "info_ncd_scale",
    "info_causal_gap",
]

BLOOM_FEATURES = [
    "bloom_edge_gini",
    "bloom_focus_ratio",
    "bloom_grad_coherence",
    "bloom_ortho_align",
    "bloom_thirds_align",
    "bloom_tonal_span",
    "bloom_zone_entropy",
    "bloom_clip_ratio",
    "bloom_fg_bg_contrast",
    "bloom_mean_sat",
]


def info_eval_bpb(bin_path: pathlib.Path, out_json: pathlib.Path) -> float:
    subprocess.run(
        [str(INFO_BIN), "eval-bpb", str(bin_path), "--out-json", str(out_json)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    d = json.loads(out_json.read_text(encoding="utf-8"))
    orig = max(1, int(d["orig_bytes"]))
    bits = float(d["total_bits_q12"]) / 4096.0
    return bits / float(orig)


def info_ncd(a_path: pathlib.Path, b_path: pathlib.Path, out_json: pathlib.Path) -> float:
    subprocess.run(
        [str(INFO_BIN), "ncd", str(a_path), str(b_path), "--out-json", str(out_json)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    d = json.loads(out_json.read_text(encoding="utf-8"))
    la = float(d["la_bits_q12"])
    lb = float(d["lb_bits_q12"])
    lb_a = float(d["lb_given_a_bits_q12"])
    la_b = float(d["la_given_b_bits_q12"])
    denom = max(1.0, max(la, lb))
    return max(0.0, max(lb_a, la_b) / denom)


def info_causal_mdl(x_path: pathlib.Path, y_path: pathlib.Path, out_json: pathlib.Path) -> float:
    proc = subprocess.run(
        [str(INFO_BIN), "causal-mdl", str(x_path), str(y_path), "--out-json", str(out_json)],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if proc.returncode != 0 or not out_json.is_file():
        return 0.0
    d = json.loads(out_json.read_text(encoding="utf-8"))
    fwd = float(d["fwd_xy_bytes"])
    rev = float(d["rev_yx_bytes"])
    pairs = max(1.0, float(d["pairs"]))
    return (rev - fwd) / pairs


def run_single_info_and_cli(rgb_path: pathlib.Path, tmpdir: pathlib.Path) -> Dict[str, float]:
    sdir = tmpdir / "streams"
    sdir.mkdir(parents=True, exist_ok=True)
    cli_json = tmpdir / "cli.json"
    subprocess.run([str(ART_CLI), "extract", str(rgb_path), str(sdir), str(cli_json)], check=True)
    ring0 = json.loads(cli_json.read_text(encoding="utf-8"))

    b32 = info_eval_bpb(sdir / "hilbert_y32.bin", tmpdir / "y32.json")
    b64 = info_eval_bpb(sdir / "hilbert_y64.bin", tmpdir / "y64.json")
    b128 = info_eval_bpb(sdir / "hilbert_y128.bin", tmpdir / "y128.json")
    b256 = info_eval_bpb(sdir / "hilbert_y256.bin", tmpdir / "y256.json")
    bfg = info_eval_bpb(sdir / "hilbert_fg.bin", tmpdir / "fg.json")
    bbg = info_eval_bpb(sdir / "hilbert_bg.bin", tmpdir / "bg.json")
    ncd_fg_bg = info_ncd(sdir / "hilbert_fg.bin", sdir / "hilbert_bg.bin", tmpdir / "ncd_fgbg.json")
    ncd_scale = info_ncd(sdir / "hilbert_y32.bin", sdir / "hilbert_y256.bin", tmpdir / "ncd_sc.json")
    causal_gap = info_causal_mdl(sdir / "hilbert_y_sub.bin", sdir / "hilbert_c_sub.bin", tmpdir / "causal.json")

    return {
        "info_bpb_32": b32,
        "info_bpb_64": b64,
        "info_bpb_128": b128,
        "info_bpb_256": b256,
        "info_scale_gap": b256 - b32,
        "info_fg_bpb": bfg,
        "info_bg_bpb": bbg,
        "info_fg_bg_gap": bfg - bbg,
        "info_ncd_fg_bg": ncd_fg_bg,
        "info_ncd_scale": ncd_scale,
        "info_causal_gap": causal_gap,
        "ring0_edge_gini": float(ring0["edge_gini_q16"]) / 65536.0,
        "ring0_focus_ratio": float(ring0["focus_ratio_q16"]) / 65536.0,
    }


def roc_auc(scores: Sequence[float], labels: Sequence[int]) -> float:
    pairs = sorted(zip(scores, labels), key=lambda kv: kv[0])
    n_pos = sum(1 for y in labels if y == 1)
    n_neg = sum(1 for y in labels if y == 0)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    rank_sum = 0.0
    i = 0
    n = len(pairs)
    while i < n:
        j = i + 1
        while j < n and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        for k in range(i, j):
            if pairs[k][1] == 1:
                rank_sum += avg_rank
        i = j
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)


def cohen_d(pos: Sequence[float], neg: Sequence[float]) -> float:
    mp = sum(pos) / len(pos)
    mn = sum(neg) / len(neg)
    vp = sum((x - mp) ** 2 for x in pos) / max(1, len(pos) - 1)
    vn = sum((x - mn) ** 2 for x in neg) / max(1, len(neg) - 1)
    pooled = math.sqrt(((len(pos) - 1) * vp + (len(neg) - 1) * vn) / max(1, len(pos) + len(neg) - 2))
    return (mp - mn) / pooled if pooled > 1e-12 else 0.0


def perm_p_value(pos: Sequence[float], neg: Sequence[float], n_perm: int = 2000) -> float:
    rng = random.Random(20261201)
    obs = abs((sum(pos) / len(pos)) - (sum(neg) / len(neg)))
    combined = list(pos) + list(neg)
    np = len(pos)
    exceed = 0
    for _ in range(n_perm):
        rng.shuffle(combined)
        d = abs((sum(combined[:np]) / np) - (sum(combined[np:]) / len(neg)))
        if d >= obs - 1e-12:
            exceed += 1
    return (exceed + 1.0) / float(n_perm + 1)


def fit_predict_logistic(
    train_x: List[List[float]],
    train_y: List[int],
    test_x: List[List[float]],
    l2: float = 1.5,
    steps: int = 280,
    lr: float = 0.12,
) -> List[float]:
    n = len(train_x)
    d = len(train_x[0])
    means = [sum(row[j] for row in train_x) / n for j in range(d)]
    stds = [
        max(1e-6, math.sqrt(sum((row[j] - means[j]) ** 2 for row in train_x) / n))
        for j in range(d)
    ]
    tx = [[(row[j] - means[j]) / stds[j] for j in range(d)] for row in train_x]
    vx = [[(row[j] - means[j]) / stds[j] for j in range(d)] for row in test_x]

    w = [0.0] * d
    b = 0.0
    for _ in range(steps):
        gw = [0.0] * d
        gb = 0.0
        for row, y in zip(tx, train_y):
            z = max(-20.0, min(20.0, b + sum(wj * xj for wj, xj in zip(w, row))))
            p = 1.0 / (1.0 + math.exp(-z))
            err = p - float(y)
            gb += err
            for j in range(d):
                gw[j] += err * row[j]
        for j in range(d):
            w[j] -= lr * (gw[j] / n + (l2 / n) * w[j])
        b -= lr * (gb / n)

    probs = []
    for row in vx:
        z = max(-20.0, min(20.0, b + sum(wj * xj for wj, xj in zip(w, row))))
        probs.append(1.0 / (1.0 + math.exp(-z)))
    return probs


def eval_loocv_and_5fold(records: List[Dict[str, object]], feat_names: List[str]) -> Dict[str, object]:
    X = [[float(r[f]) for f in feat_names] for r in records]
    Y = [int(r["label"]) for r in records]
    n = len(records)

    # LOOCV
    loo_probs = [0.0] * n
    for i in range(n):
        tr_x = [X[k] for k in range(n) if k != i]
        tr_y = [Y[k] for k in range(n) if k != i]
        loo_probs[i] = fit_predict_logistic(tr_x, tr_y, [X[i]])[0]
    loo_acc = sum(1 for p, y in zip(loo_probs, Y) if (1 if p >= 0.5 else 0) == y) / float(n)
    loo_auc = roc_auc(loo_probs, Y)

    # Stratified 5-Fold CV
    pos_idx = [i for i, y in enumerate(Y) if y == 1]
    neg_idx = [i for i, y in enumerate(Y) if y == 0]
    rng = random.Random(20261201)
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)
    folds: List[List[int]] = [[] for _ in range(5)]
    for idx, i in enumerate(pos_idx):
        folds[idx % 5].append(i)
    for idx, i in enumerate(neg_idx):
        folds[idx % 5].append(i)

    kf_probs = [0.0] * n
    for f_i in range(5):
        test_set = set(folds[f_i])
        tr_x = [X[k] for k in range(n) if k not in test_set]
        tr_y = [Y[k] for k in range(n) if k not in test_set]
        te_idx = folds[f_i]
        preds = fit_predict_logistic(tr_x, tr_y, [X[k] for k in te_idx])
        for k, pr in zip(te_idx, preds):
            kf_probs[k] = pr
    kf_acc = sum(1 for p, y in zip(kf_probs, Y) if (1 if p >= 0.5 else 0) == y) / float(n)
    kf_auc = roc_auc(kf_probs, Y)

    return {
        "features": feat_names,
        "loocv_acc": round(loo_acc, 4),
        "loocv_auc": round(loo_auc, 4),
        "cv5_acc": round(kf_acc, 4),
        "cv5_auc": round(kf_auc, 4),
        "loocv_probs": [round(p, 4) for p in loo_probs],
    }


def main() -> None:
    if not MANIFEST_PATH.is_file():
        raise SystemExit(f"Missing {MANIFEST_PATH}; run fetch_corpus.py first")
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    photos = manifest["photos"]
    controls = manifest["controls"]

    t0 = time.time()
    all_items = []
    for p in photos:
        all_items.append(
            {
                "id": p["id"],
                "label": int(p["label"]),
                "group": p["group"],
                "title": p["title"],
                "category": p["category"],
                "rgb": CORPUS_DIR / "rgb24" / f"{p['id']}.rgb24",
                "rgba": CORPUS_DIR / "rgba8" / f"{p['id']}.rgba8",
            }
        )
    ctrl_items = []
    for c in controls:
        ctrl_items.append(
            {
                "id": c["id"],
                "label": -1,
                "group": "control",
                "title": c["title"],
                "category": "synthetic",
                "rgb": CORPUS_DIR / "ctrl_rgb24" / f"{c['id']}.rgb24",
                "rgba": CORPUS_DIR / "ctrl_rgba8" / f"{c['id']}.rgba8",
            }
        )

    combined = all_items + ctrl_items
    with tempfile.TemporaryDirectory(prefix="art_study_") as td:
        tmpdir = pathlib.Path(td)

        # 1. Batch Metal 3 BLOOM GPU extraction across all 64 images
        manifest_txt = tmpdir / "metal_batch.txt"
        manifest_txt.write_text(
            "\n".join(f"{it['id']} {it['rgba']}" for it in combined) + "\n", encoding="utf-8"
        )
        metal_json = tmpdir / "metal_out.json"
        subprocess.run(
            [
                str(ART_METAL),
                "--shader",
                str(ROOT / "shaders" / "art_vision.metal"),
                "--batch",
                str(manifest_txt),
                "--out-json",
                str(metal_json),
            ],
            check=True,
        )
        metal_data = json.loads(metal_json.read_text(encoding="utf-8"))
        metal_by_id = {row["id"]: row for row in metal_data["results"]}

        # 2. INFO Algorithmic MDL + Ring-0 Hilbert extraction per image
        records: List[Dict[str, object]] = []
        ctrl_records: List[Dict[str, object]] = []
        for it in combined:
            info_feats = run_single_info_and_cli(it["rgb"], tmpdir)
            m = metal_by_id[it["id"]]
            row: Dict[str, object] = {
                "id": it["id"],
                "label": it["label"],
                "group": it["group"],
                "title": it["title"],
                "category": it["category"],
                **info_feats,
                "bloom_edge_gini": float(m["edge_gini"]),
                "bloom_focus_ratio": float(m["focus_ratio"]),
                "bloom_grad_coherence": float(m["grad_coherence"]),
                "bloom_ortho_align": float(m["ortho_align"]),
                "bloom_thirds_align": float(m["thirds_align"]),
                "bloom_tonal_span": float(m["tonal_span"]),
                "bloom_zone_entropy": float(m["zone_entropy"]),
                "bloom_clip_ratio": float(m["clip_ratio"]),
                "bloom_fg_bg_contrast": float(m["fg_bg_lum_contrast"]),
                "bloom_mean_sat": float(m["mean_sat"]),
                "bloom_gpu_ms": float(m["gpu_ms"]),
            }
            if it["label"] >= 0:
                records.append(row)
            else:
                ctrl_records.append(row)

    # 3. Single-feature statistical table (Award n=30 vs Web n=30)
    awards = [r for r in records if r["label"] == 1]
    webs = [r for r in records if r["label"] == 0]
    labels = [int(r["label"]) for r in records]

    feature_stats = []
    for engine, feats in (("INFO", INFO_FEATURES), ("BLOOM", BLOOM_FEATURES)):
        for f in feats:
            av = [float(r[f]) for r in awards]
            wv = [float(r[f]) for r in webs]
            all_v = [float(r[f]) for r in records]
            d_val = cohen_d(av, wv)
            auc_dir = roc_auc(all_v, labels)
            auc_best = max(auc_dir, 1.0 - auc_dir)
            p_val = perm_p_value(av, wv, n_perm=2000)
            feature_stats.append(
                {
                    "engine": engine,
                    "feature": f,
                    "award_mean": round(sum(av) / len(av), 4),
                    "award_std": round(math.sqrt(sum((x - sum(av) / len(av)) ** 2 for x in av) / len(av)), 4),
                    "web_mean": round(sum(wv) / len(wv), 4),
                    "web_std": round(math.sqrt(sum((x - sum(wv) / len(wv)) ** 2 for x in wv) / len(wv)), 4),
                    "cohen_d": round(d_val, 3),
                    "abs_auc": round(auc_best, 4),
                    "direction": "Award > Web" if d_val >= 0 else "Web > Award",
                    "perm_p": round(p_val, 4),
                }
            )
    feature_stats.sort(key=lambda r: abs(r["cohen_d"]), reverse=True)

    # Top-3 strongest features per engine (parsimonious CV check)
    top3_info = [s["feature"] for s in feature_stats if s["engine"] == "INFO"][:3]
    top3_bloom = [s["feature"] for s in feature_stats if s["engine"] == "BLOOM"][:3]

    ablation = {
        "INFO_all": eval_loocv_and_5fold(records, INFO_FEATURES),
        "BLOOM_all": eval_loocv_and_5fold(records, BLOOM_FEATURES),
        "FUSION_all": eval_loocv_and_5fold(records, INFO_FEATURES + BLOOM_FEATURES),
        "INFO_top3": eval_loocv_and_5fold(records, top3_info),
        "BLOOM_top3": eval_loocv_and_5fold(records, top3_bloom),
        "FUSION_top3": eval_loocv_and_5fold(records, top3_info + top3_bloom),
    }

    # Attach LOOCV fusion score to each photo to surface top examples and cross-over cases
    fusion_probs = ablation["FUSION_all"]["loocv_probs"]
    for rec, pr in zip(records, fusion_probs):
        rec["loocv_fusion_prob"] = pr

    elapsed = round(time.time() - t0, 2)
    out_obj = {
        "metal_device": metal_data.get("device", "Apple GPU"),
        "metal_total_gpu_ms": metal_data.get("total_gpu_ms", 0.0),
        "elapsed_sec": elapsed,
        "sample_counts": {"award": len(awards), "web": len(webs), "controls": len(ctrl_records)},
        "feature_stats": feature_stats,
        "ablation": ablation,
        "photos": records,
        "controls": ctrl_records,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out_obj, indent=2) + "\n", encoding="utf-8")

    print(f"\n=== ART Empirical Study (n={len(records)} metadata-stripped 256x256 photos, Metal GPU={out_obj['metal_total_gpu_ms']:.2f}ms total, {elapsed}s) ===")
    print(f"{'Model':<16} {'#Feat':>5} {'LOOCV Acc':>10} {'LOOCV AUC':>10} {'5-Fold Acc':>11} {'5-Fold AUC':>11}")
    print("-" * 70)
    for k, v in ablation.items():
        print(
            f"{k:<16} {len(v['features']):>5} {v['loocv_acc']*100:>9.1f}% {v['loocv_auc']:>10.4f} "
            f"{v['cv5_acc']*100:>10.1f}% {v['cv5_auc']:>11.4f}"
        )

    print("\nTop Statistical Separators (Cohen's d & 2000-shuffle permutation p):")
    print(f"{'Engine':<7} {'Feature':<22} {'Award':>14} {'Web':>14} {'d':>7} {'AUC':>7} {'p':>7}  Dir")
    print("-" * 92)
    for s in feature_stats[:12]:
        print(
            f"{s['engine']:<7} {s['feature']:<22} "
            f"{s['award_mean']:>6.3f}±{s['award_std']:<5.3f} "
            f"{s['web_mean']:>6.3f}±{s['web_std']:<5.3f} "
            f"{s['cohen_d']:>+7.3f} {s['abs_auc']:>7.4f} {s['perm_p']:>7.4f}  {s['direction']}"
        )


if __name__ == "__main__":
    main()
