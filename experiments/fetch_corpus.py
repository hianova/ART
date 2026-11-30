#!/usr/bin/env python3
"""Fetch 30 Award Documentary + 30 Ordinary Web Photos (strict <=1 photo/artist) and normalize to 256x256 raw RGB24/RGBA8."""

from __future__ import annotations

import hashlib
import json
import math
import pathlib
import re
import shutil
import subprocess
import tempfile
import time
import urllib.parse
import urllib.request
from typing import Dict, List

ROOT = pathlib.Path(__file__).resolve().parent.parent
CORPUS_DIR = ROOT / "build" / "corpus"
RGB_DIR = CORPUS_DIR / "rgb24"
RGBA_DIR = CORPUS_DIR / "rgba8"
CTRL_RGB_DIR = CORPUS_DIR / "ctrl_rgb24"
CTRL_RGBA_DIR = CORPUS_DIR / "ctrl_rgba8"
MANIFEST_PATH = ROOT / "docs" / "CORPUS_MANIFEST.json"

USER_AGENT = "ART-Documentary-Study/1.1 (https://localhost; academic-research)"

AWARD_CATS = [
    "Category:Pictures_of_the_Year/2023_(finalist)",
    "Category:Pictures_of_the_Year/2022_(finalist)",
    "Category:Pictures_of_the_Year/2021_(finalist)",
    "Category:Featured_pictures_of_people",
    "Category:Featured_pictures_of_buildings",
    "Category:Featured_pictures_of_landscapes",
]

WEB_CATS = [
    "Category:Taken_with_iPhone_13",
    "Category:Taken_with_iPhone_14",
    "Category:Taken_with_iPhone_12",
    "Category:Uploaded_with_Mobile/Android",
    "Category:Uploaded_with_Mobile/iOS",
    "Category:Photographs_taken_with_mobile_phones",
]

SKIP_TITLE_TOKENS = (
    "restored", "lccn", "lithograph", "engraving", "painting", "diagram",
    "map", "chart", "coat_of_arms", "logo", "poster", "stamp", "coin",
    "manuscript", "book", "page", "crop", "portrait_of_", "drawing",
    "caspar_david_friedrich", "friedrich", "galaxy", "hubble", "jwst",
    "nircam", "200x", "section.jpg", "microscop", "nebula",
)


def clean_artist(raw: str) -> str:
    txt = re.sub(r"<[^>]+>", " ", raw or "")
    txt = re.sub(r"\s+", " ", txt).strip().lower()
    return txt[:64] if txt else "unknown"


def wiki_get_json(params: Dict[str, str]) -> dict:
    qs = urllib.parse.urlencode(params)
    url = f"https://commons.wikimedia.org/w/api.php?{qs}"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


def collect_candidates(categories: List[str], max_per_cat: int = 8) -> List[Dict[str, str]]:
    seen_titles = set()
    seen_artists = set()
    seen_prefixes = set()
    candidates: List[Dict[str, str]] = []

    for cat in categories:
        try:
            data = wiki_get_json(
                {
                    "action": "query",
                    "generator": "categorymembers",
                    "gcmtitle": cat,
                    "gcmtype": "file",
                    "gcmlimit": "50",
                    "prop": "imageinfo",
                    "iiprop": "url|mime|size|extmetadata",
                    "iiurlwidth": "512",
                    "format": "json",
                }
            )
        except Exception as exc:
            print(f"WARN cat {cat}: {exc}")
            continue

        pages = data.get("query", {}).get("pages", {})
        cat_kept = 0
        # Sort by pageid instead of alphabetical filename so adjacent Flickr dumps don't clump
        for _, pg in sorted(pages.items(), key=lambda kv: int(kv[1].get("pageid", 0))):
            if cat_kept >= max_per_cat:
                break
            title = pg.get("title", "")
            if not title or title in seen_titles:
                continue
            low = title.lower().replace(" ", "_")
            if not (low.endswith(".jpg") or low.endswith(".jpeg")):
                continue
            if any(tok in low for tok in SKIP_TITLE_TOKENS):
                continue
            prefix = re.sub(r"[^a-z0-9]", "", low[5:])[:7]
            if prefix in seen_prefixes:
                continue

            iis = pg.get("imageinfo", [])
            if not iis:
                continue
            ii = iis[0]
            if ii.get("mime") != "image/jpeg":
                continue
            w = int(ii.get("width", 0))
            h = int(ii.get("height", 0))
            if w < 400 or h < 400:
                continue
            thumb_url = ii.get("thumburl") or ii.get("url")
            if not thumb_url:
                continue

            meta = ii.get("extmetadata", {})
            artist = clean_artist(meta.get("Artist", {}).get("value", ""))
            if artist != "unknown" and artist in seen_artists:
                continue
            lic = meta.get("LicenseShortName", {}).get("value", "CC/PD")
            desc_url = ii.get("descriptionurl", "")

            seen_titles.add(title)
            seen_prefixes.add(prefix)
            if artist != "unknown":
                seen_artists.add(artist)
            cat_kept += 1
            candidates.append(
                {
                    "title": title,
                    "category": cat,
                    "artist": artist,
                    "thumb_url": thumb_url,
                    "page_url": desc_url,
                    "license": str(lic)[:64],
                    "orig_w": w,
                    "orig_h": h,
                }
            )
    return candidates


def download_and_normalize(cand: Dict[str, str], item_id: str, label: int, tmpdir: pathlib.Path) -> Dict[str, object] | None:
    rgb_path = RGB_DIR / f"{item_id}.rgb24"
    rgba_path = RGBA_DIR / f"{item_id}.rgba8"
    if not (rgb_path.is_file() and rgba_path.is_file()):
        raw_jpg = tmpdir / f"{item_id}.jpg"
        try:
            req = urllib.request.Request(cand["thumb_url"], headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=20) as resp:
                raw_jpg.write_bytes(resp.read())
            vf = "scale=256:256:force_original_aspect_ratio=increase,crop=256:256"
            subprocess.run(
                ["ffmpeg", "-loglevel", "error", "-y", "-i", str(raw_jpg), "-vf", vf,
                 "-pix_fmt", "rgb24", "-f", "rawvideo", str(rgb_path)],
                check=True,
            )
            subprocess.run(
                ["ffmpeg", "-loglevel", "error", "-y", "-i", str(raw_jpg), "-vf", vf,
                 "-pix_fmt", "rgba", "-f", "rawvideo", str(rgba_path)],
                check=True,
            )
            time.sleep(0.12)
        except Exception as exc:
            print(f"WARN skip {cand['title']}: {exc}")
            rgb_path.unlink(missing_ok=True)
            rgba_path.unlink(missing_ok=True)
            return None

    rgb_bytes = rgb_path.read_bytes()
    rgba_bytes = rgba_path.read_bytes()
    if len(rgb_bytes) != 256 * 256 * 3 or len(rgba_bytes) != 256 * 256 * 4:
        return None
    return {
        "id": item_id,
        "label": label,
        "group": "award" if label == 1 else "web",
        "title": cand["title"],
        "category": cand["category"],
        "artist": cand["artist"],
        "page_url": cand["page_url"],
        "thumb_url": cand["thumb_url"],
        "license": cand["license"],
        "orig_w": cand["orig_w"],
        "orig_h": cand["orig_h"],
        "sha256_rgb24": hashlib.sha256(rgb_bytes).hexdigest(),
    }


def generate_synthetic_controls() -> List[Dict[str, object]]:
    CTRL_RGB_DIR.mkdir(parents=True, exist_ok=True)
    CTRL_RGBA_DIR.mkdir(parents=True, exist_ok=True)
    controls = []

    def save_ctrl(cid: str, title: str, rgb: bytearray) -> None:
        rgba = bytearray(256 * 256 * 4)
        for i in range(256 * 256):
            rgba[4 * i] = rgb[3 * i]
            rgba[4 * i + 1] = rgb[3 * i + 1]
            rgba[4 * i + 2] = rgb[3 * i + 2]
            rgba[4 * i + 3] = 255
        (CTRL_RGB_DIR / f"{cid}.rgb24").write_bytes(bytes(rgb))
        (CTRL_RGBA_DIR / f"{cid}.rgba8").write_bytes(bytes(rgba))
        controls.append({"id": cid, "group": "control", "title": title})

    # 1. White noise
    rgb = bytearray(256 * 256 * 3)
    rng = 0x9E3779B97F4A7C15
    for i in range(len(rgb)):
        rng ^= (rng >> 12) & ((1 << 64) - 1)
        rng ^= (rng << 25) & ((1 << 64) - 1)
        rng ^= (rng >> 27) & ((1 << 64) - 1)
        rgb[i] = ((rng * 0x2545F4914F6CDD1D) >> 56) & 0xFF
    save_ctrl("ctrl_white_noise", "Synthetic White Noise", rgb)

    # 2. Smooth flat gradient
    rgb = bytearray(256 * 256 * 3)
    for y in range(256):
        for x in range(256):
            v = (x + y) >> 1
            idx = (y * 256 + x) * 3
            rgb[idx] = v
            rgb[idx + 1] = v
            rgb[idx + 2] = v
    save_ctrl("ctrl_flat_gradient", "Synthetic Smooth Gradient", rgb)

    # 3. Periodic high-contrast grid/stripes (high edge clutter, low MDL)
    rgb = bytearray(256 * 256 * 3)
    for y in range(256):
        for x in range(256):
            v = 230 if ((x // 4 + y // 4) & 1) else 25
            idx = (y * 256 + x) * 3
            rgb[idx] = v
            rgb[idx + 1] = v
            rgb[idx + 2] = v
    save_ctrl("ctrl_periodic_stripes", "Synthetic Periodic Grid", rgb)

    # 4. Simulated Chiaroscuro Rule-of-Thirds subject with soft blurred background
    rgb = bytearray(256 * 256 * 3)
    for y in range(256):
        for x in range(256):
            dx = (x - 85) / 36.0
            dy = (y - 95) / 52.0
            r2 = dx * dx + dy * dy
            if r2 < 1.0:
                tex = int(125 + 95 * math.sin(x * 0.45) * math.cos(y * 0.45))
                v = max(10, min(245, tex))
            else:
                v = max(12, min(60, int(22 + 12 * math.cos(x * 0.02) + 8 * math.sin(y * 0.02))))
            idx = (y * 256 + x) * 3
            rgb[idx] = v
            rgb[idx + 1] = int(v * 0.96)
            rgb[idx + 2] = int(v * 0.90)
    save_ctrl("ctrl_synth_documentary", "Synthetic Chiaroscuro Thirds Subject", rgb)

    return controls


def main() -> None:
    RGB_DIR.mkdir(parents=True, exist_ok=True)
    RGBA_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Reuse verified v1.1 manifest if already cached cleanly
    if MANIFEST_PATH.is_file():
        existing = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        items = existing.get("photos", [])
        if (
            existing.get("artist_dedup", False)
            and len(items) == 60
            and all((RGB_DIR / f"{p['id']}.rgb24").is_file() and (RGBA_DIR / f"{p['id']}.rgba8").is_file() for p in items)
        ):
            controls = generate_synthetic_controls()
            print(f"CORPUS_CACHED_OK (photos=60 [30 award, 30 web, artist_dedup=True], controls={len(controls)})")
            return

    if CORPUS_DIR.exists():
        shutil.rmtree(CORPUS_DIR)
    RGB_DIR.mkdir(parents=True, exist_ok=True)
    RGBA_DIR.mkdir(parents=True, exist_ok=True)

    award_cands = collect_candidates(AWARD_CATS, max_per_cat=8)
    web_cands = collect_candidates(WEB_CATS, max_per_cat=8)
    print(f"Discovered artist-deduped candidates: award={len(award_cands)}, web={len(web_cands)}")

    photos: List[Dict[str, object]] = []
    with tempfile.TemporaryDirectory(prefix="art_dl_") as td:
        tmpdir = pathlib.Path(td)

        aw_count = 0
        for cand in award_cands:
            if aw_count >= 30:
                break
            item_id = f"award_{aw_count + 1:02d}"
            rec = download_and_normalize(cand, item_id, 1, tmpdir)
            if rec is not None:
                photos.append(rec)
                aw_count += 1

        wb_count = 0
        for cand in web_cands:
            if wb_count >= 30:
                break
            item_id = f"web_{wb_count + 1:02d}"
            rec = download_and_normalize(cand, item_id, 0, tmpdir)
            if rec is not None:
                photos.append(rec)
                wb_count += 1

    controls = generate_synthetic_controls()
    if sum(1 for p in photos if p["label"] == 1) != 30 or sum(1 for p in photos if p["label"] == 0) != 30:
        raise RuntimeError(f"Expected 30 award + 30 web photos, got {len(photos)}")

    manifest = {
        "normalized_resolution": "256x256",
        "metadata_stripped": True,
        "artist_dedup": True,
        "award_count": 30,
        "web_count": 30,
        "photos": photos,
        "controls": controls,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"CORPUS_READY_OK (photos=60 [30 award, 30 web, artist_dedup=True], controls={len(controls)}) -> {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
