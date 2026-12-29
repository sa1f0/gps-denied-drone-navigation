"""Build a reproducible, attribution-preserving Amman cross-view dataset.

Sources:
* Wikimedia Commons for openly licensed campus/park reference photographs.
* Esri World Imagery export tiles for overhead reference images (with attribution).

The script intentionally writes a manifest containing the source URL, license,
coordinates, and SHA-256 for every downloaded file. It does not scrape
copyrighted search-result pages or bypass access controls.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from PIL import Image


SITES = [
    {"id": "htu", "name": "Al Hussein Technical University", "lat": 31.8337, "lon": 35.8957,
     "queries": ["Al Hussein Technical University", "HTU Jordan"]},
    {"id": "khbp", "name": "King Hussein Business Park", "lat": 31.8355, "lon": 35.8446,
     "queries": ["King Hussein Business Park", "King Hussein Business Park Jordan"]},
    {"id": "ju", "name": "University of Jordan", "lat": 32.0159, "lon": 35.8716,
     "queries": ["University of Jordan Amman", "University of Jordan campus"]},
    {"id": "gju", "name": "German Jordanian University", "lat": 31.7785, "lon": 35.8580,
     "queries": ["German Jordanian University", "GJU Jordan"]},
    {"id": "psut", "name": "Princess Sumaya University for Technology", "lat": 32.0170, "lon": 35.8718,
     "queries": ["Princess Sumaya University for Technology", "PSUT Jordan"]},
]

COMMONS_API = "https://commons.wikimedia.org/w/api.php"
ESRI_EXPORT = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/export"


def get_json(url: str) -> dict:
    req = Request(url, headers={"User-Agent": "amman-geolocalization-dataset/1.0"})
    with urlopen(req, timeout=45) as response:
        return json.load(response)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download(url: str, destination: Path) -> None:
    req = Request(url, headers={"User-Agent": "amman-geolocalization-dataset/1.0"})
    with urlopen(req, timeout=90) as response, destination.open("wb") as output:
        output.write(response.read())
    with Image.open(destination) as image:
        image.verify()


def commons_images(query: str, limit: int) -> list[dict]:
    params = {
        "action": "query", "generator": "search", "gsrsearch": query,
        "gsrnamespace": "6", "gsrlimit": limit, "prop": "imageinfo",
        "iiprop": "url|extmetadata", "iiurlwidth": 1600, "format": "json",
    }
    data = get_json(COMMONS_API + "?" + urlencode(params))
    results = []
    for page in data.get("query", {}).get("pages", {}).values():
        info = page.get("imageinfo", [{}])[0]
        metadata = info.get("extmetadata", {})
        results.append({
            "title": page.get("title", ""),
            "url": info.get("thumburl") or info.get("url"),
            "source_url": "https://commons.wikimedia.org/wiki/" + page.get("title", "").replace(" ", "_"),
            "license": (metadata.get("LicenseShortName") or {}).get("value", "unknown"),
            "artist": (metadata.get("Artist") or {}).get("value", "unknown"),
        })
    return results


def satellite_url(site: dict, width: int = 1024, height: int = 1024) -> str:
    delta = 0.0035
    params = {
        "bbox": f"{site['lon'] - delta},{site['lat'] - delta},{site['lon'] + delta},{site['lat'] + delta}",
        "bboxSR": 4326, "size": f"{width},{height}", "imageSR": 4326,
        "format": "jpg", "f": "image",
    }
    return ESRI_EXPORT + "?" + urlencode(params)


def build(output: Path, images_per_site: int) -> int:
    records = []
    for site in SITES:
        site_dir = output / site["id"]
        reference_dir = site_dir / "reference"
        overhead_dir = site_dir / "overhead"
        reference_dir.mkdir(parents=True, exist_ok=True)
        overhead_dir.mkdir(parents=True, exist_ok=True)

        overhead_path = overhead_dir / "esri_world_imagery.jpg"
        if not overhead_path.exists():
            download(satellite_url(site), overhead_path)
        records.append({
            "id": f"{site['id']}_overhead", "site_id": site["id"],
            "site_name": site["name"], "modality": "satellite",
            "path": str(overhead_path.relative_to(output)), "latitude": site["lat"],
            "longitude": site["lon"], "source_url": satellite_url(site),
            "license": "Esri World Imagery; see https://www.arcgis.com/home/item.html?id=10df2279f9684e4a9f6a7f08f6f7f9f8",
            "sha256": sha256(overhead_path),
        })

        seen = set()
        candidates = []
        for query in site["queries"]:
            for item in commons_images(query, images_per_site):
                key = item["source_url"]
                if key not in seen:
                    seen.add(key)
                    candidates.append(item)
        for index, item in enumerate(candidates[:images_per_site]):
            safe = re.sub(r"[^A-Za-z0-9_-]+", "_", item["title"])[:70] or f"image_{index}"
            path = reference_dir / f"{index:03d}_{safe}.jpg"
            try:
                if not path.exists():
                    download(item["url"], path)
            except Exception as exc:
                print(f"Skipping {item['title']}: {exc}", file=sys.stderr)
                continue
            records.append({
                "id": f"{site['id']}_reference_{index:03d}", "site_id": site["id"],
                "site_name": site["name"], "modality": "ground_reference",
                "title": item["title"],
                "path": str(path.relative_to(output)), "latitude": site["lat"],
                "longitude": site["lon"], "source_url": item["source_url"],
                "license": item["license"], "artist": item["artist"],
                "sha256": sha256(path),
            })

    manifest = output / "manifest.json"
    manifest.write_text(json.dumps({
        "dataset": "amman-campus-cross-view", "version": 1,
        "notes": "Ground references are not UAV queries; collect licensed UAV imagery separately before claiming geolocation accuracy.",
        "sites": SITES, "records": records,
    }, indent=2), encoding="utf-8")
    print(f"Wrote {len(records)} records to {manifest}")
    return len(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("data/amman"))
    parser.add_argument("--images-per-site", type=int, default=10)
    args = parser.parse_args()
    raise SystemExit(0 if build(args.output, max(1, args.images_per_site)) else 1)
