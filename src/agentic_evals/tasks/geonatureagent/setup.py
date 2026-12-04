"""Download the GeoNatureAgent data the vendored tools read.

Tools, prompt and cases are already in this package. This module fetches,
into ``GEONATUREAGENT_DATA``:

- ``cogs/co2_spain.tif`` and ``cogs/gully_europe.tif`` (537 MB) from the Zenodo
  record pinned in ``upstream.lock.toml``, checked against the record's MD5s;
- ``admin_boundaries.zip`` from the same record, unpacked there (admin index,
  CCAA and per-province municipality GeoJSON, Portuguese districts). The zip's
  ``spain_provinces.geojson`` was empty in record 20454498 (v1.1.0) and is
  fixed from v1.2.0 on, byte-identical to the vendored copy under
  ``vendor/data``, which the tools read;
- ``murcia_zonal_stats.parquet`` (``query_erosion_stats``), which upstream
  bundles in the repo rather than on Zenodo, from the pinned GitHub revision,
  checked against its SHA-256.

Layout matches what upstream's ``scripts/download_data.sh`` and DATA_README
give ``api/data/``.
"""

from __future__ import annotations

import hashlib
import tomllib
import zipfile
from pathlib import Path

import httpx

from agentic_evals.paths import GEONATUREAGENT_DATA, UPSTREAM_LOCK

ZENODO_API = "https://zenodo.org/api/records/{record}"
# file key on Zenodo -> path under GEONATUREAGENT_DATA
ZENODO_FILES = {
    "co2_spain.tif": "cogs/co2_spain.tif",
    "gully_europe.tif": "cogs/gully_europe.tif",
    "admin_boundaries.zip": "admin_boundaries.zip",
}
PARQUET_URL = (
    "https://raw.githubusercontent.com/gabrielireland/GeoNatureAgent_Benchmark/{rev}/api/data/murcia_zonal_stats.parquet"
)
PARQUET_SHA256 = "d3d264ada8f9ab914d7450a1afbc793f26fdac9a2c24fc3fcd122dd3b26bdc9f"
# The package ships this file (vendor/data); it was empty in v1.1.0's zip.
SKIP_FROM_ZIP = {"spain_provinces.geojson"}


def _digest(path: Path, algorithm: str) -> str:
    h = hashlib.new(algorithm)
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, dest: Path, algorithm: str, expected: str) -> None:
    if dest.exists() and _digest(dest, algorithm) == expected:
        print(f"{dest} already present ({algorithm} ok)", flush=True)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    print(f"Downloading {url} -> {dest}", flush=True)
    with httpx.stream("GET", url, follow_redirects=True, timeout=httpx.Timeout(60.0, read=300.0)) as r:
        r.raise_for_status()
        with part.open("wb") as f:
            for chunk in r.iter_bytes(1 << 20):
                f.write(chunk)
    got = _digest(part, algorithm)
    if got != expected:
        part.unlink()
        raise SystemExit(f"{url}: {algorithm} {got} does not match {expected}")
    part.replace(dest)


def zenodo_files(record: str) -> dict[str, dict[str, str]]:
    """``{key: {"url": ..., "md5": ...}}`` for the files of a Zenodo record."""
    r = httpx.get(ZENODO_API.format(record=record), follow_redirects=True, timeout=60)
    r.raise_for_status()
    out = {}
    for f in r.json()["files"]:
        algorithm, _, value = f["checksum"].partition(":")
        if algorithm != "md5":
            raise SystemExit(f"unexpected checksum {f['checksum']!r} for {f['key']}")
        out[f["key"]] = {"url": f["links"]["self"], "md5": value}
    return out


def unpack_admin_boundaries(archive_path: Path, root: Path) -> list[str]:
    """Unpack the admin zip into ``root``, skipping ``SKIP_FROM_ZIP``."""
    written = []
    with zipfile.ZipFile(archive_path) as archive:
        for info in archive.infolist():
            name = info.filename
            if info.is_dir() or Path(name).name in SKIP_FROM_ZIP:
                continue
            target = (root / name).resolve()
            if root.resolve() not in target.parents:
                raise SystemExit(f"refusing to unpack {name!r} outside {root}")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(info))
            written.append(name)
    return written


def install(args) -> None:
    if args.skip_data:
        print("GeoNatureAgent data skipped (--skip-data). Tools, prompt and cases are already in the package.", flush=True)
        return
    spec = tomllib.loads(UPSTREAM_LOCK.read_text())["geonatureagent"]
    files = zenodo_files(spec["zenodo_record"])
    missing = set(ZENODO_FILES) - set(files)
    if missing:
        raise SystemExit(f"Zenodo record {spec['zenodo_record']} has no {sorted(missing)}")
    GEONATUREAGENT_DATA.mkdir(parents=True, exist_ok=True)
    for key, rel in ZENODO_FILES.items():
        _download(files[key]["url"], GEONATUREAGENT_DATA / rel, "md5", files[key]["md5"])
    written = unpack_admin_boundaries(GEONATUREAGENT_DATA / "admin_boundaries.zip", GEONATUREAGENT_DATA)
    print(f"Unpacked {len(written)} admin boundary files into {GEONATUREAGENT_DATA}", flush=True)
    _download(
        PARQUET_URL.format(rev=spec["rev"]),
        GEONATUREAGENT_DATA / "murcia_zonal_stats.parquet",
        "sha256",
        PARQUET_SHA256,
    )
    print(f"GeoNatureAgent data ready in {GEONATUREAGENT_DATA}", flush=True)
