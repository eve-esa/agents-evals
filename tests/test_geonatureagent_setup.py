"""GeoNatureAgent setup: no network; downloads are faked."""

from __future__ import annotations

import argparse
import hashlib
import zipfile

import pytest

from agentic_evals.tasks.geonatureagent import setup


def test_skip_data_downloads_nothing(monkeypatch, capsys):
    def boom(*a, **k):
        raise AssertionError("network used")

    monkeypatch.setattr(setup.httpx, "get", boom)
    monkeypatch.setattr(setup.httpx, "stream", boom)
    setup.install(argparse.Namespace(skip_data=True))
    assert "skipped" in capsys.readouterr().out


def test_admin_zip_skips_the_empty_provinces_file(tmp_path):
    archive = tmp_path / "admin.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("municipalities/30.geojson", '{"type": "FeatureCollection", "features": []}')
        z.writestr("spain_admin_index.json", "[]")
        z.writestr("spain_provinces.geojson", "")
    root = tmp_path / "data"
    root.mkdir()
    written = setup.unpack_admin_boundaries(archive, root)
    assert sorted(written) == ["municipalities/30.geojson", "spain_admin_index.json"]
    assert not (root / "spain_provinces.geojson").exists()


def test_admin_zip_cannot_write_outside_the_data_dir(tmp_path):
    archive = tmp_path / "evil.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("../escape.json", "{}")
    root = tmp_path / "data"
    root.mkdir()
    with pytest.raises(SystemExit):
        setup.unpack_admin_boundaries(archive, root)


class _FakeStream:
    def __init__(self, body: bytes):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def raise_for_status(self):
        return None

    def iter_bytes(self, size):
        yield self.body


def test_download_checks_the_digest(monkeypatch, tmp_path):
    body = b"raster bytes"
    monkeypatch.setattr(setup.httpx, "stream", lambda *a, **k: _FakeStream(body))
    dest = tmp_path / "cogs" / "co2_spain.tif"
    setup._download("https://example.invalid/f", dest, "md5", hashlib.md5(body).hexdigest())
    assert dest.read_bytes() == body
    with pytest.raises(SystemExit):
        setup._download("https://example.invalid/f", tmp_path / "other.tif", "md5", "0" * 32)
    assert not (tmp_path / "other.tif").exists()


def test_zenodo_file_listing(monkeypatch):
    class Response:
        def raise_for_status(self):
            return None

        def json(self):
            return {"files": [{"key": "co2_spain.tif", "checksum": "md5:fcc3b164e0c1c03b3dad07c45a549979",
                               "links": {"self": "https://zenodo.org/api/records/20454498/files/co2_spain.tif/content"}}]}

    monkeypatch.setattr(setup.httpx, "get", lambda *a, **k: Response())
    files = setup.zenodo_files("20454498")
    assert files["co2_spain.tif"]["md5"] == "fcc3b164e0c1c03b3dad07c45a549979"
