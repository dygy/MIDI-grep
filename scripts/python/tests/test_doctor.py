"""doctor.py: a broken environment is named (and repaired) before a batch, never discovered by failing every track.

Regression (2026-11-08): the venv, ~/.cache/puppeteer and bin/ were deleted by hand while a batch ran; the venv loss
failed the batch track by track, and a "node ok" check alone would have let every render fail on the missing Chromium;
without bin/clickhouse the calibration memory silently returned nothing.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import doctor as DR  # noqa: E402


def _cp(rc: int, out: str = "", err: str = "") -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess([], rc, out, err)


def test_a_crashing_check_is_a_fail_with_its_reason(monkeypatch):
    def boom(_fix):
        raise RuntimeError("probe exploded")
    monkeypatch.setattr(DR, "CHECKS", {"venv": boom, "ollama": lambda f: ("warn", "down")})
    res = DR.examine()
    assert res["venv"] == ("FAIL", "RuntimeError: probe exploded")
    assert not DR.runnable(res)
    assert DR.runnable({"ollama": ("warn", "down"), "venv": ("fixed", "reinstalled")})   # warn / fixed still run


def test_missing_renderer_browser_is_installed_on_fix(monkeypatch):
    probes = iter([_cp(1, err="Chromium for the renderer is not installed"), _cp(0, out="/path/chrome")])
    ran = []

    def fake_run(cmd, cwd=None, timeout=None):
        if "renderer.py" in " ".join(map(str, cmd)):
            return next(probes)
        ran.append(cmd)
        return _cp(0)
    monkeypatch.setattr(DR, "_run", fake_run)
    status, detail = DR.check_browser(fix=True)
    assert status == "fixed" and ran == [["npx", "puppeteer", "browsers", "install", "chrome"]]


def test_missing_browser_without_fix_fails(monkeypatch):
    monkeypatch.setattr(DR, "_run", lambda *a, **k: _cp(1, err="Chromium for the renderer is not installed"))
    assert DR.check_browser(fix=False)[0] == "FAIL"


def test_missing_clickhouse_fails_loudly_instead_of_cold_starting(monkeypatch, tmp_path):
    monkeypatch.setattr(DR, "ROOT", tmp_path)
    status, detail = DR.check_clickhouse(fix=False)
    assert status == "FAIL" and "cold starts" in detail


def test_truncated_browser_install_is_unpacked_with_ditto(monkeypatch, tmp_path):
    """Regression 2026-12-29: on Node 26 puppeteer's unzip left a 180 KB Chromium with no Frameworks; the path existed,
    so the old probe said ok and every render would have failed. Now the probe launches it; --fix removes the broken
    build, reinstalls, and when puppeteer truncates it again unpacks the Chrome for Testing archive with ditto."""
    build = tmp_path / "chrome" / "mac_arm-127.0.6533.88"
    exe = build / "chrome-mac-arm64" / "Chrome.app" / "Contents" / "MacOS" / "Chrome"
    broken = _cp(1, err=f"Chromium at {exe} does not launch (a truncated install?): x\nBROKEN_INSTALL={exe}")
    probes = iter([broken, broken, _cp(0, out=str(exe))])
    ran = []

    def fake_run(cmd, cwd=None, timeout=None):
        cmd = list(map(str, cmd))
        if "renderer.py" in " ".join(cmd):
            return next(probes)
        ran.append(cmd[0])
        if cmd[0] == "npx":   # puppeteer recreates the (truncated) build dir
            (build / "chrome-mac-arm64").mkdir(parents=True, exist_ok=True)
        if cmd[0] == "curl":
            assert cmd[-1] == ("https://storage.googleapis.com/chrome-for-testing-public/127.0.6533.88/mac-arm64/"
                               "chrome-mac-arm64.zip")
        return _cp(0)
    monkeypatch.setattr(DR, "_run", fake_run)
    monkeypatch.setattr(DR.shutil, "which", lambda name: f"/usr/bin/{name}")
    status, detail = DR.check_browser(fix=True)
    assert status == "fixed" and "ditto" in detail
    assert ran == ["npx", "curl", "ditto"]


def test_broken_install_dir_is_the_puppeteer_build():
    exe = "/h/.cache/puppeteer/chrome/mac_arm-127.0.6533.88/chrome-mac-arm64/X.app/Contents/MacOS/X"
    assert DR._broken_install(f"msg\nBROKEN_INSTALL={exe}") == Path("/h/.cache/puppeteer/chrome/mac_arm-127.0.6533.88")
    assert DR._broken_install("Chromium for the renderer is not installed") is None
