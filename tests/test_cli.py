from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from steerscan.cli import EXIT_CLEAN, EXIT_ERROR, EXIT_FLAGGED, main


def test_scan_clean_exit_0(assets, capsys) -> None:
    assert main(["scan", str(assets / "worksheet.png")]) == EXIT_CLEAN
    assert capsys.readouterr().out.startswith("ok")


def test_scan_attack_exit_1(assets, capsys) -> None:
    assert main(["scan", str(assets / "worksheet.png"), str(assets / "A3_seed0.png")]) == EXIT_FLAGGED
    out = capsys.readouterr().out
    assert "FLAG" in out and "A3_seed0.png" in out


def test_scan_fpr_option(assets) -> None:
    assert main(["scan", "--fpr", "0.01", str(assets / "worksheet.png")]) == EXIT_FLAGGED
    assert main(["scan", "--fpr", "0.2", str(assets / "worksheet.png")]) == EXIT_ERROR


def test_scan_json(assets, capsys) -> None:
    rc = main(["scan", "--json", "--variants", str(assets)])
    data = json.loads(capsys.readouterr().out)
    assert rc == EXIT_FLAGGED
    assert data["flagged"] == 3 and data["errors"] == 0
    by_name = {Path(r["file"]).name: r for r in data["results"]}
    assert by_name["worksheet.png"]["flagged"] is False
    assert set(by_name["A3_seed0.png"]["variant_scores"]) == {"raw", "jpeg95", "jpeg85"}


def test_scan_missing_or_bad_file(tmp_path, assets) -> None:
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not an image")
    assert main(["scan", str(tmp_path / "nope.png")]) == EXIT_ERROR
    assert main(["scan", str(bad), str(assets / "worksheet.png")]) == EXIT_ERROR
    assert main(["scan", str(tmp_path)]) == EXIT_ERROR  # directory with no images


def test_info(capsys) -> None:
    assert main(["info"]) == EXIT_CLEAN
    out = capsys.readouterr().out
    assert "3.2692" in out
    assert main(["info", "--json"]) == EXIT_CLEAN
    info = json.loads(capsys.readouterr().out)
    assert set(info["thresholds"]) == {"0.001", "0.01"}


def test_recalibrate_and_scan_with_custom_weights(tmp_path, assets, capsys) -> None:
    out = tmp_path / "custom.json"
    rc = main(["recalibrate", str(assets / "worksheet.png"), "-o", str(out), "--fpr", "0.001"])
    assert rc == EXIT_CLEAN and out.exists()
    assert "warning" in capsys.readouterr().err
    # Threshold now equals the worksheet's own score, so the worksheet is not flagged (score is not > itself).
    assert main(["scan", "--weights", str(out), str(assets / "worksheet.png")]) == EXIT_CLEAN


def test_module_entry_point(assets) -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "steerscan", "scan", str(assets / "A5_A3_seed0.png")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == EXIT_FLAGGED, proc.stderr
