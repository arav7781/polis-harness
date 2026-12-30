"""The command line, the cost estimate and the report page (offline, dry run)."""

import asyncio
import importlib.util
import json
import os
import shutil

import pytest

from bench.official import report, run
from bench.official.store import read_rows, result_path


def test_real_run_needs_a_model_and_a_cap():
    with pytest.raises(SystemExit):
        run.parse(["--bench", "tau-retail", "--model", "openai/gpt-4.1-mini"])          # no --max-usd
    with pytest.raises(SystemExit):
        run.parse(["--bench", "tau-retail", "--max-usd", "5"])                         # no --model
    with pytest.raises(SystemExit):
        run.parse(["--bench", "tau-retail", "--harness", "full-context", "--dry-run"])  # locomo-only baseline
    a = run.parse(["--bench", "locomo-qa", "--dry-run"])
    assert a.max_tokens == 32 and a.model == run.DRY_MODEL
    assert run.parse(["--bench", "tau-airline", "--dry-run"]).max_tokens == 1024


def _dry(tmp_path, monkeypatch, *extra):
    monkeypatch.setattr(run, "install_net_guard", lambda attempts: None)   # the guard is process-wide
    a = run.parse(["--bench", "tau-retail", "--harness", "polis", "--dry-run", "--tasks", "2", "--quiet",
                   "--results-dir", str(tmp_path), *extra])
    assert asyncio.run(run.main_async(a)) == 0
    return a


def test_dry_run_writes_results_and_a_run_log(tmp_path, monkeypatch):
    _dry(tmp_path, monkeypatch)
    rows = read_rows(result_path("tau-retail", run.DRY_MODEL, "polis", True, str(tmp_path)))
    assert len(rows) == 2 and all(r["reward"] == 1.0 for r in rows)
    log = [json.loads(x) for x in open(tmp_path / "tau-retail" / "dry-run" / "runs.jsonl")]
    assert log[-1]["dry_run"] and log[-1]["meter"]["calls"] > 0
    meta = json.load(open(tmp_path / "tau-retail" / "dry-run" / "polis.meta.json"))
    assert meta["settings"]["env"].startswith("fake_tau") and meta["temperature"] == 0.0


def test_estimate_uses_dry_run_tokens_and_prices(tmp_path, monkeypatch):
    _dry(tmp_path, monkeypatch)
    from bench.official.estimate import estimate
    a = run.parse(["--bench", "tau-retail", "--harness", "polis,crewai", "--model", "x/y", "--price-in", "1",
                   "--price-out", "2", "--tasks", "10", "--trials", "3", "--estimate", "--results-dir", str(tmp_path)])
    text = estimate(a)
    assert "10 tasks x 3 trials" in text
    polis_line = next(line for line in text.splitlines() if line.startswith("polis"))
    assert len(polis_line.split()) >= 6                        # rows, tokens, calls, expected, ceiling
    assert "no dry run yet" in next(line for line in text.splitlines() if line.startswith("crewai"))


def test_report_never_presents_a_dry_run_as_a_result(tmp_path, monkeypatch):
    _dry(tmp_path, monkeypatch)
    out = tmp_path / "docs" / "OFFICIAL_RESULTS.md"
    text = report.build(str(tmp_path), str(out), include_dry=False)
    assert "No real-model results yet" in text
    assert "DRY RUN" in text and "## Results" not in text
    assert not list((tmp_path / "docs").glob("*.png"))         # no charts for dry runs unless asked


@pytest.mark.skipif(importlib.util.find_spec("matplotlib") is None, reason="matplotlib not installed")
def test_report_tables_and_charts_for_real_results(tmp_path, monkeypatch):
    _dry(tmp_path, monkeypatch, "--trials", "2")
    # pretend the dry-run files were a real model's (the report only reads the files)
    src = tmp_path / "tau-retail" / "dry-run"
    dst = tmp_path / "tau-retail" / "x_y"
    shutil.copytree(src, dst)
    os.remove(dst / "runs.jsonl")
    out = tmp_path / "docs" / "OFFICIAL_RESULTS.md"
    text = report.build(str(tmp_path), str(out), include_dry=False)
    assert "## Results" in text and "| Polis | 1.000 | 1.000 |" in text
    assert "Common set: **2 tasks x 2 trials**" in text
    pngs = sorted(p.name for p in (tmp_path / "docs").glob("*.png"))
    assert any(n.endswith("_pass1.png") for n in pngs) and any(n.endswith("_passk.png") for n in pngs)
    assert not any("dryrun" in n for n in pngs)
