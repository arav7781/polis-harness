"""A tiny run of the benchmark: fenced mode must accept no stale work and
lose no task under injected faults, and the routing comparison must return
sane numbers."""

import csv

from polis import bench


def test_fenced_run_accepts_no_stale_work_and_loses_nothing(tmp_path):
    r = bench.run_faults(workers=4, fault_rate=0.3, tasks=30, mode="fenced", seed=0, months=2,
                         db_dir=str(tmp_path))
    assert r["tasks"] == 30 and r["done"] == 30
    assert r["lost"] == 0
    assert r["stale_commits_accepted"] == 0
    assert r["stale_memory_writes_accepted"] == 0
    assert r["wrong_accepted"] == 0
    assert r["corrupt_suppliers"] == 0
    assert r["done_twice"] == 0
    assert r["faults"] >= 1 and r["attempts"] >= r["done"]
    assert r["throughput"] > 0


def test_routing_comparison_returns_sane_numbers(tmp_path):
    out = {m: bench.run_routing(workers=4, routing=m, tasks=30, seed=0, db_dir=str(tmp_path))
           for m in ("cv", "random")}
    for r in out.values():
        assert r["done"] == 30
        assert 0.0 <= r["first_pass_rate"] <= 1.0
        assert r["attempts_per_verified"] >= 1.0
        assert r["cost_per_pass"] > 0
        assert 0.0 <= r["sloppy_share"] <= 1.0
        assert 0 <= r["sloppy_retired"] <= r["sloppy"] == 1
    assert bench.table_b(list(out.values())).count("\n") == 3


def test_cli_writes_tables_and_csv(tmp_path, capsys):
    path = tmp_path / "out.csv"
    assert bench.main(["--part", "B", "--routing-workers", "4", "--tasks", "8", "--seeds", "1",
                       "--routing", "cv", "--db-dir", str(tmp_path), "--csv", str(path)]) == 0
    assert "Part B" in capsys.readouterr().out
    rows = list(csv.DictReader(path.open()))
    assert len(rows) == 1 and rows[0]["routing"] == "cv"
