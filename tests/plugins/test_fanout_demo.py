import asyncio
import io

from polis import fanout_demo


def test_one_agent_fans_out_25_subagents_in_parallel(tmp_path):
    r = asyncio.run(fanout_demo.run(children=25, latency=0.2, workspace=str(tmp_path), out=io.StringIO()))
    assert r["status"] == "completed" and r["children"] == 25
    assert r["peak"] >= 20                 # they really ran at the same time
    assert r["seconds"] < 25 * 0.2         # far faster than one after another
    for i in (0, 12, 24):
        assert f"polis-part-{i}.txt has {i + 1} lines." in r["output"]
