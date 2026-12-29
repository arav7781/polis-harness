import asyncio
import io

from polis import lex_demo


def test_lex_demo_end_to_end(tmp_path):
    out = io.StringIO()
    r = asyncio.run(lex_demo.run(workers=6, suppliers=8, workspace=str(tmp_path), out=out))
    text = out.getvalue()
    assert r["ok"], text
    assert r["impact"]["tasks"] == 8 and r["impact"]["changed"] == 0
    assert [h[1] for h in r["history"]] == ["deprecated", "active", "rejected"]
    assert "disagrees with the governed rule" in text and r["learned"] > 0
