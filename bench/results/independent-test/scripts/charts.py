"""Tables and charts from the results, with the repository's own frozen report code; then the LoCoMo chart once more with the caveat on it."""
import json, sys, os
from pathlib import Path
R = Path(os.environ["R"]); sys.path.insert(0, str(R))
from bench.slm import report
report.main([])
d = json.loads((R / "bench/results/slm/locomo_summary.json").read_text())
d["note"] = "OpenAI Agents SDK: 61 of the 100 questions did not fit the model's 32k window and count as 0; where they fit it got 0.19 (Polis there: 0.27)."
report.chart_locomo(d, R / "docs/bench")
