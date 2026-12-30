"""What the small-model runners share: the server check, what the server says about the model, and
where results go."""

from __future__ import annotations

import json
import os
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "bench" / "results" / "slm"
DEFAULT_MODEL = "ollama/qwen2.5:1.5b"
DEFAULT_URL = "http://127.0.0.1:11434/v1"
PLUMBING_NOTE = ("PLUMBING TEST against bench/slm/stub_server.py (a scripted stand-in, not a model): these "
                 "numbers check the code path only and are not small-model results.")


def _get(url: str, data: dict | None = None, timeout: float = 10.0) -> dict | None:
    """A request to the loopback server only (no proxy)."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(url, data=None if data is None else json.dumps(data).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with opener.open(req, timeout=timeout) as r:
            return json.loads(r.read() or b"{}")
    except Exception:  # noqa: BLE001 - absent endpoints (a non-Ollama server) are fine
        return None


def server_root(base_url: str) -> str:
    return base_url.rstrip("/").removesuffix("/v1")


def server_info(model: str, base_url: str) -> dict:
    """What the server reports: version, the model's family, size, quantization and context length
    (Ollama's /api/show), and what is loaded (/api/ps). Empty fields for a server without these."""
    from bench.official.llm import local_base_url
    base_url = local_base_url(model, base_url)
    root = server_root(base_url)
    tag = model.partition("/")[2]
    info: dict = {"base_url": base_url, "model": model, "checked_at": time.strftime("%Y-%m-%d %H:%M:%S %Z")}
    v = _get(f"{root}/api/version")
    info["server_version"] = (v or {}).get("version")
    show = _get(f"{root}/api/show", {"model": tag}) or {}
    det = show.get("details") or {}
    mi = show.get("model_info") or {}
    ctx = next((val for k, val in mi.items() if k.endswith(".context_length")), None)
    params = mi.get("general.parameter_count")
    info["details"] = {"family": det.get("family"), "parameter_size": det.get("parameter_size"),
                       "quantization": det.get("quantization_level"), "format": det.get("format"),
                       "parameter_count": params, "trained_context_length": ctx,
                       "capabilities": show.get("capabilities")}
    ps = _get(f"{root}/api/ps") or {}
    info["loaded"] = [{"name": m.get("name"), "size_bytes": m.get("size"), "context_length": m.get("context_length")}
                      for m in ps.get("models") or []]
    models = _get(f"{base_url}/models") or {}
    info["served_models"] = [m.get("id") for m in models.get("data") or []]
    info["server_env"] = {k: os.environ.get(k) for k in ("SLM_PARALLEL", "SLM_MAX_QUEUE", "SLM_CTX")
                          if os.environ.get(k)}
    return info


def require_server(model: str, base_url: str) -> dict:
    info = server_info(model, base_url)
    tag = model.partition("/")[2]
    if not info["served_models"]:
        raise SystemExit(f"no model server answers at {info['base_url']}: start it with bench/slm/serve.sh start")
    if tag not in info["served_models"] and not any(m.split(":")[0] == tag for m in info["served_models"]):
        raise SystemExit(f"the server at {info['base_url']} does not serve {tag!r} (it has {info['served_models']}): "
                         f"bench/slm/serve.sh pull {tag}")
    return info


def is_plumbing(model: str) -> bool:
    return "stub" in model.partition("/")[2]


def results_dir(model: str, override: str | None = None) -> Path:
    """bench/results/slm for real models; a plumbing test must name its own directory."""
    if override:
        p = Path(override)
    elif is_plumbing(model):
        raise SystemExit("a plumbing test (stub model) must not write under bench/results/slm: pass --results-dir")
    else:
        p = RESULTS
    p.mkdir(parents=True, exist_ok=True)
    return p


def slug(s: str) -> str:
    import re
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s).strip("_")
