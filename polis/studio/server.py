"""Run the Polis Studio backend: ``python -m polis.studio.server``.

    python -m polis.studio.server [--host 127.0.0.1] [--port 8080]
                                  [--data-dir DIR] [--demo] [--log-level info]

Settings come from the environment (deploy/README.md); ``--data-dir`` and
``--demo`` override ``POLIS_DATA_DIR`` and ``POLIS_STUDIO_DEMO``. When no
``POLIS_STUDIO_TOKEN`` is set, a token is generated (kept in
``<data dir>/token``, mode 0600) and printed once at startup. The access log
never shows a ``?token=`` value.
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
from typing import Any, Optional

__all__ = ["main", "build_parser", "RedactTokens"]

_TOKEN_Q = re.compile(r"([?&](?:token|access_token)=)[^&\s\"]*", re.I)


class RedactTokens(logging.Filter):
    """Blank ``token=`` query values in log records (uvicorn's access log
    shows the path with its query string; EventSource sends the token there)."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.args, tuple) and record.args:
            record.args = tuple(_TOKEN_Q.sub(r"\1[redacted]", a) if isinstance(a, str) else a
                                for a in record.args)
        if isinstance(record.msg, str) and "token=" in record.msg.lower():
            record.msg = _TOKEN_Q.sub(r"\1[redacted]", record.msg)
        return True


def build_parser(prog: str = "python -m polis.studio.server") -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog=prog, description="Polis Studio backend (HTTP API for the web app)")
    add_arguments(ap)
    return ap


def add_arguments(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--host", default="127.0.0.1", help="address to listen on (default 127.0.0.1; "
                                                       "0.0.0.0 in a container)")
    ap.add_argument("--port", type=int, default=8080, help="port (default 8080)")
    ap.add_argument("--data-dir", default=None, metavar="DIR",
                    help="state, vault and local memory (default $POLIS_DATA_DIR or ~/.polis/studio)")
    ap.add_argument("--demo", action="store_true", default=None,
                    help="add the free scripted demo model, so flows run without a provider key")
    ap.add_argument("--log-level", default="info", choices=["critical", "error", "warning", "info", "debug"])


def _banner(cfg: Any, host: str, port: int) -> str:
    shown = "localhost" if host in ("0.0.0.0", "::", "127.0.0.1") else host
    lines = [f"Polis Studio backend on http://{shown}:{port}  (API docs: /api/docs)",
             f"  data: {cfg.data_dir}   memory: {cfg.storage} ({cfg.engram_shards} shards)"
             f"   demo model: {'on' if cfg.demo else 'off'}",
             f"  web app origins allowed: {', '.join(cfg.origins) or '(none)'}"]
    if cfg.token_generated:
        lines += ["", "  Access token (paste it into the web app's setup; saved in "
                      f"{cfg.token_file}):", f"    {cfg.token}", "",
                  "  Set POLIS_STUDIO_TOKEN to choose your own; do that in production."]
    return "\n".join(lines)


def serve(args: argparse.Namespace) -> int:
    import uvicorn

    from .api import create_app
    from .app import Studio
    from .config import StudioConfig

    try:
        cfg = StudioConfig.from_env(data_dir=args.data_dir, demo=args.demo)
    except (ValueError, OSError) as e:
        sys.stderr.write(f"polis studio: {e}\n")
        return 2
    logging.basicConfig(level=args.log_level.upper(), format="%(levelname)s %(name)s: %(message)s")
    for name in ("uvicorn.access", "uvicorn.error", "uvicorn"):
        logging.getLogger(name).addFilter(RedactTokens())
    try:
        studio = Studio(cfg)
    except Exception as e:  # noqa: BLE001 - a clear message beats a traceback here
        sys.stderr.write(f"polis studio: could not open the data directory or memory store: "
                         f"{type(e).__name__}: {e}\n")
        return 1
    print(_banner(cfg, args.host, args.port), flush=True)
    app = create_app(studio)
    config = uvicorn.Config(app, host=args.host, port=args.port, log_level=args.log_level, reload=False,
                            proxy_headers=True, timeout_graceful_shutdown=10, log_config=None)
    server = uvicorn.Server(config)
    server.run()
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return serve(args)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
