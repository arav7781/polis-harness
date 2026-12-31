"""A refusing, logging HTTP proxy on 127.0.0.1, for processes we cannot hook.

Python benchmark processes refuse outbound connections with an audit hook
(``common.install_net_guard``). A Node or native process (the OpenCode server)
cannot be hooked that way, so it gets ``HTTP_PROXY``/``HTTPS_PROXY``/``ALL_PROXY``
pointed at this proxy (with ``NO_PROXY`` for loopback): every request or
``CONNECT`` it receives is recorded and refused with 403, so an attempt to reach
the internet fails loudly and shows in the results. ``connections_of(pid)``
is the second check: it lists a process tree's sockets whose remote address is
not loopback (a client that ignores the proxy variables still shows there).
"""

from __future__ import annotations

import asyncio
import json
import time


class RefusingProxy:
    def __init__(self):
        self.attempts: list[dict] = []
        self.server = None
        self.port = None

    async def _handle(self, reader, writer):
        try:
            line = await asyncio.wait_for(reader.readline(), 10)
            parts = line.decode("latin-1").split()
            if len(parts) >= 2:
                self.attempts.append({"t": time.time(), "method": parts[0], "target": parts[1][:200]})
            writer.write(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            await writer.drain()
        except Exception:  # noqa: BLE001
            pass
        finally:
            writer.close()

    async def start(self) -> int:
        self.server = await asyncio.start_server(self._handle, "127.0.0.1", 0)
        self.port = self.server.sockets[0].getsockname()[1]
        return self.port

    async def stop(self) -> None:
        if self.server:
            self.server.close()

    def env(self) -> dict:
        url = f"http://127.0.0.1:{self.port}"
        return {"HTTP_PROXY": url, "HTTPS_PROXY": url, "ALL_PROXY": url, "http_proxy": url, "https_proxy": url,
                "all_proxy": url, "NO_PROXY": "127.0.0.1,localhost,::1", "no_proxy": "127.0.0.1,localhost,::1"}


def connections_of(pid: int) -> list[str]:
    """Non-loopback remote endpoints of a process and its children (inet sockets)."""
    import psutil
    out = []
    try:
        procs = [psutil.Process(pid)]
        procs += procs[0].children(recursive=True)
    except psutil.Error:
        return out
    for p in procs:
        try:
            for c in p.net_connections(kind="inet"):
                if c.raddr and not (c.raddr.ip.startswith("127.") or c.raddr.ip in ("::1", "::ffff:127.0.0.1")):
                    out.append(f"{p.pid} {c.raddr.ip}:{c.raddr.port} {c.status}")
        except psutil.Error:
            pass
    return out


if __name__ == "__main__":
    async def _main():
        p = RefusingProxy()
        print(json.dumps({"port": await p.start()}), flush=True)
        await asyncio.sleep(3600)
    asyncio.run(_main())
