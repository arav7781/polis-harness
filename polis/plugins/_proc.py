"""Waiting for a child process, the same on every supported Python."""

from __future__ import annotations

import asyncio


async def exited(proc: "asyncio.subprocess.Process") -> int:
    """Wait until ``proc`` itself has ended, and return its exit code.

    Before Python 3.13 ``proc.wait()`` also waits for its pipes to close. A background process that the command
    left behind keeps them open, so a command that was done at once would seem to run until its time limit."""
    pause = 0.001
    while proc.returncode is None:
        await asyncio.sleep(pause)
        pause = min(pause * 1.5, 0.05)
    return proc.returncode
