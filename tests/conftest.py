import pytest

from polis import Board, Registry, Store


class FakeClock:
    def __init__(self, t: float = 1_000_000.0):
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def store(tmp_path, clock):
    s = Store(str(tmp_path / "polis.db"), clock=clock)
    yield s
    s.close()


@pytest.fixture
def reg(store):
    return Registry(store)


@pytest.fixture
def board(store, reg):
    return Board(store, reg, lease_ttl=5.0)


def worker(reg, name="w", caps=("task:*",), budget=100.0):
    aid = reg.create_root("worker", caps, budget, agent_id=name)
    return reg.wake(aid)
