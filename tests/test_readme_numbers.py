"""README.md's benchmark tables must be exactly what the raw results say."""

import re

import pytest

pytest.importorskip("bench.readme")
from bench import readme


def test_every_block_matches_the_results():
    body = readme.README.read_text(encoding="utf-8")
    blocks = set(re.findall(r"<!-- (\w+):start -->", body))
    assert blocks == set(readme.BLOCKS)
    assert readme.render(body) == body, "run: python -m bench.readme"


def test_every_image_and_link_exists():
    body = readme.README.read_text(encoding="utf-8")
    paths = re.findall(r'(?:src|srcset)="([^"#]+)"', body) + re.findall(r"\]\(([^)#]+)\)", body)
    missing = [p for p in paths if not p.startswith("http") and not (readme.REPO / p).exists()]
    assert not missing
