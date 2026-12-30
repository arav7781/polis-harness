"""HashingEmbedder and CallableEmbedder (polis.engram.embed)."""

import math

import pytest

from polis.engram.embed import CallableEmbedder, HashingEmbedder, cosine
from polis.engram.model import Embedder


def norm(v):
    return math.sqrt(sum(x * x for x in v))


def test_protocol_and_shape():
    e = HashingEmbedder()
    assert isinstance(e, Embedder)
    assert e.dim == 384
    (v,) = e.embed(["supplier 27AAB filed GSTR-1 late"])
    assert len(v) == 384
    assert norm(v) == pytest.approx(1.0)
    assert HashingEmbedder(dim=64).embed(["x y"])[0].__len__() == 64


def test_deterministic_across_instances_and_calls():
    texts = ["Invoice INV-9 is overdue", "the quarterly GST return was filed", ""]
    a = HashingEmbedder().embed(texts)
    b = HashingEmbedder().embed(texts)
    assert a == b
    assert HashingEmbedder().embed(texts) == a          # cache does not change results
    assert a[2] == [0.0] * 384                          # empty text: zero vector


def test_sparse_matches_dense():
    e = HashingEmbedder()
    t = "late invoices from supplier acme, late again"
    dense = e.embed_one(t)
    sparse = e.embed_sparse(t)
    assert all(dense[i] == pytest.approx(x) for i, x in sparse.items())
    assert sum(1 for x in dense if x) == len(sparse)


def test_similar_texts_closer_than_unrelated():
    e = HashingEmbedder()
    a, b, c = e.embed(["late invoices from supplier acme",
                       "supplier acme sent the invoice late",
                       "monsoon weather forecast for pune"])
    assert cosine(a, b) > 0.3
    assert cosine(a, b) > cosine(a, c) + 0.25


def test_character_ngrams_link_word_forms():
    e = HashingEmbedder()
    inv, invs, invoicing, weather = e.embed(["invoice", "invoices", "invoicing", "weather"])
    assert cosine(inv, invs) > 0.3
    assert cosine(inv, invoicing) > 0.15
    assert cosine(inv, weather) < 0.15


def test_callable_embedder_batches_and_normalises():
    calls = []

    def fn(texts):
        calls.append(list(texts))
        return [[float(len(t)), 1.0, 0.0] for t in texts]

    e = CallableEmbedder(fn, dim=3, batch_size=2)
    assert isinstance(e, Embedder)
    out = e.embed(["a", "bb", "ccc"])
    assert calls == [["a", "bb"], ["ccc"]]
    assert all(norm(v) == pytest.approx(1.0) for v in out)
    assert out[2][0] / out[2][1] == pytest.approx(3.0)


def test_callable_embedder_checks_dimensions():
    with pytest.raises(ValueError):
        CallableEmbedder(lambda ts: [[1.0, 2.0] for _ in ts], dim=3).embed(["x"])
    with pytest.raises(ValueError):
        CallableEmbedder(lambda ts: [], dim=2).embed(["x"])
