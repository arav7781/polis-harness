"""Independent tester's wrapper around the frozen code. Put this folder on PYTHONPATH; nothing in the repository changes.

1. For every harness: the shared model client waits up to an hour for an answer (its default is 300 s, then it asks again).
   This machine needs longer than that for some prompts.
2. Only with TESTER_EMBED=minilm (extra rows for LangGraph, AutoGen and CrewAI, never for Polis): after
   ``polis.engram.embed`` is imported, the name ``HashingEmbedder`` in it means all-MiniLM-L6-v2 (sentence-transformers'
   own ONNX file, 384 dimensions, mean pooling, normalised), the model AutoGen's documentation uses with ChromaDBVectorMemory."""
import importlib.abc
import importlib.util
import os
import sys


class After(importlib.abc.MetaPathFinder):
    """Run ``fn(module)`` right after the module ``name`` was imported."""
    def __init__(self, name, fn):
        self.name, self.fn = name, fn

    def find_spec(self, name, path=None, target=None):
        if name != self.name:
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        run = spec.loader.exec_module

        def exec_module(mod):
            run(mod)
            self.fn(mod)
        spec.loader.exec_module = exec_module
        return spec


def patient(mod):
    init = mod.RouterLLM.__init__

    def wrapped(self, *a, **k):
        k.setdefault("timeout", 3600.0)
        init(self, *a, **k)
    mod.RouterLLM.__init__ = wrapped


sys.meta_path.insert(0, After("polis.studio.router", patient))

if os.environ.get("TESTER_EMBED") == "minilm":
    HOME = os.environ["TESTER_HOME"]

    def make():
        sys.path.append(os.path.join(HOME, "ortlibs"))
        import threading

        import numpy as np
        import onnxruntime as ort
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(os.path.join(HOME, "tokenizer.json"))
        tok = tok.compile()                 # its own settings: at most 128 tokens
        o = ort.SessionOptions()
        o.intra_op_num_threads = 4
        ses = ort.InferenceSession(os.path.join(HOME, "model.onnx"), o, providers=["CPUExecutionProvider"])
        lock, cache = threading.Lock(), {}

        class MiniLM:
            def __init__(self, dim=384, *a, **k):
                assert dim == 384
                self.dim = 384

            def embed(self, texts):
                texts = [str(t) for t in texts]
                todo = [t for t in dict.fromkeys(texts) if t not in cache]
                for i in range(0, len(todo), 64):
                    part = todo[i:i + 64]
                    with lock:
                        enc = [[i for i, m in zip(e.ids, e.attention_mask) if m] for e in map(tok.encode, part)]
                    n = max(map(len, enc))
                    ids = np.array([e + [0] * (n - len(e)) for e in enc], dtype=np.int64)
                    mask = np.array([[1] * len(e) + [0] * (n - len(e)) for e in enc], dtype=np.int64)
                    h = ses.run(None, {"input_ids": ids, "attention_mask": mask,
                                       "token_type_ids": np.zeros_like(ids)})[0]
                    m = mask[..., None].astype(np.float32)
                    v = (h * m).sum(1) / m.sum(1)
                    v /= np.linalg.norm(v, axis=1, keepdims=True)
                    for t, x in zip(part, v):
                        cache[t] = [float(y) for y in x]
                return [cache[t] for t in texts]
        return MiniLM

    def learned(mod):
        mod.HashingEmbedder = make()
        print("TESTER: HashingEmbedder is all-MiniLM-L6-v2", file=sys.stderr)

    sys.meta_path.insert(0, After("polis.engram.embed", learned))
