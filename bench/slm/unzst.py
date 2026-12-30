"""Extract the Ollama release archive (.tar.zst) without a zstd binary; CPU libraries only."""
import sys
import tarfile

import zstandard

src, dest = sys.argv[1], sys.argv[2]
with open(src, "rb") as fh:
    r = zstandard.ZstdDecompressor().stream_reader(fh)
    with tarfile.open(fileobj=r, mode="r|") as tf:
        for m in tf:
            if any(x in m.name for x in ("cuda", "rocm", "vulkan")):
                continue
            tf.extract(m, dest, filter="data")
            print(m.name)
