#!/usr/bin/env python3
"""Build the VENTUNO Q Chinese/English MTP shortlist in the packed model directory."""
import argparse
from pathlib import Path
import re
import struct
from tempfile import NamedTemporaryFile


def select_ids(tok_path):
    cjk = re.compile(r"[\u3000-\u303f\u3400-\u9fff\uff01-\uff60]")
    preferred, han, other = [], [], []
    with tok_path.open("rb") as f:
        magic, limit, count = struct.unpack("<8sII", f.read(16))
        if magic != b"Q4TOK001" or limit > 248320:
            raise ValueError("Expected the packed Qwen4 tokenizer")
        for _ in range(count):
            tid, length = struct.unpack("<IH", f.read(6))
            raw = f.read(length)
            if tid >= limit or len(raw) != length:
                raise ValueError("Invalid tokenizer entry")
            if tid >= 248000 or tid < 256 or (raw.isascii() and not any(chr(c).isalnum() for c in raw)):
                preferred.append(tid)
            elif cjk.search(raw.decode("utf-8", errors="ignore")):
                han.append(tid)
            elif raw.isascii():
                other.append(tid)
    # Lower merge ranks first. The selection is independent of benchmark prompts.
    chosen = preferred + sorted(han)[:32768]
    chosen += sorted(other)[:65536 - len(chosen)]
    if len(set(chosen)) != 65536 or len(chosen) != 65536:
        raise ValueError("Unexpected vocabulary size")
    return sorted(chosen)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("packed", type=Path)
    args = ap.parse_args()
    packed = args.packed.resolve()
    ids = select_ids(packed / "qwen4_tok.bin")
    out = packed / "qwen4_shortlist.bin"
    # Readers should always see a complete ID map, including during an upgrade.
    with NamedTemporaryFile(dir=packed, delete=False) as temp:
        temp.write(struct.pack("<8sI65536i", b"Q4SL0001", len(ids), *ids))
    Path(temp.name).replace(out)
    print(out)


if __name__ == "__main__":
    main()
