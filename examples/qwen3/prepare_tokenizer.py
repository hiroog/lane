"""One-time converter: HuggingFace Qwen3 tokenizer.json -> compact binary tokenizer.bin for Pure-Lane."""
import json
import struct
import sys
from pathlib import Path


def bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def main() -> None:
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("examples/qwen3/models/tokenizer.json")
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("examples/qwen3/models/tokenizer.bin")

    tok = json.loads(src.read_text(encoding="utf-8"))
    b2u = bytes_to_unicode()
    u2b = {v: k for k, v in b2u.items()}

    vocab: dict[str, int] = tok["model"]["vocab"]
    added = tok.get("added_tokens", [])
    max_id = max(max(vocab.values()), max((t["id"] for t in added), default=0))
    vocab_size = max(max_id + 1, 151936)

    # Decode each token string into raw UTF-8 bytes
    id_to_bytes: list[bytes] = [b""] * vocab_size
    for s, tid in vocab.items():
        id_to_bytes[tid] = bytes(u2b[ch] for ch in s)
    for t in added:
        id_to_bytes[t["id"]] = t["content"].encode("utf-8")

    # Build single-byte lookup table: byte (0..255) -> token id
    byte_to_id = [0] * 256
    for b in range(256):
        ch = b2u[b]
        byte_to_id[b] = vocab[ch]

    # Build merge table: (id_a, id_b, id_merged) in rank order
    merges_raw = tok["model"]["merges"]
    merges: list[tuple[int, int, int]] = []
    for pair in merges_raw:
        if isinstance(pair, list):
            a_s, b_s = pair[0], pair[1]
        else:
            a_s, b_s = pair.split(" ", 1)
        ab_s = a_s + b_s
        if a_s in vocab and b_s in vocab and ab_s in vocab:
            merges.append((vocab[a_s], vocab[b_s], vocab[ab_s]))

    # Binary format ("LTKN" magic):
    #   [0..4]   magic "LTKN"
    #   [4..8]   u32 vocab_size
    #   [8..12]  u32 n_merges
    #   [12..16] u32 blob_size
    #   [16..]   256 x u32 byte_to_id
    #            vocab_size x (u32 offset, u32 len)
    #            n_merges x (u32 a, u32 b, u32 merged)
    #            blob_size bytes (concatenated raw UTF-8 token bytes)
    blob = bytearray()
    offsets: list[tuple[int, int]] = []
    for raw in id_to_bytes:
        offsets.append((len(blob), len(raw)))
        blob.extend(raw)

    out = bytearray()
    out.extend(b"LTKN")
    out.extend(struct.pack("<III", vocab_size, len(merges), len(blob)))
    out.extend(struct.pack("<256I", *byte_to_id))
    for off, ln in offsets:
        out.extend(struct.pack("<II", off, ln))
    for a, b, m in merges:
        out.extend(struct.pack("<III", a, b, m))
    out.extend(blob)

    dst.write_bytes(out)
    print(f"Wrote {dst} ({len(out):,} bytes): vocab={vocab_size}, merges={len(merges)}, blob={len(blob):,}B")
    # Quick Japanese sanity check
    jp_samples = [tid for tid in range(vocab_size) if "日本" in id_to_bytes[tid].decode("utf-8", errors="ignore")][:5]
    print("Japanese sample tokens:", [(tid, id_to_bytes[tid].decode("utf-8")) for tid in jp_samples])


if __name__ == "__main__":
    main()
