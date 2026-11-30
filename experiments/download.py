"""Download the UNSW-NB15 flow records (about 230 MB) from a Hugging Face mirror.

Dataset: Moustafa & Slay (2015), UNSW Canberra; free for academic research use, see
https://research.unsw.edu.au/projects/unsw-nb15-dataset. The mirror is third-party and
holds 2,280,090 of the 2,540,044 published records. Checksums pin the exact bytes used.
"""

from __future__ import annotations

import hashlib
import urllib.request

from _common import RAW, RESULTS, read_json

BASE = "https://huggingface.co/datasets/Mouwiya/UNSW-NB15/resolve/main/data/"
FILES = {
    "mouwiya_0.parquet": "train-00000-of-00002.parquet",
    "mouwiya_1.parquet": "train-00001-of-00002.parquet",
}


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    expected = read_json(RESULTS / "checksums.json")
    for local, remote in FILES.items():
        path = RAW / local
        if not path.exists():
            print("downloading", remote, flush=True)
            urllib.request.urlretrieve(BASE + remote, path)
        if sha256(path) != expected[local]:
            raise SystemExit(f"checksum mismatch for {path}; the mirror may have changed")
        print("verified", local)


if __name__ == "__main__":
    main()
