"""Checkpoint queries over every lightning_logs/version_* of a run.

    python ckpts.py latest RUN_DIR              -> "<epochs completed> <path>"  ("0" if none)
    python ckpts.py best RUN_DIR MAX_EPOCHS     -> "<epoch> <val_loss> <path>", lowest val_loss
                                                   among the first MAX_EPOCHS epochs
"""
import re
import zipfile
import sys
from pathlib import Path


def latest(run_dir):
    import torch

    files = list(Path(run_dir).glob("lightning_logs/version_*/checkpoints/*.ckpt"))
    for p in sorted(files, key=lambda p: p.stat().st_mtime, reverse=True):
        try:  # a job killed mid-save leaves a truncated file: fall back to the next newest
            ck = torch.load(p, map_location="cpu", mmap=True, weights_only=False)
            return f"{int(ck['epoch']) + 1} {p}"
        except Exception as e:
            print(f"skipping unreadable {p}: {e}", file=sys.stderr)
    if files:
        sys.exit("checkpoints exist but none is readable; refusing to restart from scratch")
    return "0"


def best(run_dir, max_epochs):
    found = []
    for p in Path(run_dir).glob("lightning_logs/version_*/checkpoints/*.ckpt"):
        m = re.search(r"epoch=(\d+)_step=\d+_val_loss=(\d+\.\d+)", p.name)
        if m and int(m[1]) < max_epochs and zipfile.is_zipfile(p):  # skip truncated saves
            found.append((float(m[2]), int(m[1]), p))
    if not found:
        sys.exit("no checkpoint with a val_loss found")
    v, e, p = min(found)
    return f"{e} {v} {p}"


if __name__ == "__main__":
    print(latest(sys.argv[2]) if sys.argv[1] == "latest" else best(sys.argv[2], int(sys.argv[3])))
