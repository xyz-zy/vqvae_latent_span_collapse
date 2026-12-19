"""Copy an AE + k-means checkpoint, setting every code's EMA usage count (and the matching embed_avg).

The respawn trainer replaces codes whose count is below threshold_ema_dead_code * world_size, so the
initial count must equal that effective threshold, or the k-means codebook is wiped at step 1.

    python set_cluster_size.py IN.ckpt OUT.ckpt COUNT
"""
import os
import sys

import torch

src, dst, count = sys.argv[1], sys.argv[2], float(sys.argv[3])
K = "feature_extractor.encodec.quantizer.vq.layers.0._codebook."
ck = torch.load(src, map_location="cpu", weights_only=False)
sd = ck["state_dict"]
sd[K + "cluster_size"] = torch.full_like(sd[K + "cluster_size"], count)
sd[K + "embed_avg"] = sd[K + "embed"] * count
os.makedirs(os.path.dirname(dst), exist_ok=True)
torch.save(ck, dst + ".tmp")
os.replace(dst + ".tmp", dst)

a = torch.load(src, map_location="cpu", mmap=True, weights_only=False)["state_dict"]
b = torch.load(dst, map_location="cpu", mmap=True, weights_only=False)["state_dict"]
assert a.keys() == b.keys()
print("changed tensors:", [k for k in a if not torch.equal(a[k], b[k])])
print("count:", b[K + "cluster_size"].unique().tolist(), "max |embed_avg/count - embed|:",
      (b[K + "embed_avg"] / count - b[K + "embed"]).abs().max().item())
