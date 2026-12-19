"""Codebook effective dimension D = # PCA components explaining 99% of codebook variance (paper eq. 2),
computed with the same helper and settings the training loop logs as pca/codebook_eff_dim_99.

Run from the WavTokenizer-emafix checkout:
    python codebook_deff.py out.json name1=ckpt1 [name2=ckpt2 ...]
"""
import json
import os
import sys

import torch

# The script lives outside the checkout; import the checkout's helper from the working directory.
sys.path.insert(0, os.getcwd())
from decoder.experiment import pca_effective_dim  # noqa: E402

KEY = "feature_extractor.encodec.quantizer.vq.layers.0._codebook.embed"

out, pairs = sys.argv[1], sys.argv[2:]
res = {}
for pair in pairs:
    name, path = pair.split("=", 1)
    sd = torch.load(path, map_location="cpu")["state_dict"]
    cb = sd[KEY].float().numpy()
    d = int(pca_effective_dim(cb, var_thresh=0.99, svd_solver="full"))
    res[name] = {"ckpt": path, "codebook_shape": list(cb.shape), "codebook_deff_99": d}
    print(name, cb.shape, "D =", d, flush=True)
json.dump(res, open(out, "w"), indent=2)
