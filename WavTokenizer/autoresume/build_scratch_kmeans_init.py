"""Offline sklearn k-means++ codebook init for a FROM-SCRATCH run, mirroring the paper's AE-warm-up init.

The paper's warm-up runs start from a checkpoint built by WavTokenizer-novq/quantize_novq_10x_<K>.py:
500 random training files (python `random`, seed 42; random 3 s crops), encoder latents, 10*K of them
kept, sklearn KMeans(k-means++, n_init=1, max_iter=300, random_state=42), written into the codebook,
then every code's EMA count set to COUNT (= threshold * world_size, see set_cluster_size.py).

Here the same procedure runs on the UNTRAINED model: it is built from CONFIG through LightningCLI
(seed_everything from the config, exactly as `fit` would build it), so encoder, decoder, backbone,
head and discriminators are the from-scratch initialization. Train from OUT with `resume: true`,
`resume_model: OUT`; the codebook is marked inited, so the first-batch k-means is skipped.

    PYTHONPATH=<WavTokenizer-emafix> python build_scratch_kmeans_init.py CONFIG OUT.ckpt COUNT
"""
import os
import random
import sys
import time

import numpy as np
import soundfile
import torch
import torchaudio
from pytorch_lightning.cli import LightningCLI
from sklearn.cluster import KMeans

cfg, out, count = sys.argv[1], sys.argv[2], float(sys.argv[3])
sys.argv = sys.argv[:1]  # LightningCLI refuses args= alongside command-line arguments
N_FILES, ITERS, SR, NUM_SAMPLES = 500, 300, 24_000, 72_000
t0 = time.time()

# 1. The from-scratch model, built the way `fit` builds it (seed from the config). CPU, no logger.
cli = LightningCLI(run=False, save_config_callback=None, args=[
    "--config", cfg, "--trainer.accelerator=cpu", "--trainer.devices=1", "--trainer.strategy=null",
    "--trainer.logger=false", "--trainer.callbacks=null",
    "--model.init_args.resume=false"])  # the run config resumes from OUT, which this script creates
model = cli.model.eval()
cb = model.feature_extractor.encodec.quantizer.vq.layers[0]._codebook
K = cb.embed.shape[0]
N_LATENTS = 10 * K
print(f"model built ({time.time() - t0:.0f}s): K={K}, inited={bool(cb.inited.item())}, latents to use={N_LATENTS}", flush=True)

# 2. Latents from the untrained encoder: same file sample and crops as quantize_novq_10x_<K>.py.
torch.manual_seed(42); np.random.seed(42); random.seed(42)
files = open(os.path.join(os.getcwd(), "train_filelist.txt")).read().splitlines()
sampled = random.sample(files, min(N_FILES, len(files)))


def load_audio(path):
    y, sr = soundfile.read(path)
    y = torch.tensor(y, dtype=torch.float32)
    if y.dim() > 1:
        y = y.mean(dim=-1)
    y = y.unsqueeze(0)
    if sr != SR:
        y = torchaudio.functional.resample(y, sr, SR)
    if y.size(-1) < NUM_SAMPLES:
        rep = y.repeat(1, 1 + NUM_SAMPLES // y.size(-1))
        y = torch.cat([y, rep[:, :NUM_SAMPLES - y.size(-1)]], dim=1)
    else:
        s = random.randint(0, y.size(-1) - NUM_SAMPLES)
        y = y[:, s:s + NUM_SAMPLES]
    return y[0]


enc = model.feature_extractor.encodec.encoder
lat = []
with torch.no_grad():
    for i in range(0, len(sampled), 8):
        wavs = []
        for p in sampled[i:i + 8]:
            try:
                wavs.append(load_audio(p))
            except Exception as e:  # same skip rule as the original
                print(f"  skipping {p}: {e}")
        if wavs:
            emb = enc(torch.stack(wavs).unsqueeze(1))
            lat.append(emb.permute(0, 2, 1).reshape(-1, emb.shape[1]))
lat = torch.cat(lat)
lat = lat[torch.randperm(lat.size(0))[:N_LATENTS]]
norms = lat.norm(dim=1)
print(f"latents {tuple(lat.shape)} ({time.time() - t0:.0f}s): mean={lat.mean():.4f} std={lat.std():.4f} "
      f"l2 norm median={norms.median():.4f}", flush=True)

# 3. sklearn k-means++, same settings as the paper's init.
km = KMeans(n_clusters=K, init="k-means++", n_init=1, max_iter=ITERS, random_state=42, verbose=1)
km.fit(lat.numpy())
C = torch.tensor(km.cluster_centers_, dtype=torch.float32)
counts = np.bincount(km.labels_, minlength=K)
print(f"k-means done ({time.time() - t0:.0f}s): iters={km.n_iter_}, inertia/N={km.inertia_ / len(lat):.6g}, "
      f"codes with >=1 latent={int((counts > 0).sum())}/{K}", flush=True)

# 4. Patch the codebook into the untrained model's weights and save.
pre = "feature_extractor.encodec.quantizer.vq.layers.0._codebook."
sd = model.state_dict()
sd[pre + "embed"] = C
sd[pre + "embed_avg"] = C * count
sd[pre + "cluster_size"] = torch.full((K,), count)
sd[pre + "inited"] = torch.tensor([True])
os.makedirs(os.path.dirname(out), exist_ok=True)
torch.save({"state_dict": sd}, out + ".tmp")
os.replace(out + ".tmp", out)

chk = torch.load(out, map_location="cpu", weights_only=False)["state_dict"]
assert chk.keys() == model.state_dict().keys()
print("saved", out, "| count:", chk[pre + "cluster_size"].unique().tolist(),
      "| max |embed_avg/count - embed|:", (chk[pre + "embed_avg"] / count - chk[pre + "embed"]).abs().max().item())
