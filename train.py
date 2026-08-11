"""Pretrain the Deep-Spike encoder on your own unlabelled events.

Input: a .npy array of shape (n_events, 50), float, peak at index 20 (i.e. exactly what
`deepspike.detect` + `deepspike.extract` produce on your preprocessed recordings), with amplitudes
in units of each recording's own sigma_n (which `deepspike.preprocess` gives you).

Usage:
    python train.py events.npy out_model.pt [--epochs 40] [--device cuda]
"""
from __future__ import annotations
import argparse
import json

import numpy as np
import torch

from deepspike.core import AE, L

R_TARGET = 0.458        # mean peak-to-peak of the normalised training distribution
ARTEFACT_PCTL = 99.5    # events above this peak-to-peak percentile are dropped as artefacts
N_TRAIN = 2_000_000
BATCH = 2048
LR = 2e-4


def calibrate(events: np.ndarray) -> tuple[float, float]:
    """Artefact cutoff (99.5th percentile of peak-to-peak) and the global normalisation scale."""
    ppf = events.max(1) - events.min(1)
    cutoff = float(np.percentile(ppf, ARTEFACT_PCTL))
    clean = events[ppf <= cutoff]
    rng = clean.max(1) - clean.min(1)
    return cutoff, float(R_TARGET / np.mean(rng[rng > 0]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("events", help=".npy of shape (n, 50), peak at index 20, units of sigma_n")
    ap.add_argument("out", help="output checkpoint path (.pt); a _meta.json sidecar is written too")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--latent", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    ev = np.asarray(np.load(a.events, mmap_mode="r"), np.float32)
    assert ev.ndim == 2 and ev.shape[1] == L, f"expected (n, {L}), got {ev.shape}"

    cutoff, scale = calibrate(ev[: min(len(ev), 200_000)])
    rng = np.random.default_rng(a.seed)
    sub = np.sort(rng.choice(len(ev), min(N_TRAIN, len(ev)), replace=False))
    pool = ev[sub]
    pool = pool[(pool.max(1) - pool.min(1)) <= cutoff]
    pool = pool * scale + 0.5
    print(f"{len(pool):,} events after the artefact cut  |  scale {scale:.6g}  cutoff {cutoff:.4g}")

    net = AE(L, 256, a.latent).to(a.device)
    opt = torch.optim.Adam(net.parameters(), LR)
    X = torch.as_tensor(pool, device=a.device)
    net.train()
    for ep in range(a.epochs):
        perm = torch.randperm(len(X), device=a.device)
        tot = 0.0
        for i in range(0, len(X), BATCH):
            xb = X[perm[i:i + BATCH]]
            _, rec = net(xb)
            loss = torch.nn.functional.l1_loss(rec, xb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss)
        print(f"epoch {ep + 1:>3}/{a.epochs}  L1 {tot / max(1, len(X) // BATCH):.5f}")

    torch.save(net.state_dict(), a.out)
    meta = {"arch": "plain MLP AE", "L": L, "latent": a.latent, "epochs": a.epochs,
            "n_train_events": int(len(pool)), "seed": a.seed, "loss": "L1", "masked": False,
            "scale": scale, "artefact_pp_cutoff": cutoff}
    with open(a.out[:-3] + "_meta.json" if a.out.endswith(".pt") else a.out + "_meta.json", "w") as f:
        json.dump(meta, f, indent=1)
    print(f"saved {a.out} (+ meta sidecar)")


if __name__ == "__main__":
    main()
