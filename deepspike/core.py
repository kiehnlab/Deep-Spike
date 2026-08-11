"""Deep-Spike: an unsupervised pipeline for single-channel spike sorting.

The complete method of the paper, end to end:

    band-pass -> robust z-score -> threshold detection -> 50-sample crops
    -> frozen autoencoder latent (8-D) -> ISO-SPLIT -> refractory peel -> unit quality score

"""
from __future__ import annotations
import json
import os
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy import signal
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------- deployed constants
FMIN_HZ, FMAX_HZ, FILTER_ORDER = 300.0, 5000.0, 3
DETECT_SIGMA = 4.5          # the pipeline's only detection parameter
DETECT_REFRACTORY_MS = 1.0
L, PRE_FRAC = 50, 0.4       # 2.05 ms at 24.4 kHz, 40% of the window before the peak
PEEL_REFRAC_MS = 1.5
MIN_SPIKES = 20             # clusters smaller than this receive quality -1


# ---------------------------------------------------------------------- preprocessing

def bandpass(trace: np.ndarray, fs: float,
             fmin: float = FMIN_HZ, fmax: float = FMAX_HZ, order: int = FILTER_ORDER) -> np.ndarray:
    """Zero-phase Butterworth band-pass."""
    nyq = 0.5 * fs
    low = max(1e-6, float(fmin) / nyq)
    high = min(0.999, float(fmax) / nyq)
    if not (0.0 < low < high < 1.0):
        raise ValueError(f"Invalid bandpass range: low={low} high={high} fs={fs}")
    b, a = signal.butter(int(order), [low, high], btype="band")
    return signal.filtfilt(b, a, trace)


def robust_zscore(x: np.ndarray) -> np.ndarray:
    """Standardise by median and MAD (sigma_n = 1.4826 * MAD = MAD / 0.6745), so the spikes
    themselves do not inflate the noise estimate. After this, amplitudes are in units of sigma_n."""
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med)))
    sigma = 1.4826 * mad
    if sigma < 1e-8:
        sigma = float(np.std(x))
    if sigma < 1e-8:
        sigma = 1.0
    return (x - med) / sigma


def preprocess(trace: np.ndarray, fs: float) -> np.ndarray:
    """Band-pass then robust z-score. Input: raw 1-D trace. Output: trace in units of sigma_n."""
    return robust_zscore(bandpass(np.asarray(trace, np.float64), fs))


# ---------------------------------------------------------------------- detection and extraction

def detect(trace_z: np.ndarray, fs: float,
           threshold_sigma: float = DETECT_SIGMA,
           refractory_ms: float = DETECT_REFRACTORY_MS) -> np.ndarray:
    """Threshold crossings of |trace| with a refractory hold that keeps the local extremum.

    Expects the PREPROCESSED trace (units of sigma_n), with spikes negative-going; because the
    threshold is applied to |x|, positive-going recordings work too, but flipping the trace so
    spikes go down is the convention every number in the paper uses."""
    y = np.abs(np.asarray(trace_z, dtype=np.float64))
    refractory_samples = int(max(1, round(refractory_ms / 1000.0 * fs)))
    peaks, _ = signal.find_peaks(y, height=float(threshold_sigma), distance=refractory_samples)
    return peaks.astype(np.int64)


def extract(trace_z: np.ndarray, peaks: np.ndarray,
            L: int = L, pre_frac: float = PRE_FRAC) -> Tuple[np.ndarray, np.ndarray]:
    """Fixed-length windows around `peaks` (peak at index round(L*pre_frac)), dropping peaks too
    close to either edge. Returns (windows[n, L] float32, kept_peak_indices[n] int64)."""
    trace_z = np.asarray(trace_z)
    peaks = np.asarray(peaks, dtype=np.int64)
    pre = int(round(L * pre_frac))
    post = int(L) - pre
    valid = (peaks - pre >= 0) & (peaks + post <= trace_z.shape[0])
    kept = peaks[valid]
    if kept.size == 0:
        return np.empty((0, L), dtype=np.float32), kept
    offs = np.arange(-pre, post, dtype=np.int64)
    return np.asarray(trace_z[kept[:, None] + offs[None, :]], dtype=np.float32), kept


# ---------------------------------------------------------------------- the encoder

class AE(nn.Module):
    """Symmetric fully connected autoencoder, 50 -> 256 -> 128 -> 64 -> 8, GELU throughout.
    Trained once with a plain L1 reconstruction loss; the frozen encoder is the representation."""

    def __init__(self, L: int = 50, hid: int = 256, lat: int = 8):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(L, hid), nn.GELU(), nn.Linear(hid, hid // 2), nn.GELU(),
                                 nn.Linear(hid // 2, hid // 4), nn.GELU(), nn.Linear(hid // 4, lat))
        self.dec = nn.Sequential(nn.Linear(lat, hid // 4), nn.GELU(), nn.Linear(hid // 4, hid // 2),
                                 nn.GELU(), nn.Linear(hid // 2, hid), nn.GELU(), nn.Linear(hid, L))

    def forward(self, x):
        z = self.enc(x)
        return z, self.dec(z)


def normalize(W: np.ndarray, scale: float) -> np.ndarray:
    """One corpus-wide scale, then centre at 0.5. Relative amplitude survives in the input --
    a deliberate design choice: on a single channel, amplitude carries unit identity."""
    return np.asarray(W, np.float32) * scale + 0.5


def load_encoder(model_path: str, device: str = "cpu") -> Tuple[AE, dict]:
    """Load a checkpoint and its metadata sidecar (which carries the normalisation scale)."""
    meta_path = model_path[:-3] + "_meta.json" if model_path.endswith(".pt") \
        else model_path + "_meta.json"
    with open(meta_path) as f:
        meta = json.load(f)
    net = AE(meta["L"], 256, meta["latent"]).to(device)
    net.load_state_dict(torch.load(model_path, map_location=device))
    net.eval()
    return net, meta


@torch.no_grad()
def encode(net: AE, W_normalised: np.ndarray, device: str = "cpu") -> np.ndarray:
    """Single forward pass (batching can change downstream clustering; see the module docstring)."""
    x = torch.as_tensor(np.asarray(W_normalised, np.float32), device=device)
    return net.enc(x).cpu().numpy()


# ---------------------------------------------------------------------- clustering

def _condition(X: np.ndarray, tol: float = 1e-8) -> np.ndarray:
    """Standardise, then drop numerically degenerate directions before isosplit6, which aborts on
    ill-conditioned input and runs silently on near-singular input. On a well-conditioned
    feature block this is the identity up to rotation."""
    Xs = StandardScaler().fit_transform(np.asarray(X, np.float64))
    Xc = Xs - Xs.mean(0)
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    keep = s > (s.max() * np.sqrt(tol)) if s.size else np.zeros(0, bool)
    if keep.sum() < 2:
        keep = np.zeros_like(s, bool)
        keep[:min(2, len(s))] = True
    return np.ascontiguousarray(Xc @ Vt[keep].T)


def cluster(Z: np.ndarray) -> np.ndarray:
    """ISO-SPLIT on the column-standardised latent. Deterministic; no user-facing parameters.

    (Not strictly parameter-free: isosplit6's unimodality constant alpha = 1.2 is fixed by its
    authors. It is prescribed globally, never tuned per dataset.)"""
    import isosplit6
    Zs = StandardScaler().fit_transform(np.asarray(Z))
    return np.asarray(isosplit6.isosplit6(
        np.ascontiguousarray(_condition(Zs), dtype=np.float32)), np.int64)


# ---------------------------------------------------------------------- clean-up and unit quality

def peel(lab: np.ndarray, W: np.ndarray, times: np.ndarray, fs: float) -> np.ndarray:
    """Drop the smaller-amplitude member of each within-cluster refractory-violating pair."""
    amp = np.abs(W).max(1)
    refr = PEEL_REFRAC_MS * 1e-3 * fs
    lab = lab.copy()
    for c in np.unique(lab):
        idx = np.where(lab == c)[0]
        if len(idx) < MIN_SPIKES:
            continue
        order = idx[np.argsort(times[idx])]
        drop = np.zeros(len(order), bool)
        for t in range(1, len(order)):
            if times[order[t]] - times[order[t - 1]] < refr:
                drop[t if amp[order[t]] < amp[order[t - 1]] else t - 1] = True
        lab[order[drop]] = -1
    return lab


def _quality_terms(idx, W, times, fs):
    viol_frac = refractory_violations(times[idx], fs)
    templ = W[idx].mean(0)
    noise = np.median(np.abs(W[idx] - templ)) / 0.6745 + 1e-6
    snr = np.abs(templ).max() / noise
    tc = templ - templ.mean()
    Wc = W[idx] - W[idx].mean(1, keepdims=True)
    consist = float(np.mean((Wc * tc).sum(1) /
                            np.sqrt((Wc ** 2).sum(1) * (tc ** 2).sum() + 1e-12)))
    return viol_frac, snr, consist


def refractory_violations(times_samples: np.ndarray, fs: float) -> float:
    """Fraction of inter-spike intervals below the refractory period."""
    if len(times_samples) < 3:
        return 0.0
    d = np.diff(np.sort(times_samples))
    return float(np.mean(d < PEEL_REFRAC_MS * 1e-3 * fs))


def quality(idx: np.ndarray, W: np.ndarray, times: np.ndarray, fs: float) -> float:
    """Unsupervised unit quality (Eq. 1 of the paper):
    SNR x waveform consistency x (1 - violation fraction)^2 x log(n)."""
    if len(idx) < MIN_SPIKES:
        return -1.0
    viol, snr, consist = _quality_terms(idx, W, times, fs)
    return ((1 - viol) ** 2) * snr * max(consist, 0) * np.log(len(idx))


# ---------------------------------------------------------------------- the pipeline

def sort(trace: np.ndarray, fs: float, model_path: str, device: str = "cpu",
         threshold_sigma: float = DETECT_SIGMA) -> dict:
    """Sort one raw single-channel trace, end to end.

    Returns a dict with:
        times        detected event times (samples), one per kept event
        waveforms    the 50-sample crops, in units of sigma_n
        labels       cluster label per event after the refractory peel (-1 = peeled)
        labels_raw   cluster label per event BEFORE the peel (the partition the paper's
                     benchmark tables score)
        quality      {label: unsupervised quality score}, higher is better
    """
    net, meta = load_encoder(model_path, device)
    z = preprocess(trace, fs)
    peaks = detect(z, fs, threshold_sigma)
    W, kept = extract(z, peaks, meta["L"], PRE_FRAC)
    if len(W) < MIN_SPIKES:
        raise ValueError(f"only {len(W)} events detected; nothing to sort")
    Z = encode(net, normalize(W, meta["scale"]), device)
    lab_raw = cluster(Z)
    lab = peel(lab_raw, W, kept, fs)
    q = {int(c): float(quality(np.where(lab == c)[0], W, kept, fs))
         for c in np.unique(lab) if c >= 0}
    return {"times": kept, "waveforms": W, "labels": lab, "labels_raw": lab_raw,
            "quality": q, "latent": Z, "sigma_trace": z}
