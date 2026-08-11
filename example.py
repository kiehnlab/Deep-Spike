"""End-to-end demo on a synthetic trace: three units, 60 seconds, then sort it.

No data download needed. Builds a toy single-channel recording (three units with distinct
waveforms and amplitudes on unit-variance noise), runs the full pipeline with the shipped
pretrained encoder, and prints what comes back.

    python example.py
"""
from __future__ import annotations
import numpy as np

from deepspike import sort

FS = 24_000.0
DUR_S = 60.0
MODEL = "models/plain_ae_L50_lat8_s0.pt"


def template(width_ms: float, hump: float, fs: float) -> np.ndarray:
    """A negative-going spike shape: trough plus a repolarisation hump."""
    t = np.arange(-0.6e-3, 1.2e-3, 1.0 / fs)
    w = width_ms * 1e-3
    return -np.exp(-0.5 * (t / (0.35 * w)) ** 2) + hump * np.exp(-0.5 * ((t - 0.45e-3) / w) ** 2)


def main():
    rng = np.random.default_rng(0)
    n = int(FS * DUR_S)
    trace = rng.standard_normal(n)

    units = [  # (amplitude in sigma_n, rate Hz, waveform)
        (9.0, 6.0, template(0.30, 0.35, FS)),
        (13.0, 3.0, template(0.45, 0.20, FS)),
        (6.5, 8.0, template(0.25, 0.55, FS)),
    ]
    truth = []
    for u, (amp, rate, w) in enumerate(units):
        t, times = 0.0, []
        while t < DUR_S:
            t += rng.exponential(1.0 / rate) + 0.002        # 2 ms refractory
            if t < DUR_S:
                times.append(int(t * FS))
        for s in times:
            seg = w * amp
            if s + len(seg) < n:
                trace[s:s + len(seg)] += seg
        truth.append(np.asarray(times))
        print(f"unit {u}: {len(times)} spikes at {amp:.1f} sigma_n")

    out = sort(trace, FS, MODEL)
    lab = out["labels"]
    print(f"\ndetected {len(out['times'])} events; "
          f"returned {len(out['quality'])} units after clean-up")
    for c, q in sorted(out["quality"].items(), key=lambda kv: -kv[1]):
        k = lab == c
        share = 100.0 * k.sum() / len(lab)
        amp = np.abs(out["waveforms"][k].mean(0)).max()
        print(f"  unit {c}: {k.sum():>5} events ({share:4.1f}%)  "
              f"template amplitude {amp:5.1f} sigma_n  quality {q:8.1f}")


if __name__ == "__main__":
    main()
