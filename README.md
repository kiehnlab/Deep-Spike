# Deep-Spike

The SpikeVault data is published at https://sid.erda.dk/sharelink/FXbopEQZlB

An unsupervised pipeline for single-channel spike sorting. This repository contains the complete
method described in the paper — nothing more.

```
band-pass → robust z-score → threshold detection → 50-sample crops
→ frozen autoencoder latent (8-D) → ISO-SPLIT → refractory peel → unit quality score
```

One learned component (a plain autoencoder, pretrained once on unlabelled events and then frozen),
one user-facing parameter (the detection threshold, 4.5 σₙ), no labels or simulator anywhere.
Pretraining takes ~75 s on one consumer GPU; sorting needs no GPU at all.

## Install

```
pip install -r requirements.txt
```

(`isosplit6` is the reference ISO-SPLIT implementation; everything else is standard.)

## Quick start

```python
import numpy as np
from deepspike import sort

trace = np.load("my_recording.npy")          # raw 1-D single-channel trace
out = sort(trace, fs=24000.0, model_path="models/plain_ae_L50_lat8_s0.pt")

out["times"]      # detected event times (samples)
out["labels"]     # unit label per event (-1 = removed by the refractory peel)
out["quality"]    # {unit: unsupervised quality score}, higher is better
```

Or run the self-contained demo (synthetic trace, no data needed):

```
python example.py
```

To pretrain the encoder on your own corpus (a `.npy` of detected 50-sample events, as produced by
`deepspike.detect` + `deepspike.extract`):

```
python train.py my_events.npy my_model.pt
```

## Files

| path | what it is |
|---|---|
| `deepspike/core.py` | the entire method, with every deployed constant |
| `models/plain_ae_L50_lat8_s0.pt` | the pretrained encoder used for every result in the paper (434 KB) |
| `train.py` | the pretraining recipe (plain L1, Adam 2e-4, 40 epochs) |
| `example.py` | end-to-end demo on a synthetic trace |
| `results/` | per-recording numbers behind every table and figure in the paper |

