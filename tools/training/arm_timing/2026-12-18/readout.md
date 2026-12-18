# #346 200-step timing readout — 2026-12-18

Both arms ran the 200-step timing gate on cuda-dev from main `05ce6ff0`, exit 0, and consumed the same `tlog.training.v2` schedule on the 149,543-row labelled walk. `labels_sukun` ran with provisional `label_ce_weight` 1.0. The committed run files are under `control/` and `labels_sukun/` (timing, config, provenance, metrics, frame manifest, consumed rows, log); no checkpoints or audio are committed.

Regenerate this readout from the repository root with `(cd tools && python -m training.arm_timing_readout)`; `tools/training/test_arm_timing_readout.py` checks it reproduces from the committed records.

## 1. Rates and step cap

Step cap = floor(0.9 × 149,543 / tlog rows per step). GPU-hours at cap = step cap / steps per second / 3600.

| arm | steps | elapsed (s) | steps/s | tlog rows/step | step cap | GPU-hours at cap |
|---|---:|---:|---:|---:|---:|---:|
| control | 200 | 358.0 | 0.559 | 9.07 | 14,838 | 7.38 |
| labels_sukun | 200 | 356.2 | 0.562 | 9.07 | 14,838 | 7.34 |

## 2. labels_sukun label CE and KL

KL means are plain means over logged train-step rows (every 10 steps). Per-term label CE is the mean over logged rows that had frames of that kind, with the frame total over the window in parentheses; pooled CE is `sukun_ce_loss`, the frame-weighted label CE the objective optimises.

### KL over logged steps

| arm | window | logged rows | KL (logit_loss) | kl_tlog | kl_tadabur |
|---|---|---:|---:|---:|---:|
| control | 10–200 | 20 | 0.7700 | 0.9107 | 0.3301 |
| control | 100–200 | 11 | 0.6621 | 0.7868 | 0.2540 |
| labels_sukun | 10–200 | 20 | 0.8353 | 0.9929 | 0.3682 |
| labels_sukun | 100–200 | 11 | 0.7616 | 0.9093 | 0.3165 |

### labels_sukun per-term label CE

| window | sub CE (frames) | sukun CE (frames) | blank CE (frames) | pooled CE |
|---|---:|---:|---:|---:|
| 10–200 | 8.7072 (3) | 28.7236 (433) | 0.1209 (1687) | 6.4622 |
| 100–200 | 8.7072 (3) | 27.6847 (258) | 0.1234 (950) | 6.3100 |

### Logged steps 100–200: labels_sukun next to control

| step | labels sub CE (frames) | labels sukun CE (frames) | labels blank CE (frames) | labels KL | control KL | labels kl_tlog | control kl_tlog | labels \|g\| | clipped |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 100 | — (0) | 29.5404 (22) | 0.2387 (58) | 0.7020 | 0.6652 | 0.8461 | 0.7957 | 16.929 | yes |
| 110 | — (0) | 29.6259 (29) | 0.1237 (94) | 0.9163 | 0.8641 | 1.0629 | 1.0098 | 12.633 | yes |
| 120 | — (0) | 29.1961 (16) | 0.0425 (99) | 0.7247 | 0.6629 | 0.8970 | 0.8176 | 9.575 | yes |
| 130 | — (0) | 29.4708 (11) | 0.0826 (52) | 0.9577 | 0.8597 | 1.2144 | 1.0868 | 8.583 | yes |
| 140 | 11.7719 (1) | 28.9756 (7) | 0.1541 (15) | 0.8787 | 0.7906 | 1.1123 | 0.9931 | 18.977 | yes |
| 150 | — (0) | 28.1993 (14) | 0.0917 (39) | 0.7933 | 0.7077 | 0.9228 | 0.8107 | 21.287 | yes |
| 160 | 5.6424 (2) | 27.8796 (27) | 0.2033 (125) | 0.5667 | 0.5070 | 0.6121 | 0.5346 | 13.949 | yes |
| 170 | — (0) | 27.4033 (20) | 0.1346 (66) | 0.6368 | 0.5951 | 0.7809 | 0.7224 | 18.784 | yes |
| 180 | — (0) | 26.3775 (18) | 0.1025 (80) | 0.6501 | 0.5592 | 0.7553 | 0.6490 | 18.068 | yes |
| 190 | — (0) | 25.2366 (40) | 0.1259 (119) | 0.7295 | 0.5185 | 0.8199 | 0.5690 | 28.062 | yes |
| 200 | — (0) | 22.6260 (54) | 0.0582 (203) | 0.8217 | 0.5534 | 0.9784 | 0.6659 | 31.323 | yes |

Is sukun CE falling? Yes. From step 10 to 200: 30.0770 → 22.6260 nats (-7.4510, -24.8%). In steps 100–200: 29.5404 at step 100 → 22.6260 at step 200 (-6.9144, -23.4%); ordinary least-squares slope over the 11 logged rows: -0.0598 nats/step.

## 3. label_ce_weight (architect r13 rule)

Rule: mean KL (`logit_loss`) ÷ mean pooled label CE (`sukun_ce_loss`) over logged timing steps 100–200, rounded to 1 significant figure, clamped to [0.5, 5].

- mean KL over steps 100–200: 0.761584
- mean pooled label CE over steps 100–200: 6.310015
- unclamped ratio: 0.120694
- 1 significant figure: 0.1
- clamped `label_ce_weight`: 0.5

## 4. Grad-norm clipping

Metrics log every 10 steps. Counts and maxima below cover those logged steps only (steps 10–200); `clipped` is `grad_norm_preclip > max_grad_norm`.

| arm | max_grad_norm | clipped logged steps | logged steps | max logged \|g\| |
|---|---:|---:|---:|---:|
| control | 5 | 0 | 20 | 2.438 |
| labels_sukun | 5 | 20 | 20 | 31.323 |
