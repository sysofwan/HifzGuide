# #346 launch readout — 600-step non-provisional timing pair

Control (43-class, no labels) and labels_sukun (44-class, `label_ce_weight` 0.25), 600 timed steps each; seed 9494, commit `fd99163b7b3d0ba8a9a291b31051df4d0b704c78`.

## 1. Rates and launch steps

Step cap = floor(0.9 × 149,543 / tlog rows per step). Launch steps = min over arms.

| arm | timed steps | elapsed (s) | steps/s | tlog rows/step | step cap | projected GPU-h |
|---|---:|---:|---:|---:|---:|---:|
| control | 600 | 930.0 | 0.645 | 8.94 | 15,060 | 6.48 |
| labels_sukun | 600 | 925.0 | 0.649 | 8.94 | 15,060 | 6.45 |

Launch steps = min(15,060, 15,060) = 15,060.
Projected GPU-hours per arm at 15,060 steps: control 6.48, labels_sukun 6.45. Budget 4–12 GPU-h per arm: PASS.

## 2. Validity: sukun CE over logged steps 500–600

| metric | value | threshold | result |
|---|---:|---:|:---:|
| mean sukun CE (labels_sukun) | 0.3460 | < 1.0 nat | PASS |

## 3. R-b (stop rail): paired KL gap

Gap = `labels_sukun` − `control` on the same logged step (`logit_loss`).

| check | threshold | value | result |
|---|---:|---:|:---:|
| mean paired KL gap over 500–600 (11 steps) | ≤ 0.05 | 0.0279 | PASS |
| step-600 KL gap | ≤ 0.08 | 0.0204 | PASS |
| R-b (both) | — | — | PASS |

## 4. Haraka check (stop rail, control only)

Control haraka agreement on tlog: logged steps 10–100 vs 500–600.

| window | same haraka | wrong haraka |
|---|---:|---:|
| 10–100 | 0.8383 | 0.0231 |
| 500–600 | 0.8890 | 0.0114 |

Rail verdict: PASS

## 5. Reported only

### R-a: clipping and |g|

`clipped` is `grad_norm_preclip > max_grad_norm`; metrics log every 10 steps.

| arm | clipped logged steps (500–600) | logged steps | mean \|g\| | max \|g\| |
|---|---:|---:|---:|---:|
| control | 0 | 11 | 1.497 | 1.875 |
| labels_sukun | 0 | 11 | 1.951 | 3.587 |

- \|g\| ratio, labels_sukun / control: mean 1.304×, max 1.913×.

### Agreement and blank ratio

Gaps = labels_sukun − control in percentage points (mean over 500–600).

| metric | labels_sukun | control | gap (points) |
|---|---:|---:|---:|
| non-blank agreement | 0.8429 | 0.8565 | -1.36 |
| student blank ratio | 0.6737 | 0.6671 | +0.66 |
| teacher blank ratio | 0.6898 | 0.6898 | +0.00 |

Flag (|non-blank agreement gap| > 3 points): NO (1.36 points).

## 6. Overall

Overall: PASS — every stop rail passed.
