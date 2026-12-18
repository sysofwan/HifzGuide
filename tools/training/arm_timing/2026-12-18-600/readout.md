# #346 600-step timing readout — 2026-12-18

Both arms ran the 600-step provisional timing on cuda-dev from main `af01e3ed` (`SUKUN_MARGIN = 8`), exit 0, and consumed the same `tlog.training.v2` schedule on the 149,543-row labelled walk. `labels_sukun` ran with provisional `label_ce_weight` 1.0. The committed run files are under `control/` and `labels_sukun/` (timing, config, provenance, metrics, frame manifest, consumed rows, log); no checkpoints or audio are committed. The 200-step readout (`2026-12-18/readout.md`) stays byte-identical; its `label_ce_weight` 0.5 is void because that window is saturated (decision 2026-12-18, item 6).

Regenerate this readout from the repository root with `(cd tools && python -m training.arm_timing_readout --snapshot 2026-12-18-600)`; `tools/training/test_arm_timing_readout.py` checks it reproduces from the committed records.

## 1. Rules (decision 2026-12-18, item 3)

**Window fixed now: logged steps 500–600.** No extension, no moving it afterwards.

- **Validity:** mean sukun CE < 1.0 nat. Also report the first-half and second-half means.
- **R-b (the only stop rail):** mean paired KL gap (labels_sukun − control) ≤ 0.05, and the step-600 gap ≤ 0.08.
- **Reported only:** clipped count and |g| ratio (R-a), non-blank agreement gap, blank-ratio gap. A non-blank agreement gap > 3 points triggers an architect review before #345 signs.

## 2. Rates and step cap

Step cap = floor(0.9 × 149,543 / tlog rows per step). GPU-hours at cap = step cap / steps per second / 3600.

| arm | steps | elapsed (s) | steps/s | tlog rows/step | step cap | GPU-hours at cap |
|---|---:|---:|---:|---:|---:|---:|
| control | 600 | 961.0 | 0.624 | 8.95 | 15,040 | 6.69 |
| labels_sukun | 600 | 966.0 | 0.621 | 8.94 | 15,060 | 6.73 |

## 3. Validity: sukun CE over logged steps 500–600

Sukun CE is `label_ce_sukun`, the mean sukun-frame CE over logged rows that had sukun frames. First half = the first 5 logged rows (steps 500–540); second half = the remaining 6 logged rows (steps 550–600).

| window | logged rows | sukun CE (nats) | mean < 1.0 nat |
|---|---:|---:|:---:|
| 500–600 | 11 | 0.2702 | PASS |
| first half 500–540 | 5 | 0.2339 | — |
| second half 550–600 | 6 | 0.3005 | — |

Validity rail (mean sukun CE < 1.0 nat): PASS.

## 4. R-b (the only stop rail): paired KL gap

Gap = `labels_sukun` − `control` on the same logged step (`logit_loss`).

| check | threshold | value | result |
|---|---:|---:|:---:|
| mean paired KL gap over 500–600 (11 steps) | ≤ 0.05 | 0.1085 | FAIL |
| step-600 KL gap | ≤ 0.08 | 0.1174 | FAIL |
| R-b (both) | — | — | FAIL |

## 5. Reported only

### R-a: clipping and |g|

`clipped` is `grad_norm_preclip > max_grad_norm`; metrics log every 10 steps.

| arm | clipped logged steps (500–600) | logged steps | mean \|g\| | max \|g\| |
|---|---:|---:|---:|---:|
| control | 0 | 11 | 1.497 | 1.875 |
| labels_sukun | 2 | 11 | 3.510 | 7.757 |

- \|g\| ratio, labels_sukun / control: mean 2.345×, max 4.137×.

### Agreement and blank ratio

Gaps = labels_sukun − control in percentage points (mean over 500–600).

| metric | labels_sukun | control | gap (points) |
|---|---:|---:|---:|
| non-blank agreement | 0.8107 | 0.8565 | -4.59 |
| student blank ratio | 0.6900 | 0.6671 | +2.29 |
| teacher blank ratio | 0.6898 | 0.6898 | +0.00 |

Flag (|non-blank agreement gap| > 3 points): YES (4.59 points).

## 6. label_ce_weight (architect r13 rule) — reported only

Rule: mean KL (`logit_loss`) ÷ mean pooled label CE (`sukun_ce_loss`) over logged timing steps 500–600, rounded to 1 significant figure, clamped to [0.5, 5]. Reported only; #345 registers `label_ce_weight` 1.0. The 200-step readout's 0.5 is void (saturated window).

- mean KL over steps 500–600: 0.689184
- mean pooled label CE over steps 500–600: 0.150843
- unclamped ratio: 4.568889
- 1 significant figure: 5
- clamped `label_ce_weight`: 5

## 7. Logged steps 300–600: both arms

Control logs no label CE (`label_ce_*` are null), so per-term CE columns are `labels_sukun` only. `|g|` is `grad_norm_preclip`; metrics log every 10 steps.

| step | labels sub CE (frames) | labels sukun CE (frames) | labels blank CE (frames) | labels KL | control KL | labels kl_tlog | control kl_tlog | labels \|g\| | control \|g\| | labels clipped | control clipped |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|
| 300 | — (0) | 0.6008 (41) | 0.1858 (113) | 0.8066 | 0.6816 | 0.9079 | 0.7591 | 3.661 | 1.833 | no | no |
| 310 | — (0) | 0.3400 (12) | 0.4219 (36) | 0.7184 | 0.6020 | 0.8439 | 0.6964 | 5.269 | 1.921 | yes | no |
| 320 | — (0) | 0.4592 (15) | 0.2080 (65) | 0.9192 | 0.8226 | 1.1076 | 0.9770 | 5.908 | 1.980 | yes | no |
| 330 | — (0) | 0.5838 (41) | 0.1133 (137) | 0.6012 | 0.5125 | 0.6958 | 0.5963 | 2.602 | 1.156 | no | no |
| 340 | — (0) | 0.6328 (20) | 0.0939 (112) | 0.7502 | 0.6392 | 0.8694 | 0.7274 | 3.005 | 1.599 | no | no |
| 350 | 0.0604 (1) | 0.3563 (14) | 0.0610 (21) | 0.7582 | 0.6487 | 0.9062 | 0.7606 | 4.723 | 1.663 | no | no |
| 360 | — (0) | 0.0138 (20) | 0.1046 (54) | 0.4044 | 0.3514 | 0.4187 | 0.3620 | 2.372 | 0.963 | no | no |
| 370 | 5.3589 (1) | 0.3394 (32) | 0.1296 (126) | 0.6047 | 0.5052 | 0.7014 | 0.5703 | 3.246 | 1.731 | no | no |
| 380 | — (0) | 0.2843 (21) | 0.0959 (139) | 0.5761 | 0.4897 | 0.6820 | 0.5765 | 2.125 | 0.940 | no | no |
| 390 | — (0) | 0.2934 (16) | 0.2041 (56) | 0.8026 | 0.6907 | 0.8498 | 0.7367 | 4.396 | 1.833 | no | no |
| 400 | — (0) | 0.1462 (7) | 0.2258 (14) | 0.7673 | 0.6581 | 0.9325 | 0.7618 | 5.878 | 2.091 | yes | no |
| 410 | — (0) | 0.1363 (26) | 0.1235 (122) | 0.5155 | 0.4255 | 0.5858 | 0.4859 | 2.572 | 1.143 | no | no |
| 420 | — (0) | 0.0523 (30) | 0.0688 (92) | 0.6060 | 0.5299 | 0.6668 | 0.5719 | 2.233 | 1.361 | no | no |
| 430 | — (0) | 0.3995 (32) | 0.0988 (75) | 0.6256 | 0.5587 | 0.7049 | 0.6209 | 4.188 | 1.519 | no | no |
| 440 | — (0) | 0.3250 (13) | 0.1354 (46) | 0.5485 | 0.4717 | 0.5847 | 0.5182 | 4.367 | 1.061 | no | no |
| 450 | 0.0218 (1) | 0.0768 (9) | 0.0822 (32) | 0.7111 | 0.6300 | 0.7564 | 0.6567 | 2.471 | 1.604 | no | no |
| 460 | — (0) | 0.2356 (2) | 0.1415 (8) | 0.8074 | 0.7236 | 1.0086 | 0.8785 | 6.043 | 1.380 | yes | no |
| 470 | — (0) | 0.2055 (22) | 0.1317 (72) | 0.5689 | 0.5076 | 0.6853 | 0.6101 | 2.457 | 1.086 | no | no |
| 480 | — (0) | 0.0216 (8) | 0.0294 (29) | 0.6821 | 0.5851 | 0.7899 | 0.6713 | 1.924 | 1.258 | no | no |
| 490 | — (0) | 0.2295 (20) | 0.2474 (64) | 0.5248 | 0.4223 | 0.6290 | 0.4936 | 10.032 | 1.151 | yes | no |
| 500 | — (0) | 0.8200 (22) | 0.0728 (181) | 0.4440 | 0.3782 | 0.4927 | 0.4124 | 2.185 | 1.280 | no | no |
| 510 | — (0) | 0.1493 (9) | 0.1259 (34) | 0.6480 | 0.5615 | 0.7759 | 0.6800 | 3.431 | 1.246 | no | no |
| 520 | — (0) | 0.0563 (18) | 0.0641 (113) | 0.8574 | 0.7163 | 0.9931 | 0.7985 | 2.576 | 1.875 | no | no |
| 530 | — (0) | 0.0916 (8) | 0.2335 (35) | 0.7302 | 0.6514 | 0.8542 | 0.7380 | 5.338 | 1.540 | yes | no |
| 540 | — (0) | 0.0524 (17) | 0.0839 (102) | 0.6237 | 0.5496 | 0.6992 | 0.5702 | 2.014 | 1.791 | no | no |
| 550 | — (0) | 0.0675 (22) | 0.1225 (85) | 0.8465 | 0.6994 | 0.9884 | 0.8027 | 3.222 | 1.477 | no | no |
| 560 | — (0) | 0.0634 (8) | 0.0767 (18) | 0.8205 | 0.7196 | 0.9384 | 0.7965 | 2.528 | 1.577 | no | no |
| 570 | — (0) | 0.9715 (12) | 0.1445 (32) | 0.6613 | 0.5093 | 0.7646 | 0.5622 | 7.757 | 1.321 | yes | no |
| 580 | — (0) | 0.2258 (8) | 0.2049 (37) | 0.6415 | 0.5605 | 0.7621 | 0.6353 | 4.473 | 1.679 | no | no |
| 590 | — (0) | 0.0723 (18) | 0.0583 (51) | 0.7384 | 0.5899 | 0.8396 | 0.6463 | 2.340 | 1.417 | no | no |
| 600 | — (0) | 0.4023 (33) | 0.1528 (139) | 0.5696 | 0.4522 | 0.6294 | 0.4819 | 2.747 | 1.262 | no | no |
