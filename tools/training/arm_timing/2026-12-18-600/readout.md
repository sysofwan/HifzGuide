# #346 600-step timing readout — 2026-12-18

| weight | validity | mean gap | step-600 gap | R-b | agreement gap (points) | sukun CE |
|---:|:---:|---:|---:|:---:|---:|---:|
| 1.0 | PASS | 0.1085 | 0.1174 | FAIL | -4.59 | 0.2702 |
| 0.5 | PASS | 0.0623 | 0.0528 | FAIL | -2.66 | 0.2987 |
| 0.25 | PASS | 0.0279 | 0.0204 | PASS | -1.36 | 0.3460 |

Both arms ran the 600-step provisional timing on cuda-dev from main `af01e3ed` (`SUKUN_MARGIN = 8`), exit 0, and consumed the same `tlog.training.v2` schedule on the 149,543-row labelled walk. `labels_sukun` ran with provisional `label_ce_weight` 1.0. The committed run files are under `control/` and `labels_sukun/` (timing, config, provenance, metrics, frame manifest, consumed rows, log); no checkpoints or audio are committed. The 200-step readout (`2026-12-18/readout.md`) stays byte-identical; its `label_ce_weight` 0.5 is void because that window is saturated (decision 2026-12-18, item 6). A branch-4 re-timing of `labels_sukun` at provisional `label_ce_weight` 0.5 is committed under `labels_sukun_w05/` and evaluated in §8 against the same control run; the w=0.25 diagnostic is committed under `labels_sukun_w025/` and evaluated in §9.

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

Rule: mean KL (`logit_loss`) ÷ mean pooled label CE (`sukun_ce_loss`) over logged timing steps 500–600, rounded to 1 significant figure, clamped to [0.5, 5]. Reported only. The 200-step readout's 0.5 is void (saturated window).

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

## 8. Evaluation at label_ce_weight 0.5 (labels_sukun_w05, same control run)

Section 1 rules apply unchanged. Control is the same committed control run; `labels_sukun_w05` ran the 600-step provisional timing at `label_ce_weight` 0.5.

### 8.1 Rates and step cap

Step cap = floor(0.9 × 149,543 / tlog rows per step). GPU-hours at cap = step cap / steps per second / 3600.

| arm | steps | elapsed (s) | steps/s | tlog rows/step | step cap | GPU-hours at cap |
|---|---:|---:|---:|---:|---:|---:|
| control | 600 | 961.0 | 0.624 | 8.95 | 15,040 | 6.69 |
| labels_sukun_w05 | 600 | 983.8 | 0.610 | 8.94 | 15,060 | 6.86 |

### 8.2 Validity: sukun CE over logged steps 500–600

Sukun CE is `label_ce_sukun`, the mean sukun-frame CE over logged rows that had sukun frames. First half = the first 5 logged rows (steps 500–540); second half = the remaining 6 logged rows (steps 550–600).

| window | logged rows | sukun CE (nats) | mean < 1.0 nat |
|---|---:|---:|:---:|
| 500–600 | 11 | 0.2987 | PASS |
| first half 500–540 | 5 | 0.2815 | — |
| second half 550–600 | 6 | 0.3130 | — |

Validity rail (mean sukun CE < 1.0 nat): PASS.

### 8.3 R-b (the only stop rail): paired KL gap

Gap = `labels_sukun_w05` − `control` on the same logged step (`logit_loss`).

| check | threshold | value | result |
|---|---:|---:|:---:|
| mean paired KL gap over 500–600 (11 steps) | ≤ 0.05 | 0.0623 | FAIL |
| step-600 KL gap | ≤ 0.08 | 0.0528 | PASS |
| R-b (both) | — | — | FAIL |

### 8.4 Reported only

#### R-a: clipping and |g|

`clipped` is `grad_norm_preclip > max_grad_norm`; metrics log every 10 steps.

| arm | clipped logged steps (500–600) | logged steps | mean \|g\| | max \|g\| |
|---|---:|---:|---:|---:|
| control | 0 | 11 | 1.497 | 1.875 |
| labels_sukun_w05 | 1 | 11 | 2.535 | 5.847 |

- \|g\| ratio, labels_sukun_w05 / control: mean 1.693×, max 3.118×.

#### Agreement and blank ratio

Gaps = labels_sukun_w05 − control in percentage points (mean over 500–600).

| metric | labels_sukun_w05 | control | gap (points) |
|---|---:|---:|---:|
| non-blank agreement | 0.8299 | 0.8565 | -2.66 |
| student blank ratio | 0.6804 | 0.6671 | +1.33 |
| teacher blank ratio | 0.6898 | 0.6898 | +0.00 |

Flag (|non-blank agreement gap| > 3 points): NO (2.66 points).

### 8.5 label_ce_weight (architect r13 rule) — reported only

Rule: mean KL (`logit_loss`) ÷ mean pooled label CE (`sukun_ce_loss`) over logged timing steps 500–600, rounded to 1 significant figure, clamped to [0.5, 5]. Reported only.

- mean KL over steps 500–600: 0.642993
- mean pooled label CE over steps 500–600: 0.172035
- unclamped ratio: 3.737559
- 1 significant figure: 4
- clamped `label_ce_weight`: 4

### 8.6 Logged steps 300–600: labels_sukun_w05 against the same control

Control logs no label CE (`label_ce_*` are null), so per-term CE columns are `labels_sukun_w05` only. `|g|` is `grad_norm_preclip`; metrics log every 10 steps.

| step | w05 sub CE (frames) | w05 sukun CE (frames) | w05 blank CE (frames) | w05 KL | control KL | w05 kl_tlog | control kl_tlog | w05 \|g\| | control \|g\| | w05 clipped | control clipped |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|
| 300 | — (0) | 0.8059 (41) | 0.2026 (113) | 0.7687 | 0.6816 | 0.8663 | 0.7591 | 2.758 | 1.833 | no | no |
| 310 | — (0) | 0.5496 (12) | 0.5228 (36) | 0.6627 | 0.6020 | 0.7788 | 0.6964 | 3.302 | 1.921 | no | no |
| 320 | — (0) | 0.6270 (15) | 0.1935 (65) | 0.8695 | 0.8226 | 1.0394 | 0.9770 | 3.089 | 1.980 | no | no |
| 330 | — (0) | 0.6973 (41) | 0.1497 (137) | 0.5644 | 0.5125 | 0.6539 | 0.5963 | 1.766 | 1.156 | no | no |
| 340 | — (0) | 0.7498 (20) | 0.1034 (112) | 0.7030 | 0.6392 | 0.8091 | 0.7274 | 2.129 | 1.599 | no | no |
| 350 | 0.0762 (1) | 0.2502 (14) | 0.0944 (21) | 0.7161 | 0.6487 | 0.8496 | 0.7606 | 2.902 | 1.663 | no | no |
| 360 | — (0) | 0.0236 (20) | 0.1356 (54) | 0.3790 | 0.3514 | 0.3936 | 0.3620 | 1.929 | 0.963 | no | no |
| 370 | 6.4482 (1) | 0.4133 (32) | 0.1533 (126) | 0.5726 | 0.5052 | 0.6642 | 0.5703 | 2.289 | 1.731 | no | no |
| 380 | — (0) | 0.4279 (21) | 0.1194 (139) | 0.5424 | 0.4897 | 0.6406 | 0.5765 | 1.544 | 0.940 | no | no |
| 390 | — (0) | 0.2647 (16) | 0.2579 (56) | 0.7569 | 0.6907 | 0.7944 | 0.7367 | 3.290 | 1.833 | no | no |
| 400 | — (0) | 0.0864 (7) | 0.2828 (14) | 0.7258 | 0.6581 | 0.8668 | 0.7618 | 3.916 | 2.091 | no | no |
| 410 | — (0) | 0.2947 (26) | 0.1386 (122) | 0.4646 | 0.4255 | 0.5286 | 0.4859 | 1.835 | 1.143 | no | no |
| 420 | — (0) | 0.0555 (30) | 0.0997 (92) | 0.5715 | 0.5299 | 0.6299 | 0.5719 | 1.811 | 1.361 | no | no |
| 430 | — (0) | 0.4427 (32) | 0.1145 (75) | 0.5850 | 0.5587 | 0.6631 | 0.6209 | 2.397 | 1.519 | no | no |
| 440 | — (0) | 0.4579 (13) | 0.1653 (46) | 0.5193 | 0.4717 | 0.5543 | 0.5182 | 2.423 | 1.061 | no | no |
| 450 | 0.0204 (1) | 0.1006 (9) | 0.0916 (32) | 0.6831 | 0.6300 | 0.7205 | 0.6567 | 2.018 | 1.604 | no | no |
| 460 | — (0) | 0.1566 (2) | 0.1406 (8) | 0.7680 | 0.7236 | 0.9482 | 0.8785 | 2.971 | 1.380 | no | no |
| 470 | — (0) | 0.2412 (22) | 0.1495 (72) | 0.5261 | 0.5076 | 0.6379 | 0.6101 | 1.815 | 1.086 | no | no |
| 480 | — (0) | 0.0161 (8) | 0.0425 (29) | 0.6538 | 0.5851 | 0.7511 | 0.6713 | 1.745 | 1.258 | no | no |
| 490 | — (0) | 0.2822 (20) | 0.2684 (64) | 0.4826 | 0.4223 | 0.5641 | 0.4936 | 4.963 | 1.151 | no | no |
| 500 | — (0) | 0.8591 (22) | 0.0810 (181) | 0.4239 | 0.3782 | 0.4603 | 0.4124 | 1.829 | 1.280 | no | no |
| 510 | — (0) | 0.2557 (9) | 0.1201 (34) | 0.6088 | 0.5615 | 0.7326 | 0.6800 | 2.244 | 1.246 | no | no |
| 520 | — (0) | 0.0855 (18) | 0.0827 (113) | 0.7931 | 0.7163 | 0.9096 | 0.7985 | 2.359 | 1.875 | no | no |
| 530 | — (0) | 0.1750 (8) | 0.2331 (35) | 0.6926 | 0.6514 | 0.8083 | 0.7380 | 2.789 | 1.540 | no | no |
| 540 | — (0) | 0.0323 (17) | 0.1122 (102) | 0.5671 | 0.5496 | 0.6222 | 0.5702 | 1.734 | 1.791 | no | no |
| 550 | — (0) | 0.1316 (22) | 0.1494 (85) | 0.7815 | 0.6994 | 0.9100 | 0.8027 | 2.034 | 1.477 | no | no |
| 560 | — (0) | 0.0979 (8) | 0.0901 (18) | 0.7991 | 0.7196 | 0.9019 | 0.7965 | 1.998 | 1.577 | no | no |
| 570 | — (0) | 0.7905 (12) | 0.1804 (32) | 0.5971 | 0.5093 | 0.6836 | 0.5622 | 5.847 | 1.321 | yes | no |
| 580 | — (0) | 0.2671 (8) | 0.2290 (37) | 0.6126 | 0.5605 | 0.7228 | 0.6353 | 3.142 | 1.679 | no | no |
| 590 | — (0) | 0.1371 (18) | 0.0720 (51) | 0.6921 | 0.5899 | 0.7779 | 0.6463 | 1.897 | 1.417 | no | no |
| 600 | — (0) | 0.4539 (33) | 0.2172 (139) | 0.5050 | 0.4522 | 0.5601 | 0.4819 | 2.009 | 1.262 | no | no |

## 9. Evaluation at label_ce_weight 0.25 (labels_sukun_w025, same control run)

Section 1 rules apply unchanged. Control is the same committed control run; `labels_sukun_w025` ran the 600-step provisional timing at `label_ce_weight` 0.25.

### 9.1 Rates and step cap

Step cap = floor(0.9 × 149,543 / tlog rows per step). GPU-hours at cap = step cap / steps per second / 3600.

| arm | steps | elapsed (s) | steps/s | tlog rows/step | step cap | GPU-hours at cap |
|---|---:|---:|---:|---:|---:|---:|
| control | 600 | 961.0 | 0.624 | 8.95 | 15,040 | 6.69 |
| labels_sukun_w025 | 600 | 969.1 | 0.619 | 8.94 | 15,060 | 6.76 |

### 9.2 Validity: sukun CE over logged steps 500–600

Sukun CE is `label_ce_sukun`, the mean sukun-frame CE over logged rows that had sukun frames. First half = the first 5 logged rows (steps 500–540); second half = the remaining 6 logged rows (steps 550–600).

| window | logged rows | sukun CE (nats) | mean < 1.0 nat |
|---|---:|---:|:---:|
| 500–600 | 11 | 0.3460 | PASS |
| first half 500–540 | 5 | 0.3128 | — |
| second half 550–600 | 6 | 0.3736 | — |

Validity rail (mean sukun CE < 1.0 nat): PASS.

### 9.3 R-b (the only stop rail): paired KL gap

Gap = `labels_sukun_w025` − `control` on the same logged step (`logit_loss`).

| check | threshold | value | result |
|---|---:|---:|:---:|
| mean paired KL gap over 500–600 (11 steps) | ≤ 0.05 | 0.0279 | PASS |
| step-600 KL gap | ≤ 0.08 | 0.0204 | PASS |
| R-b (both) | — | — | PASS |

### 9.4 Reported only

#### R-a: clipping and |g|

`clipped` is `grad_norm_preclip > max_grad_norm`; metrics log every 10 steps.

| arm | clipped logged steps (500–600) | logged steps | mean \|g\| | max \|g\| |
|---|---:|---:|---:|---:|
| control | 0 | 11 | 1.497 | 1.875 |
| labels_sukun_w025 | 0 | 11 | 1.951 | 3.587 |

- \|g\| ratio, labels_sukun_w025 / control: mean 1.304×, max 1.913×.

#### Agreement and blank ratio

Gaps = labels_sukun_w025 − control in percentage points (mean over 500–600).

| metric | labels_sukun_w025 | control | gap (points) |
|---|---:|---:|---:|
| non-blank agreement | 0.8429 | 0.8565 | -1.36 |
| student blank ratio | 0.6737 | 0.6671 | +0.66 |
| teacher blank ratio | 0.6898 | 0.6898 | +0.00 |

Flag (|non-blank agreement gap| > 3 points): NO (1.36 points).

### 9.5 label_ce_weight (architect r13 rule) — reported only

Rule: mean KL (`logit_loss`) ÷ mean pooled label CE (`sukun_ce_loss`) over logged timing steps 500–600, rounded to 1 significant figure, clamped to [0.5, 5]. Reported only.

- mean KL over steps 500–600: 0.608578
- mean pooled label CE over steps 500–600: 0.202777
- unclamped ratio: 3.001215
- 1 significant figure: 3
- clamped `label_ce_weight`: 3

### 9.6 Logged steps 300–600: labels_sukun_w025 against the same control

Control logs no label CE (`label_ce_*` are null), so per-term CE columns are `labels_sukun_w025` only. `|g|` is `grad_norm_preclip`; metrics log every 10 steps.

| step | w025 sub CE (frames) | w025 sukun CE (frames) | w025 blank CE (frames) | w025 KL | control KL | w025 kl_tlog | control kl_tlog | w025 \|g\| | control \|g\| | w025 clipped | control clipped |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|
| 300 | — (0) | 1.1136 (41) | 0.1839 (113) | 0.7207 | 0.6816 | 0.8123 | 0.7591 | 2.163 | 1.833 | no | no |
| 310 | — (0) | 1.1548 (12) | 0.5707 (36) | 0.6241 | 0.6020 | 0.7343 | 0.6964 | 2.447 | 1.921 | no | no |
| 320 | — (0) | 0.9424 (15) | 0.2178 (65) | 0.8394 | 0.8226 | 0.9980 | 0.9770 | 2.349 | 1.980 | no | no |
| 330 | — (0) | 0.8859 (41) | 0.1756 (137) | 0.5412 | 0.5125 | 0.6286 | 0.5963 | 1.429 | 1.156 | no | no |
| 340 | — (0) | 0.9263 (20) | 0.1202 (112) | 0.6652 | 0.6392 | 0.7608 | 0.7274 | 1.813 | 1.599 | no | no |
| 350 | 0.0974 (1) | 0.2618 (14) | 0.1572 (21) | 0.6817 | 0.6487 | 0.8035 | 0.7606 | 1.897 | 1.663 | no | no |
| 360 | — (0) | 0.0305 (20) | 0.1556 (54) | 0.3654 | 0.3514 | 0.3777 | 0.3620 | 1.492 | 0.963 | no | no |
| 370 | 5.7111 (1) | 0.5590 (32) | 0.1704 (126) | 0.5486 | 0.5052 | 0.6291 | 0.5703 | 1.963 | 1.731 | no | no |
| 380 | — (0) | 0.4733 (21) | 0.1484 (139) | 0.5170 | 0.4897 | 0.6095 | 0.5765 | 1.280 | 0.940 | no | no |
| 390 | — (0) | 0.2486 (16) | 0.3138 (56) | 0.7210 | 0.6907 | 0.7528 | 0.7367 | 2.615 | 1.833 | no | no |
| 400 | — (0) | 0.1056 (7) | 0.3200 (14) | 0.6925 | 0.6581 | 0.8135 | 0.7618 | 2.796 | 2.091 | no | no |
| 410 | — (0) | 0.3605 (26) | 0.1678 (122) | 0.4417 | 0.4255 | 0.5030 | 0.4859 | 1.364 | 1.143 | no | no |
| 420 | — (0) | 0.0918 (30) | 0.1083 (92) | 0.5464 | 0.5299 | 0.6008 | 0.5719 | 1.511 | 1.361 | no | no |
| 430 | — (0) | 0.4504 (32) | 0.1270 (75) | 0.5618 | 0.5587 | 0.6305 | 0.6209 | 1.756 | 1.519 | no | no |
| 440 | — (0) | 0.7118 (13) | 0.2138 (46) | 0.4924 | 0.4717 | 0.5313 | 0.5182 | 1.493 | 1.061 | no | no |
| 450 | 0.0374 (1) | 0.1284 (9) | 0.0827 (32) | 0.6587 | 0.6300 | 0.6947 | 0.6567 | 1.692 | 1.604 | no | no |
| 460 | — (0) | 0.3635 (2) | 0.1918 (8) | 0.7441 | 0.7236 | 0.9118 | 0.8785 | 2.189 | 1.380 | no | no |
| 470 | — (0) | 0.2787 (22) | 0.1627 (72) | 0.5150 | 0.5076 | 0.6238 | 0.6101 | 1.384 | 1.086 | no | no |
| 480 | — (0) | 0.0157 (8) | 0.0614 (29) | 0.6166 | 0.5851 | 0.7071 | 0.6713 | 1.475 | 1.258 | no | no |
| 490 | — (0) | 0.3107 (20) | 0.2645 (64) | 0.4540 | 0.4223 | 0.5207 | 0.4936 | 3.008 | 1.151 | no | no |
| 500 | — (0) | 0.8400 (22) | 0.0875 (181) | 0.3959 | 0.3782 | 0.4264 | 0.4124 | 1.562 | 1.280 | no | no |
| 510 | — (0) | 0.3507 (9) | 0.1406 (34) | 0.5862 | 0.5615 | 0.7078 | 0.6800 | 1.715 | 1.246 | no | no |
| 520 | — (0) | 0.0955 (18) | 0.1047 (113) | 0.7617 | 0.7163 | 0.8663 | 0.7985 | 2.085 | 1.875 | no | no |
| 530 | — (0) | 0.2462 (8) | 0.2633 (35) | 0.6674 | 0.6514 | 0.7682 | 0.7380 | 2.069 | 1.540 | no | no |
| 540 | — (0) | 0.0314 (17) | 0.1406 (102) | 0.5422 | 0.5496 | 0.5817 | 0.5702 | 1.622 | 1.791 | no | no |
| 550 | — (0) | 0.2010 (22) | 0.1737 (85) | 0.7400 | 0.6994 | 0.8592 | 0.8027 | 1.757 | 1.477 | no | no |
| 560 | — (0) | 0.0907 (8) | 0.1224 (18) | 0.7460 | 0.7196 | 0.8320 | 0.7965 | 1.719 | 1.577 | no | no |
| 570 | — (0) | 1.0600 (12) | 0.2262 (32) | 0.5636 | 0.5093 | 0.6297 | 0.5622 | 3.587 | 1.321 | no | no |
| 580 | — (0) | 0.2614 (8) | 0.2386 (37) | 0.5773 | 0.5605 | 0.6699 | 0.6353 | 2.181 | 1.679 | no | no |
| 590 | — (0) | 0.1687 (18) | 0.0923 (51) | 0.6416 | 0.5899 | 0.7078 | 0.6463 | 1.625 | 1.417 | no | no |
| 600 | — (0) | 0.4599 (33) | 0.2471 (139) | 0.4726 | 0.4522 | 0.5181 | 0.4819 | 1.544 | 1.262 | no | no |
