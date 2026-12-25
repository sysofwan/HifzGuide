# Clean-tlog freeze record

Rendered from `docs/clean-tlog-freeze.json`; do not edit by hand.

Record: docs/clean-tlog-freeze.json, SHA-256 2a414be1318381566411736af90282e629cddde31ddcf19e0596a8891d673962

## H1

Prereg §5.1 and §6; fresh-slices amendment §6.

Feasibility (reported only): P(upper < 1.00 | true ratio 0.80) = 1.0000; ratio at 85% power = 0.7813

{"bar_point": 0.8, "bar_upper": 1.0, "se_confirm_1_projected": 0.018077031672495136, "se_look": 0.025044209948871455}

## G1

Prereg §5.2 and amendment A3.

{"blocks": 0, "cells": ["consonant", "shaddah", "skipped", "unrecorded"], "listening_minutes": null, "margin_pts": -15, "n": 42, "owner_amendment": null, "p_10": 0.7294446706405034, "p_15": 0.9710663261672398, "se_binomial": 0.038893339450360206, "se_bootstrap": 0.033905153717005254, "se_used": 0.038893339450360206, "stop_reason": "power", "x": 40}

## G2

Prereg §6 and amendment A4.

{"margin_pts": -15, "n_mid_word": 165, "p_pass": 0.8613742636158673, "planning_discordant_per_100": 40}

## G3

Prereg §5.2, §6 and amendment A6; owner approval 2026-12-24.

The gated values use the own-set gap and the both-graded paired SE (own_set, both_graded). The SE's draw universe is the surahs both models grade only: a surah-cluster bootstrap over those surahs, not all surahs (the readout keeps the full cluster universe). Reported both-graded lines, never gated: gap -0.0550 pts, m3 0.1398 pts.

{"gap_basis": "own_set", "gap_pts": 0.33251928199411684, "gap_pts_both_graded": -0.055039974104042697, "m3_pts": 0.5273583670900995, "m3_pts_both_graded": 0.13979911099194003, "p_pass": 0.9999999999999964, "se3": 0.05412196808221742, "se3_basis": "both_graded", "se3_look": 0.07498144363820124}

## G6

Prereg §5.2 G6 and §6 line 289. The signed text is silent on qdat's cluster; principal r12 §4 fixes it to the reciter.

{"items": 1505, "margin_per_1000": 12.62137104696532, "p_pass": 0.8508300496690185, "reciters": 161, "se_per_1000": 4.2071236823217735}

## G8

Prereg §5.2 and §6; read from docs/substitution-sizing.json.

{"demoted": false, "demotion_reason": null, "discordant": 19, "h448_look_rate": 39.900249376558605, "margin": 25.523940359326193, "p_pass": 0.9494974165258963, "se_confirm_1": 7.089983433146164, "se_look": 9.822576894850584}

## G9

Prereg §5.2 and §6; read from docs/substitution-sizing.json.

{"demoted": false, "demotion_reason": null, "discordant": 520, "h448_look_rate": 7.939685081398452, "margin": 1.4316049216086246, "p_pass": 0.9494974165258963, "se_confirm_1": 0.3976680337801735, "se_look": 0.5509356795064414}

## X1

Prereg §5.3 and §6.

{"discordant_base_h448": 8, "engine": "site_outcomes", "k": 3, "p_pass": 0.85546875, "sites": "first_n_mid_word_kept_drop"}

## S1

Prereg §5.3 line 240-248 and §6; the harness engine (principal r12 §5).

S1's population is a word-level upper bound; the readout counts it the same way.
The population is under 20 items: this ceiling is reported-only.

{"ceiling_items": 0, "demoted": true, "engine": "harness", "population_n": 8}

## S3

Prereg §5.3 and §6; owner approval 2026-12-24.

The unseen-slot count is a projection: look_count 1528 projects to 2932 confirm.1 slots (fresh_look_gating_scaled).

{"basis": "fresh_look_gating_scaled", "cases": ["mid_word", "wasl_final", "sakt"], "demoted": false, "engine": "site_outcomes", "look_count": 1528, "unseen_slots": 2932}

## S4

Prereg §5.3 and amendment A4.

{"ceiling_sites": 8, "n": 165}

## A8

Amendment 1 A8.

{"h448_check_sites": 443, "lists": {"letter_swap": {"clips": 44, "sha256": "0da76bdcdbb7da5fdb32252145f4b20b39f368c7c294f485c7714f19d22fc23f", "sites": 45}, "mushaf_letter": {"clips": 355, "sha256": "05bc1986fae6fc54b20d30ef29085e51cd203e35222818854ae3b75498bc486d", "sites": 364}, "shaddah_as_prescribed": {"clips": 41, "sha256": "da48d572eac3fa090e936b5fd0d822f13c18b4d60f59f4f970c82b1f197f2eb5", "sites": 42}, "shaddah_not_prescribed": {"clips": 18, "sha256": "691dc4ef3cf9ea596e20e0ff714c61a55b236474aee6cbe976e376de406b3328", "sites": 22}}}

## G7

Prereg §5.2 G7.

{"excluded_words_from": ["truth_panel_verdicts", "look_mistake_verdicts"], "sample_size": 100, "seed": "clean-tlog-catch-loss-2026-12"}

## flag_cause_split

Prereg §6 and disclosure 5.

Graded at 028bc513: other_consonant_only 69.4%, tashkeel_only 7.6%, h448-only words 4,454 (other_consonant_only 3,336).
Anchor at the pin 18d300b4 (no bar reads it): 7,202 h448 flags, other_consonant_only 69.1%, tashkeel_only 7.8%, h448-only words 4,428 (other_consonant_only 3,296).

{"at_pin": {"h448_flagged_words": 7202, "h448_only_other_consonant_only": 3296, "h448_only_words": 4428, "other_consonant_only_share": 0.6914745903915579, "tashkeel_only_share": 0.07831158011663426}, "h448_only_other_consonant_only": 3336, "h448_only_words": 4454, "other_consonant_only_share": 0.6935683790111555, "tashkeel_only_share": 0.07629803057430105}

## power

Prereg §6.

`h4` and `h5` are the share of the base - h448 gap a candidate must close for 80% power, not probabilities.
`product` covers the seven margin guards only (G1, G2, G3, G6, G8, G9, X1), assuming independence; it leaves out H1, G4, G5, X2, S3, S4 and G7.

{"h4": 0.2133538929875118, "h5": 0.814770800208021, "per_bar": {"G1": 0.9710663261672398, "G2": 0.8613742636158673, "G3": 0.9999999999999964, "G6": 0.8508300496690185, "G8": 0.9494974165258963, "G9": 0.9494974165258963, "X1": 0.85546875}, "product": 0.5488773761362651}

## Take-log correction

Two takes were re-recorded after the take log was written (README "The recorded takes"):

- `mid_word:75:38:28` (correct): the first take is not kept; the re-recorded second take is.
- `mid_word:84:5:4` (drop): the first take is not kept; the re-recorded second take is.

The pre-correction log's SHA-256 was `50adf02fc7f3d549da4764ace968423395572ef30c9da971875317bbd0f4f863`; the committed log is the corrected file.

Both corrections were made at the owner's request (misread takes), before any model decoded a take.

## A5 scan limitation

A5's scan of committed artifacts does not establish that no arm decoded for the qdat decoder's report-only layout (`nonpro_eval/report.json` with `decodes.<model>.jsonl.gz`: no manifest and no eval provenance); the scan does not recognise that layout. The qdat fingerprint (`decode.qdat`) is reported by that report and is not bound to the decode files by digest: the report lists no decode digest and the JSONL rows carry no producer. The guard and the operator's attestation cover it.

## Record values

Every value of the record:

```json
{
 "a8": {
  "h448_check_sites": 443,
  "lists": {
   "letter_swap": {
    "clips": 44,
    "sha256": "0da76bdcdbb7da5fdb32252145f4b20b39f368c7c294f485c7714f19d22fc23f",
    "sites": 45
   },
   "mushaf_letter": {
    "clips": 355,
    "sha256": "05bc1986fae6fc54b20d30ef29085e51cd203e35222818854ae3b75498bc486d",
    "sites": 364
   },
   "shaddah_as_prescribed": {
    "clips": 41,
    "sha256": "da48d572eac3fa090e936b5fd0d822f13c18b4d60f59f4f970c82b1f197f2eb5",
    "sites": 42
   },
   "shaddah_not_prescribed": {
    "clips": 18,
    "sha256": "691dc4ef3cf9ea596e20e0ff714c61a55b236474aee6cbe976e376de406b3328",
    "sites": 22
   }
  }
 },
 "decode": {
  "deliberate_takes": {
   "autocast": true,
   "batch_size": 1,
   "device_type": "cuda",
   "mode": "muraja-app-checks-v2",
   "weights_dtype": "bf16"
  },
  "fresh_look": {
   "autocast": true,
   "batch_size": 1,
   "device_type": "cuda",
   "mode": "muraja-app-checks-v2",
   "weights_dtype": "bf16"
  },
  "qdat": {
   "autocast": true,
   "batch_size": 1,
   "device_type": "cuda",
   "mode": "muraja-app-checks-v2",
   "weights_dtype": "bf16"
  }
 },
 "documents": {
  "amendment_1_sha256": "52eea09a6308927cd80da2c5386791067ff3c097b72244005591eaae0faf01b6",
  "preregistration_sha256": "b76f0b1b10128c2f87c4762a0b50ed76eaa00edba21a7e3b1203a5bc553f6615",
  "signed_parent_sha256": "66517f716f1ef55690c5ed966a19a56e3b56d4ab029591506ee4ff710cfda63e"
 },
 "flag_cause_split": {
  "at_pin": {
   "h448_flagged_words": 7202,
   "h448_only_other_consonant_only": 3296,
   "h448_only_words": 4428,
   "other_consonant_only_share": 0.6914745903915579,
   "tashkeel_only_share": 0.07831158011663426
  },
  "h448_only_other_consonant_only": 3336,
  "h448_only_words": 4454,
  "other_consonant_only_share": 0.6935683790111555,
  "tashkeel_only_share": 0.07629803057430105
 },
 "frozen_on": "2026-12-25",
 "g1": {
  "blocks": 0,
  "cells": [
   "consonant",
   "shaddah",
   "skipped",
   "unrecorded"
  ],
  "listening_minutes": null,
  "margin_pts": -15,
  "n": 42,
  "owner_amendment": null,
  "p_10": 0.7294446706405034,
  "p_15": 0.9710663261672398,
  "se_binomial": 0.038893339450360206,
  "se_bootstrap": 0.033905153717005254,
  "se_used": 0.038893339450360206,
  "stop_reason": "power",
  "x": 40
 },
 "g2": {
  "margin_pts": -15,
  "n_mid_word": 165,
  "p_pass": 0.8613742636158673,
  "planning_discordant_per_100": 40
 },
 "g3": {
  "gap_basis": "own_set",
  "gap_pts": 0.33251928199411684,
  "gap_pts_both_graded": -0.055039974104042697,
  "m3_pts": 0.5273583670900995,
  "m3_pts_both_graded": 0.13979911099194003,
  "p_pass": 0.9999999999999964,
  "se3": 0.05412196808221742,
  "se3_basis": "both_graded",
  "se3_look": 0.07498144363820124
 },
 "g6": {
  "items": 1505,
  "margin_per_1000": 12.62137104696532,
  "p_pass": 0.8508300496690185,
  "reciters": 161,
  "se_per_1000": 4.2071236823217735
 },
 "g7": {
  "excluded_words_from": [
   "truth_panel_verdicts",
   "look_mistake_verdicts"
  ],
  "sample_size": 100,
  "seed": "clean-tlog-catch-loss-2026-12"
 },
 "g8": {
  "demoted": false,
  "demotion_reason": null,
  "discordant": 19,
  "h448_look_rate": 39.900249376558605,
  "margin": 25.523940359326193,
  "p_pass": 0.9494974165258963,
  "se_confirm_1": 7.089983433146164,
  "se_look": 9.822576894850584
 },
 "g9": {
  "demoted": false,
  "demotion_reason": null,
  "discordant": 520,
  "h448_look_rate": 7.939685081398452,
  "margin": 1.4316049216086246,
  "p_pass": 0.9494974165258963,
  "se_confirm_1": 0.3976680337801735,
  "se_look": 0.5509356795064414
 },
 "generator": {
  "git_commit": "bae71eedc19840ff97fca79e364c252f7f31ce99",
  "module": "training.clean_tlog_freeze"
 },
 "h1": {
  "bar_point": 0.8,
  "bar_upper": 1.0,
  "se_confirm_1_projected": 0.018077031672495136,
  "se_look": 0.025044209948871455
 },
 "inputs": {
  "arm_file_control": {
   "path": "tools/training/arms/control.json",
   "sha256": "b64749543a8589ba4a2af3c0de7b5bb979eda4b5fb253c0113a93a401984519b"
  },
  "arm_file_labels_sukun": {
   "path": "tools/training/arms/labels_sukun.json",
   "sha256": "83ee749a23fb4c49c4bfd089c0f1d8114f924fef25eeb1299874f1f0d45500fa"
  },
  "arm_log_control": {
   "path": "tools/training/arm_runs/control/completion.json",
   "sha256": "565e7aad88fb1cab0073b12078b57c90babd399794c6ad2ee794c790269ba4e7"
  },
  "arm_log_labels_sukun": {
   "path": "tools/training/arm_runs/labels_sukun/completion.json",
   "sha256": "19ca9ce683de4d813a23cd8656b10698d0dd23bf145f17932ae8e30615339fe4"
  },
  "deliberate_decodes_base": {
   "path": "tools/tadabur/deliberate_takes/decodes/base/manifest.json.gz",
   "sha256": "d68350f3b9d4dca7746b687dd9b4e8ebfd71b0afe1ff8efa29aca57ffd1d4b13"
  },
  "deliberate_decodes_h448": {
   "path": "tools/tadabur/deliberate_takes/decodes/h448/manifest.json.gz",
   "sha256": "86459ad54a09b70f8539a91a0c911c518b6eb03f6efb3b1b7dc03d9230e9ddcb"
  },
  "deliberate_decodes_provenance_base": {
   "path": "tools/tadabur/deliberate_takes/decodes/base/provenance.json",
   "sha256": "3422fed1f507776c3cd413c922637d43196b81c7a41a1e3c9eec8f48796b93ac"
  },
  "deliberate_decodes_provenance_h448": {
   "path": "tools/tadabur/deliberate_takes/decodes/h448/provenance.json",
   "sha256": "e474f123eca1f3f9f14c065cab827df0a0a466265c218bda37dded6fb21d3bb0"
  },
  "deliberate_sites": {
   "path": "tools/tadabur/deliberate_takes/sites.jsonl",
   "sha256": "a60d315c428d1f29f1a83ab10b0a32a802f618f42371d871966a427df5ac69e5"
  },
  "deliberate_take_log": {
   "path": "tools/tadabur/deliberate_takes/takes.jsonl",
   "sha256": "6798261eed993558ec05fcca05b99ff6e688c89b892f35c6d8abf78e4da80b47"
  },
  "deliberate_take_references": {
   "path": "tools/tadabur/deliberate_takes/references.jsonl",
   "sha256": "19fc5831f540adeec32d9ee1af3ef46b81131752610d9d4ff06e3ce984b5904f"
  },
  "deliberate_takes_provenance": {
   "path": "tools/tadabur/deliberate_takes/provenance.json",
   "sha256": "3cd902b9056f8ec877deb5270e9bf571bfbc3c007b741dbd6710cd5be318cfcb"
  },
  "dial_manifest_base_look": {
   "path": "tools/tadabur/confidence_dial/base/manifest.json.gz",
   "sha256": "99667a7d6b3046f98ef7250e45b5044338308cce69f36740f5023bcd9627b906"
  },
  "dial_manifest_h448_look": {
   "path": "tools/tadabur/confidence_dial/h448/manifest.json.gz",
   "sha256": "5c4dcd4379fbe468b99f1c6ff35aaa434b7e40cc4eeb6fc24158cea95b167ddb"
  },
  "exclusion_verdicts": {
   "path": "tools/tadabur/listening_session/verdicts.jsonl",
   "sha256": "447ffc05633231f7f9d1ffcd404144445254344146fec5c856f92124d80c060d"
  },
  "exposure_registry": {
   "files": [
    {
     "path": "tools/tadabur/exposure/README.md",
     "sha256": "f65acfc2fb9b45d2e69e63cef151b5ca73a26ada640af7734c92149f81fefaf5"
    },
    {
     "path": "tools/tadabur/exposure/aug.control.shards.json",
     "sha256": "95ede0b1f6eef937a7ab338c69377305d946795f39c27a18127b67f623b2b693"
    },
    {
     "path": "tools/tadabur/exposure/aug.training.shards.json",
     "sha256": "dd3a75229443f9cc4fd026207c8978bebe327316c50f4ec69ce7c1081e8ac5e1"
    },
    {
     "path": "tools/tadabur/exposure/bias.score.jsonl",
     "sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    },
    {
     "path": "tools/tadabur/exposure/bias.tune.jsonl",
     "sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    },
    {
     "path": "tools/tadabur/exposure/clean_tlog.training.shards.json",
     "sha256": "dad45b3425fe3084b2b65add0b17ecb87381f1d3491f074382457b02832a41c8"
    },
    {
     "path": "tools/tadabur/exposure/consonant1.training.shards.json",
     "sha256": "2b5e9c1b345fb46a5d874cf0005cd03744845c566a4921d91c7c34451ce50f41"
    },
    {
     "path": "tools/tadabur/exposure/consonant2.control.training.shards.json",
     "sha256": "f79827f5df749b08d5af3ad381674bf98d414d5cc24dc293dc68ae6485174317"
    },
    {
     "path": "tools/tadabur/exposure/consonant2.training.shards.json",
     "sha256": "a4b0099d61a661ff1c160bdad2019b5eec41dbda77daf1f5c891604029ca523b"
    },
    {
     "path": "tools/tadabur/exposure/consonant3.training.shards.json",
     "sha256": "df36fa28eb83620f0052895b7fb03865568c28e083ebe6a9ecb7657e25414a8b"
    },
    {
     "path": "tools/tadabur/exposure/decode_evalset.dev.jsonl",
     "sha256": "1b970da8ac11f51ee0ffc6cf4a1805793dd9092201384258acbbea1bd2f12967"
    },
    {
     "path": "tools/tadabur/exposure/decode_evalset.legacy_stratified.jsonl",
     "sha256": "421206f6fbb5ca35351f0528cc10f35a21b2a398938354a10c7ffbb017e36702"
    },
    {
     "path": "tools/tadabur/exposure/decode_evalset.test.jsonl",
     "sha256": "0f50c0dc7c183b4135f3291cd74f4dda277032442f3477519753fa41c9efff10"
    },
    {
     "path": "tools/tadabur/exposure/h448.init_validation.shards.json",
     "sha256": "57590cd7471be22db54316dccc3edba1f31bf071d5bccd5d19a532d935f3e966"
    },
    {
     "path": "tools/tadabur/exposure/h448.training.shards.json",
     "sha256": "982ab8e209b5b600c88cfac6a92814eb1a6574aefe1ae8e082edf8368e900699"
    },
    {
     "path": "tools/tadabur/exposure/human_label.p35_fixture.jsonl",
     "sha256": "014afc068e12ba62d334a074b9e763d9f2d62f4fed75ce39a76d74fd5fb39dd8"
    },
    {
     "path": "tools/tadabur/exposure/human_label.reject_bleed.jsonl",
     "sha256": "76c2bb76209f913976fcf9ba26c06454263f55c609f54928fc5a049a63cefdc2"
    },
    {
     "path": "tools/tadabur/exposure/human_label.reject_reread.jsonl",
     "sha256": "f1b2de29ed0bdf5e295807f3db28ab186f2ab8332c5da7d55a295026f374d37f"
    },
    {
     "path": "tools/tadabur/exposure/human_label.tashkeel_counterfactual.jsonl",
     "sha256": "cb2215a55ffb40bd2520f296c0304eccf206245f01ab2ee1b38f9219073d8894"
    },
    {
     "path": "tools/tadabur/exposure/human_label.waqf_events.jsonl",
     "sha256": "8fd8db56e4769c4b86d096b3210d597cf9ef479371f04314d9511973efe546db"
    },
    {
     "path": "tools/tadabur/exposure/mining_pool.jsonl",
     "sha256": "c6b208dfc674885f2d70e0b8db026893ca4808f56a051da71977e71e202bed70"
    },
    {
     "path": "tools/tadabur/exposure/muraja.reread_corpus.jsonl",
     "sha256": "3974a90628142c16778eee162650bb95ee170faa84bf5d1aff8a6273b0ee5854"
    },
    {
     "path": "tools/tadabur/exposure/nonpro.evaluation_only.clips.jsonl",
     "sha256": "7c84a241437a9892ae8b818e9e50598799544425bfb43a71101818c133cc9743"
    },
    {
     "path": "tools/tadabur/exposure/planted_edit.eval.jsonl",
     "sha256": "e8a2e270a19777f7bc32e7773c7cdf90e3667df6171ddac27e6945f2f7b7facf"
    },
    {
     "path": "tools/tadabur/exposure/planted_edit.train.jsonl",
     "sha256": "81b51688f27ab8e7f72f778fea9085b522fbbb82e88489a5b0826d3832d8e62c"
    },
    {
     "path": "tools/tadabur/exposure/probable_copies.json",
     "sha256": "2c316de35afd3d68a99e10d564cbb122ecd012659e74f5f31bb1e8185d475c20"
    },
    {
     "path": "tools/tadabur/exposure/probe.kl_control.jsonl",
     "sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    },
    {
     "path": "tools/tadabur/exposure/probe.training.jsonl",
     "sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    },
    {
     "path": "tools/tadabur/exposure/qud.correct_recitation.qud.jsonl",
     "sha256": "bcf0375e02205d8e2ec905e424b286f0886547528ff19474fdc571bcce8163f3"
    },
    {
     "path": "tools/tadabur/exposure/recording_aliases.jsonl",
     "sha256": "5e74a6dd93bb2a108f3568c4c117113416e4d373f533a824e4e53981f7865863"
    },
    {
     "path": "tools/tadabur/exposure/sealed_panel.jsonl",
     "sha256": "c6e21c1f694d31dfbe79b436c96f6ccb9af76565bf94673003e6a5c99f8c88b1"
    },
    {
     "path": "tools/tadabur/exposure/shaddah_probe.tuning.jsonl",
     "sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    },
    {
     "path": "tools/tadabur/exposure/ship_a.mining.jsonl",
     "sha256": "f8f7b5897b6d1d5232f69f7a63120dfbe567fa827dbcbedacf57b92414388ac7"
    },
    {
     "path": "tools/tadabur/exposure/ship_a.verified_held_out.jsonl",
     "sha256": "3dd37988651a74f00811bf69fe54f202f31f82e2688b5ba12b4fd7cda7f392de"
    },
    {
     "path": "tools/tadabur/exposure/ship_a.verified_train.jsonl",
     "sha256": "05f9f861410d738a513af1b96456be43ebcef1a8ad22b15f8213819aaa78cbe0"
    },
    {
     "path": "tools/tadabur/exposure/sources/decode_evalset.manifest.json",
     "sha256": "3d5d237ac8530f6ccbd78d00697ff6fef27462afed39d07cde7d68fd0600ff4b"
    },
    {
     "path": "tools/tadabur/exposure/sources/muraja_clips.json",
     "sha256": "6bf590be32088926c10df8a758eedd057c7762b76952dd02a298197802eabf1c"
    },
    {
     "path": "tools/tadabur/exposure/synthetic_edit.donor.jsonl",
     "sha256": "1392f7d084cef8fac333501fe31aeeb1d667580ad9fc455b534a199b44079003"
    },
    {
     "path": "tools/tadabur/exposure/synthetic_edit.source.jsonl",
     "sha256": "d57fd961d1043ec3a31f4f93e66a840da9f8a5dad8a1bfdb46e1d4065cfaf375"
    },
    {
     "path": "tools/tadabur/exposure/tlog.confirm.1.clips.jsonl",
     "sha256": "bb8620d1ba13c138428ea81bbd2cb5b703a5a3176899fd482133bfbd375b40a4"
    },
    {
     "path": "tools/tadabur/exposure/tlog.confirm.2.clips.jsonl",
     "sha256": "35dd51cef353cb98a23105ba8591b51c002aa6734b2fd284cf2a813fa612d549"
    },
    {
     "path": "tools/tadabur/exposure/tlog.confirm.3.clips.jsonl",
     "sha256": "e77f682741adcf6ca9d416878c61705b119262bce28d7acad26863076677179b"
    },
    {
     "path": "tools/tadabur/exposure/tlog.confirm.4.clips.jsonl",
     "sha256": "022d6dd7d324e2dbe4a53d365b8d7c69ab853df39409630652a3181e44848594"
    },
    {
     "path": "tools/tadabur/exposure/tlog.fresh.confirm.1.clips.jsonl",
     "sha256": "e6f5cc025048e61214e34b89cc2cd295a1a17f9d424e260aa1989829051c40c0"
    },
    {
     "path": "tools/tadabur/exposure/tlog.fresh.confirm.2.clips.jsonl",
     "sha256": "9ac6adccff63dc16dd091476f13e298acdb0478255775c347fee808d1850d29f"
    },
    {
     "path": "tools/tadabur/exposure/tlog.fresh.look.clips.jsonl",
     "sha256": "5c33a5eab19e552101cf392771745004688eebe07221738c3b53433589f6c7b2"
    },
    {
     "path": "tools/tadabur/exposure/tlog.look.clips.jsonl",
     "sha256": "60552f294226bd641529f44e148323ca73850fc17bd64231186cf44e3c12b180"
    },
    {
     "path": "tools/tadabur/exposure/tlog.training.rows.json",
     "sha256": "87c6d711e40eb2df7b65d4986b478478a3c82a21e0df21f547f5709facc107f5"
    },
    {
     "path": "tools/tadabur/exposure/tlog.training.v2.rows.json",
     "sha256": "0b15cb0441572b484debb7504d86474e65db48494c3d37e967eade9df07bc933"
    },
    {
     "path": "tools/tadabur/exposure/truth_site.new_audit.jsonl",
     "sha256": "e53cd099fa205a08b17c160c850b27e0d51c9909657ade2db8bb762b5267f740"
    },
    {
     "path": "tools/tadabur/exposure/truth_site.p35_fixture.jsonl",
     "sha256": "ea41ddd80cef8599d00c893d61dac9488fbb3c937aec507017a676b06af7bfb2"
    },
    {
     "path": "tools/tadabur/exposure/truth_site.synthetic_edit.jsonl",
     "sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    },
    {
     "path": "tools/tadabur/exposure/truth_site.waqf_boundary.jsonl",
     "sha256": "8c7950f9a49f2f837257732aa07f873fdd18a66591a40855c31169e3d9500431"
    }
   ],
   "path": "tools/tadabur/exposure",
   "sha256": "5ad0940c7827874e50621c805577e1012753fceff8c848470fdca20f2a285fe2"
  },
  "fresh_confirm_1_manifest": {
   "path": "tools/tadabur/tlog/fresh/confirm.1.jsonl",
   "sha256": "a63f57f576f9fcefe35e9a6b4201180dde5860f4fe559773c2d6414d003cc4d5"
  },
  "fresh_look_manifest": {
   "path": "tools/tadabur/tlog/fresh/look.jsonl",
   "sha256": "f2a1d977054b378897fb35b54988c20adf8c683ee5f655f5acef79671db3c42e"
  },
  "fresh_meta": {
   "path": "tools/tadabur/tlog/fresh/meta.json",
   "sha256": "37c87c4b3f4a9291764f21ee69be11c4198d303b284adc67cf9a43208a0c2ffc"
  },
  "g1_power_record": {
   "path": "tools/tadabur/look_mistake/power.json",
   "sha256": "3807f4366a541e8409958dc8657a67435b3ab5b420b25f647b5a60e11db65186"
  },
  "keeper_provenance_control": {
   "path": "tools/training/arm_runs/control/provenance.json",
   "sha256": "e6668df6bdf449c42aa88f566514b9680471a076d80a80db34e7cb76a6d9ef70"
  },
  "keeper_provenance_labels_sukun": {
   "path": "tools/training/arm_runs/labels_sukun/provenance.json",
   "sha256": "ea578e299262ddad961e2a509c16f7ce0938de9ca4189f78382047276b758ac0"
  },
  "keeper_run_config_control": {
   "path": "tools/training/arm_runs/control/run_config.json",
   "sha256": "e3cc55a42bbc64faef3791a43bd77796f95e0b93f9ace99733d6d2731fe773b4"
  },
  "keeper_run_config_labels_sukun": {
   "path": "tools/training/arm_runs/labels_sukun/run_config.json",
   "sha256": "472c25d3f6c0a430e7e8992c116313b7f9f40abba68f48a527fa5ac9fcc39701"
  },
  "label_set_manifest": {
   "path": "tools/training/label_run/2026-12-07-full-r2/labels.manifest.json",
   "sha256": "55e1d9fce4726a311b17d12c2f885e58d05af70a14308b4be58b7a9777f967ad"
  },
  "label_set_seen_ayat": {
   "path": "tools/training/label_run/2026-12-07-full-r2/seen_ayat.json",
   "sha256": "d808f905db7bba75ea9bacb769b68e63382284911ada8cb8ae73e4db43ead0c9"
  },
  "listening_verdicts": {
   "path": "tools/tadabur/listening_session/verdicts.jsonl",
   "sha256": "447ffc05633231f7f9d1ffcd404144445254344146fec5c856f92124d80c060d"
  },
  "look_mistake_allocation": {
   "path": "tools/tadabur/look_mistake/allocation.json",
   "sha256": "1437f7f1031f29441ecf6177b3c3da9280572e115aac02bb5b9be8463fbfc16f"
  },
  "look_mistake_draw": {
   "path": "tools/tadabur/look_mistake/draw.json",
   "sha256": "4f75681819433d6c5c345dc7971d195568c04b96ada74c835057cdc9778ffde9"
  },
  "look_mistake_frame": {
   "path": "tools/tadabur/look_mistake/frame.jsonl.gz",
   "sha256": "23782c198c5a965d4ecf33c918c6ce595a5dccd9a6ed2f03b5df9a00480e4e73"
  },
  "look_mistake_key": {
   "path": "tools/tadabur/look_mistake/key.jsonl",
   "sha256": "6821e054ab46051cdcb18180c6cb6e02dda986dce6757adbb5abc43cd422ef62"
  },
  "look_mistake_order": {
   "path": "tools/tadabur/look_mistake/order.jsonl",
   "sha256": "20eac8b9ece5dbf3072d2b1472ef32c65cbea3ef9558e318f13b2e24762cf6ca"
  },
  "look_mistake_snips": {
   "path": "tools/tadabur/look_mistake/snips.jsonl",
   "sha256": "a3a933be5e25cca1e524d511ff8aac3a92b1e74fbb5f5f14ee3c3be2d7c864d2"
  },
  "look_mistake_verdicts": {
   "path": "tools/tadabur/look_mistake/verdicts.jsonl",
   "sha256": "815ee9be89a7df99b858ea5507e6e1765f5a87333245bb1507f413731882324c"
  },
  "look_mistake_worklist": {
   "path": "tools/tadabur/look_mistake/worklist.jsonl",
   "sha256": "feefb74a42c59ef110430b5522a0ba992a7e9c9a4f92ac73c015318a14b0ed6b"
  },
  "plant_pairs": {
   "path": "tools/tadabur/plant_v2/plants.jsonl",
   "sha256": "75243b3e38b32935d9bcf35c5edda9d07aeba85edd2af8d91b6d9f1812c61d41"
  },
  "qdat_decode_report": {
   "path": "tools/tadabur/nonpro_eval/report.json",
   "sha256": "e964f39c52d8b0d722fab7a5698973ca890ac5e7d19e6fc476f4ec97a2be91df"
  },
  "qdat_decodes_base": {
   "path": "tools/tadabur/nonpro_eval/qdat/decodes.base.jsonl.gz",
   "sha256": "affd6d7f906daf7d16e4b88ace754f3c82db9e8bba714776729d9478636b894b"
  },
  "qdat_decodes_h448": {
   "path": "tools/tadabur/nonpro_eval/qdat/decodes.h448.jsonl.gz",
   "sha256": "577294415c6dd508a02e70f066fb5ed14b32a1410e4a5a3c017ca7141d2dfecd"
  },
  "qdat_worklist": {
   "path": "tools/tadabur/nonpro_eval/qdat/worklist.jsonl",
   "sha256": "070287cfe11fe4e2b3bac3534b4185c0ba2c829a63e496d3d980ad22edea79ce"
  },
  "quran_db": {
   "path": "data/quran.db",
   "sha256": "5ce204f349deb4484a9fd04fa35ac020965a7af77705ecad8de7b2514c357c56"
  },
  "ship_a_onset_guard": {
   "path": "tools/tadabur/ship_a/onset_guard.jsonl",
   "sha256": "84da862132a4ee9117f846577b734a3259d70241c4cd800061f4ed40bf2e9745"
  },
  "ship_a_sites": {
   "path": "tools/tadabur/ship_a/sites.jsonl",
   "sha256": "8b17b930e4caf6fe8a54aa9ebdae6c64adc630ec4e36bcb29752a94998668210"
  },
  "ship_a_waqf_guard": {
   "path": "tools/tadabur/ship_a/waqf_guard.jsonl",
   "sha256": "02899104da97557c868a4b8b54fbcea52e5ee1149e8fc8db091d3e96b5a55884"
  },
  "ship_a_worklist": {
   "path": "tools/tadabur/ship_a/worklist.jsonl",
   "sha256": "097181fd5d56316c057c5f615812e262ab73bcf4a788d6f5e75ef67cd3576bb0"
  },
  "staged_audio_clips": {
   "path": "tools/tadabur/staged_audio/clips.jsonl",
   "sha256": "8c3c9651ea5617352914802abf8935114332372c5d553803bbef147049363d62"
  },
  "substitution_sizing_json": {
   "path": "docs/substitution-sizing.json",
   "sha256": "c5dce3cd0cd535f649f852a2a1f83e208a3530c29b375a39803cd1256633b3da"
  },
  "substitution_sizing_provenance": {
   "path": "tools/tadabur/substitution_sizing/provenance.json",
   "sha256": "e3a8ddf3741a1b3d239cf6bf9d35b2ef75f549c07f7fdcf9ad4e3f5427ee3b42"
  },
  "substitution_sizing_words": {
   "path": "tools/tadabur/substitution_sizing/words.jsonl.gz",
   "sha256": "dce58522b788760c6f9f920d16f7fc11fba89362485bdc50782bae95209a4436"
  },
  "truth_panel_draw": {
   "path": "tools/tadabur/truth_panel/draw.json",
   "sha256": "bc8717453b51e0d1bfa0cd1d389a367fc976100312bedd99f35677537a907f20"
  },
  "truth_panel_verdicts": {
   "path": "tools/tadabur/truth_panel/verdicts.jsonl",
   "sha256": "6b682d06ce927f896230c658e64c0f0cbadbebcc020e392239db500ba468b009"
  },
  "truth_panel_worklist": {
   "path": "tools/tadabur/truth_panel/worklist.jsonl",
   "sha256": "7b8bb56b1d2f7313c12675411cf745d33990940c73c5f7d46f09f3656878f562"
  },
  "x2_text_prior_references": {
   "path": "tools/tadabur/exposure/tlog.training.v2.rows.json",
   "sha256": "0b15cb0441572b484debb7504d86474e65db48494c3d37e967eade9df07bc933"
  }
 },
 "keepers": {
  "control": {
   "completion_sha256": "565e7aad88fb1cab0073b12078b57c90babd399794c6ad2ee794c790269ba4e7",
   "config_arm": "control",
   "ema_decay": 0.999,
   "provenance_sha256": "e6668df6bdf449c42aa88f566514b9680471a076d80a80db34e7cb76a6d9ef70",
   "registered_steps": 15060,
   "run_config_sha256": "e3cc55a42bbc64faef3791a43bd77796f95e0b93f9ace99733d6d2731fe773b4",
   "sha256": "5d0ad77af7cfa70efa7a749ca73a1078575056a0f27f940be4dc8563a647c3b3",
   "step": 15060,
   "weights": "ema"
  },
  "labels_sukun": {
   "completion_sha256": "19ca9ce683de4d813a23cd8656b10698d0dd23bf145f17932ae8e30615339fe4",
   "config_arm": "labels_sukun",
   "ema_decay": 0.999,
   "provenance_sha256": "ea578e299262ddad961e2a509c16f7ce0938de9ca4189f78382047276b758ac0",
   "registered_steps": 15060,
   "run_config_sha256": "472c25d3f6c0a430e7e8992c116313b7f9f40abba68f48a527fa5ac9fcc39701",
   "sha256": "26eb952fa671689ea665279bf577c6cf3ccb9ed00cf691b670a801e5a291173d",
   "step": 15060,
   "weights": "ema"
  }
 },
 "pins": {
  "base_model": {
   "hub_id": "obadx/muaalem-model-v3_2",
   "revision": "01a1ef9fbe40d144ef845101e89ff924aed3fef5"
  },
  "h448_sha256": "eadc3f7504653cf4f88f4fb77482e1eb0f307e786ca5844d54ad72bc5483aa7a",
  "harness_binary_sha256": "6277d09e973a65f018e48537dce94b56b3f869e6c7492bb69f1338a1d4948f9d",
  "muraja_commit": "18d300b4f9fe15da9cf50108695849fc7c7c44fd",
  "muraja_regression_commit": "028bc513eeb233caa7240a5c37c423da59f3d9d7",
  "quran_db_sha256": "02fe3dd80db1878b7027dd02dba86b42177ead660036362c69791e85994689ad"
 },
 "power": {
  "h4": 0.2133538929875118,
  "h5": 0.814770800208021,
  "per_bar": {
   "G1": 0.9710663261672398,
   "G2": 0.8613742636158673,
   "G3": 0.9999999999999964,
   "G6": 0.8508300496690185,
   "G8": 0.9494974165258963,
   "G9": 0.9494974165258963,
   "X1": 0.85546875
  },
  "product": 0.5488773761362651
 },
 "preconditions": {
  "deliberate_takes_sitting_last_commit": "b854154d558020a912df64b13585dce7238f31a6",
  "fresh_confirm_1_not_opened": true,
  "look_mistakes_sitting_last_commit": "bafe50e5a1504e58c07b45292b7f1eacdf66b3f2",
  "no_arm_decoded_on_evaluation_audio": true
 },
 "remedies": [],
 "s1": {
  "ceiling_items": 0,
  "demoted": true,
  "engine": "harness",
  "population_n": 8
 },
 "s3": {
  "basis": "fresh_look_gating_scaled",
  "cases": [
   "mid_word",
   "wasl_final",
   "sakt"
  ],
  "demoted": false,
  "engine": "site_outcomes",
  "look_count": 1528,
  "unseen_slots": 2932
 },
 "s4": {
  "ceiling_sites": 8,
  "n": 165
 },
 "schema": "clean-tlog-freeze/1",
 "statistics": {
  "bound": "type7 2.5/97.5",
  "clusters": {
   "deliberate_takes": "site",
   "look_mistakes": "within_ht_cell",
   "qdat": "reciter",
   "tlog": "surah",
   "truth_panel": "within_ht_cell"
  },
  "replicates": 10000,
  "seed": "clean-tlog-verdict-2026-12",
  "seed_int": 4215089732309941307,
  "undefined_replicate": "adverse_endpoint"
 },
 "status": "complete",
 "tau": {
  "no_dial_row": true,
  "owner_decision": null,
  "replaced": false,
  "values": [
   2,
   4,
   8
  ]
 },
 "tau_s": {
  "reported": [
   0.1,
   0.9
  ],
  "value": 0.5
 },
 "ungradable": {
  "rule": [
   "no_ayah",
   "55:17",
   "90:8-10",
   "106:1-4"
  ]
 },
 "x1": {
  "discordant_base_h448": 8,
  "engine": "site_outcomes",
  "k": 3,
  "p_pass": 0.85546875,
  "sites": "first_n_mid_word_kept_drop"
 }
}
```
