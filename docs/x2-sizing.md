# X2 sizing: base − h448 on fresh.look gating

This sizes the base teacher's gap over h448 on X2's own measure, from their committed fresh.look gating decodes and the committed text-prior artifact. No arm output was read and fresh.confirm.1's file stays sealed. It recommends no ceiling: the owner decides the ceiling.

## Text-prior artifact

- tlog.training.v2 rows: 378,540 (244,937 labelled, 133,603 unlabelled; unlabelled rows add nothing).
- Ambiguous skeletons: 1,954 from the training references, 1,954 across the whole mushaf.
- Unphraseable ayat (listed, add nothing): 106:1, 106:2, 106:3, 106:4, 55:17, 90:10, 90:8, 90:9.

## base − h448 on fresh.look gating

Unreached words score as wrong; both models are scored on the same words.

| word set | words | base | h448 | gap (pt) | 95% interval | SE (pt) |
|---|---:|---:|---:|---:|---|---:|
| artifact ambiguous set | 10,639 | 63.52% | 61.85% | +1.67 | [+0.56, +3.12] | 0.66 |
| whole-mushaf ambiguous set | 10,639 | 63.52% | 61.85% | +1.67 | [+0.56, +3.12] | 0.66 |
- The two ambiguity sets select 10,639 and 10,639 look words; the gap moves by +0.00 pt.

- Artifact set, both reached (9,868 words): base 67.35%, h448 65.57%, gap +1.78 pt.
- Artifact set, each model's own reached words: base 10,083 words at 67.02%, h448 10,158 at 64.78%, gap +2.25 pt.
- Coverage on the artifact set: base 95%, h448 95%, both 93%.
- Text-only prior on the same artifact-set words: unigram 72.38%, context 99.06%, strongest 99.06%.

## Projection onto fresh.confirm.1 (X2 ceiling candidate − h448 ≤ +1.0 pt)

The confirm.1 SE is the look SE scaled by sqrt(2,828 / 5,428) = 0.7218: 0.47 pt.

| share of gap closed | breach chance (plug-in) | with look-gap uncertainty |
|---|---:|---:|
| 0% | 1.7% | 1.7% |
| 25% | 11.0% | 12.3% |
| 50% | 36.5% | 38.8% |
| 75% | 70.4% | 64.5% |
| 100% | 92.2% | 79.7% |

At 100% closure the look bootstrap gives 94.5% against the plug-in 92.2%.

## Assumptions

- The candidate's true candidate-minus-h448 gap on fresh.confirm.1 equals the fresh.look gap point (plug-in column); the with_look_uncertainty column adds the look gap's own sampling uncertainty scaled by f^2.
- One candidate-minus-h448 paired SE is used for every closure share f: the base-h448 paired SE, scaled from fresh.look's registered gating rows to fresh.confirm.1's by sqrt(look / confirm); it is conservative for f < 1 and exact at f = 1.
- A candidate closing fraction f of the gap sits f * gap above h448, and X2 breaches when candidate - h448 exceeds +1.0 pt on the point (pre-registration 5.3).
- The ratio statistic is approximated by a normal distribution; the bootstrap check at full closure re-centres the look replicates and shrinks them by the SE scale.
- fresh.confirm.1's own file is sealed and never read; only its registered gating-row count in tools/tadabur/tlog/fresh/meta.json enters the projection.
- The text prior is built from the whole-ayah references of the labelled tlog.training.v2 rows; ayah labels are not the trained windows' word spans, and unlabelled rows and unphraseable ayat add nothing.

## Recommendation

No ceiling is recommended here; the owner decides.
