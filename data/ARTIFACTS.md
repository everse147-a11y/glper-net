# Data and checkpoint guide

The CSVs contain study-generated identifiers, labels, measurements and decisions. Use the upstream releases for source pixels. `file_inventory.csv` lists the 91 result CSVs with row counts and stored sizes. Split manifests, protocol JSONs, verification records and checkpoints are listed separately below. File and image identifiers may contain slashes because they identify archive members or dataset-relative images.

## Table replay

From the release root, run the following command with Python 3.11 or newer. The script uses the Python standard library and reads compressed CSVs directly.

```console
python evaluation/replay.py --out replay-output
```

The program writes one row per comparison to `checks.csv` and a short `summary.json` beside it. For ranking, higher scores mean more likely generated. Positive labels are 1. AUROC credits half a win for tied scores; AP pools equal scores before calculating the precision increment. BA gives equal weight to the two class-specific correct rates. The script scores each fitted seed and view separately, then averages using the protocol for the requested summary. The upload treatment mean gives equal weight to the six resize/JPEG treatments; the native view is separate. Decision-only policies have empty ranking scores.

## Coverage of the publication

| Main or supplementary comparison | Files under `data/` | What can be checked |
|---|---|---|
| Fitting protocol and original single/serial frozen confirmation | `protocols/`, `splits/`, `r27/`, `r29/` | Split membership, validation selection, per-image logits and thresholds from the frozen confirmation, archived summaries and contrasts. |
| Which error field supplies extra information (main Table 2) | `r30/confirmation29/`, `r30/nearest_common/`, `r30/native_synthbuster_statistics.csv` | R30 original predictions on the covered cohorts plus the native external statistical comparison. The CPU replay recalculates the summary rows in both R30 prediction directories. |
| Nearest complete-detector comparisons (main Table 3) | `r30/nearest_common/`, `r31/confirmation29/`, `r31/historical7/`, `r31/benchmark/` | R31 evaluates additional comparison methods, including DID and FIRE. Historical shared-list timings are separate from performance cohorts. Earlier GLARE audits and the original proprietary/hardware runtime environments are outside the replay entry. |
| Selective review, depth and sampling geometry | `r34/`, `r37/`, `r38/`, `r39/` | Review decisions, latency samples, and sensitivity/geometry summaries and intervals. R37–39 do not include all intermediate depth predictions, pixel error maps or window-training caches. |
| Equal-capacity global vs. global–local heads (Figs. 5–6) | `r40/` | Per-image ranking and binary decisions, seeds 42–44, two matched views. The two-view average gives each view equal weight. Archived paired intervals and error changes accompany the point estimates. |
| Independent vs. serial second input (Figs. 7–8) and external review (Fig. 11) | `r41/`, `r42/`, `r42/margin/` | Matched two-call arms, saved seed predictions, comparisons and margin-bin decisions. DRCT B uses two views and the external second-input comparison uses native inputs. FLUX and SD3.5 share the same 500 real images. |
| GLPER review following a CLIP decision (supplement S8) | `r43/`, `protocols/clip_review_operating_points.json` | Native-input pilot, saved CLIP/GLPER decisions, paired comparisons and measured costs. Uncalled second-stage logits are empty. |
| Frozen upload-style resizing and re-encoding (Figs. 12–13, supplement S9–10) | `r44/`, `r44/analysis/`, `r44/benchmark/` | Four base-score methods × three seeds × seven views on 3,447 originals (289,548 records). The expanded CSV has 1,158,192 policy/operating-point records. The 4,320 timed requests use 96 distinct originals, three views, five methods, three repetitions and seed 42. |

The replay covers the primary archived 1,629 AUROC/AP/BA/review comparisons from the R30, R40, R41, R42 and R44 files, further R31 score comparisons, R43 BA/review rates, and R44 timing summaries. Confidence intervals and sensitivity tables are supplied as reported. They have not been resampled by this script. The 95% intervals in R44 keep co-observed methods, seeds and views together; DRCT and Synthbuster use associated pairs, while RR uses independent originals resampled within class. Scores from different rounds may reflect different operating points and input pipelines.

## Split manifests

- `splits/fit_views.csv.gz` holds 4,740 image-view rows. The 1,978 training originals (989 pairs) and 392 validation originals (196 pairs) each contribute a native and a standardized view. The standardized view is a central 256 × 256 crop followed by JPEG95 encoding and decoding.
- `splits/serial_independent_views.csv.gz` maps the 8,728 associated image views used in the R41 two-call comparison. Image identity and view stay distinct.
- `splits/upload_images.csv.gz` holds the 3,447 original evaluation identities for upload-style processing: 1,000 DRCT B images, 1,988 Synthbuster/RAISE images and 459 RR images. `splits/upload_validation_images.csv.gz` maps the 392 validation originals. `member` is the upstream filename within its source; acquisition terms and distribution are controlled by the source.

## Fitted heads

`checkpoints/index.csv` lists all 21 checkpoints, their exact digests, selection steps, thresholds and parameter counts. Rows in each family correspond to seeds 42, 43 and 44. These are small trained heads. Their bytes are identical to the accepted research archive. The main inference entry implements the frozen single and serial configurations. The other five families preserve comparison parameters for research use.

| Filename prefix | Evidence the head reads |
|---|---|
| `SYNC_SINGLE` | Nine E₁ statistics plus windows of E₁. |
| `DOUBLE_LOCAL` | Nine E₁ statistics plus corresponding windows from E₁ and serial E₂. |
| `PARALLEL` | The same architecture on E₁ and an independent second reconstruction of the original. The embedded architecture name is `DOUBLE_LOCAL`; the filename and fitting protocol identify this separate experiment. |
| `SYNC_STATS_ONLY` | Two branches read the same nine E₁ statistics; matched to the single head in trainable parameter count. |
| `SYNC_PLUS_E1_STATS` / `SYNC_PLUS_E2_STATS` | The full single-pass architecture plus an additional statistics branch receiving E₁ or E₂. |
| `CLIP_LINEAR` | A fitted 769-parameter classification head operating on frozen CLIP features. The fitted head and its required external visual encoder are different resources. |

## Historical pixel check

`verification/reference.json` records the expected result for the released native DRCT SDXL JPEG (ID 000000000632); `verification/observed.json`, `score_comparison.csv` and `status.json` record the previous clean-directory run on an RTX 5090 D v2. Readout seed 42 was used, and the posterior CPU generator started at 1. Both the single and forced serial scores, thresholds and decisions matched exactly on that machine. A selective policy with the recorded threshold band would have stopped after the first pass on this image.
