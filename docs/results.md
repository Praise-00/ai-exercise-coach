# Results log

Results are added here as each method is evaluated. All UI-PRMD numbers use leave-one-participant-out evaluation: 10 folds, each testing one participant's 20 repetitions (10 correct, 10 incorrect) with a model fit only on the other 9 participants.

## Week 3: rule-based baseline on UI-PRMD (Oct 15, 2026)

Command: `python scripts/run_baseline.py data/processed/uiprmd_m01.npz` (raw output in `results/uiprmd_rules.json`).

### Method

Each repetition is reduced to three numbers: the bottom knee angle (mean of both legs), the maximum trunk lean, and the maximum inward knee offset. A repetition is called incorrect if any of three thresholds is crossed. Two versions:

- **Tuned:** thresholds chosen by grid search to maximize macro F1 on the 9 training participants of each fold. A rule may also be switched off.
- **Fixed:** textbook thresholds with no tuning: knee angle above 90° (did not reach parallel) or trunk lean above 30° (the UI-PRMD definition).

### Results

| Method | Macro F1 per participant (mean ± SD) | Pooled macro F1 | Accuracy | Recall, incorrect | Recall, correct |
|---|---|---|---|---|---|
| Rules, tuned | 0.714 ± 0.248 | 0.758 | 0.760 | 0.85 | 0.67 |
| Rules, fixed | 0.378 ± 0.134 | 0.395 | 0.515 | 0.96 | 0.07 |

Pooled confusion matrix, tuned rules (rows true, columns predicted):

| | correct | incorrect |
|---|---|---|
| correct | 67 | 33 |
| incorrect | 15 | 85 |

Per-participant macro F1, tuned rules: s01 0.85, s02 0.85, s03 0.95, s04 0.75, **s05 0.33, s06 0.33, s07 0.44**, s08 0.79, s09 0.95, s10 0.90.

Prediction time: under 0.01 ms per repetition once features are computed.

Thresholds chosen across folds (min / median / max): bottom knee angle 81 / 98 / 104°, trunk lean 42 / 53 / 57°, knee-in -0.04 / -0.03 / 0.00. All three rules stayed switched on in every fold.

### Observations

1. **Fixed thresholds fail.** With a 30° lean limit, almost every correct squat is flagged (correct recall 0.07). Part of the cause is measurement: the hip point is a pelvis-marker proxy that sits above the hip joint, which inflates measured lean. This supports the proposal's point that fixed thresholds need tuning for viewpoint and body proportions.
2. **Tuning helps, but one threshold does not fit everyone.** Three participants drive most of the errors. Their medians (correct vs incorrect):

| Participant | Bottom knee angle | Max trunk lean | What goes wrong |
|---|---|---|---|
| s05 | 75° vs 81° | 33° vs 36° | Correct and incorrect reps look almost the same on these three measures, so the fault is probably something else (for example, balance) |
| s06 | 71° vs 89° | 51° vs 59° | Even correct reps lean more than most people's incorrect reps |
| s07 | 96° vs 115° | 28° vs 47° | Even correct reps are shallower than most people's incorrect reps |

For every participant, the incorrect reps are worse than that same person's correct reps, but the gap sits at a different level for each person. A model that looks at the whole movement over time, rather than three fixed cut-offs, may handle this better. That is the hypothesis the week 4 temporal model tests.
3. **Knee-in fires on 37 of 100 incorrect reps** when fit on all data, more than the per-class medians suggested. This count is descriptive only and was not used for evaluation.

### Caveats for the report

- 10 participants, so per-participant scores swing widely (SD 0.25). Report both the mean ± SD and the pooled numbers.
- Labels cover any fault, not a specific one, so the rule explanations ("did not squat deep enough") cannot be checked against per-fault ground truth on UI-PRMD.

## Week 4: temporal convolutional network on UI-PRMD (Oct 15, 2026)

Command: `python scripts/run_tcn.py data/processed/uiprmd_m01.npz --seeds 5` (raw output in `results/uiprmd_tcn.json`). Trained on CPU; about 16 to 18 minutes per variant for 5 seeds × 10 folds.

### Method

- Small TCN: three residual blocks of dilated 1D convolutions (dilation 1, 2, 4; kernel 5; 32 channels), dropout 0.3, mean and max pooling over time, one output (probability of incorrect, threshold 0.5).
- Training: AdamW (lr 1e-3, weight decay 1e-3), batch 32, Gaussian input noise, left-right mirror augmentation. Inputs standardized with training-fold statistics only.
- Epoch count chosen inside each fold: two training participants are held back, the epoch with the lowest smoothed validation loss is picked, then the model is retrained on all nine training participants for that many epochs. The test participant is never used.
- Two variants, both defined before any results were seen:
  - **Features only:** the same 8 per-frame trajectories the rules are built from (knee and hip angles, trunk lean, depth, knee-in).
  - **Landmarks and features:** those 8 plus the 36 normalized joint coordinates.
- Each variant was run with 5 random seeds; numbers below average over seeds unless stated. Hyperparameters were fixed before the first run and were not changed after seeing test results.

### Results (same 10 leave-one-participant-out splits as the rules)

| Method | Macro F1 per participant (mean) | Pooled macro F1 (mean ± SD over seeds) | Accuracy (range over seeds) |
|---|---|---|---|
| Rules, tuned | 0.714 | 0.758 | 0.760 |
| TCN, features only | 0.794 | 0.820 ± 0.029 | 0.77 to 0.85 |
| TCN, landmarks and features | 0.637 | 0.702 ± 0.035 | 0.66 to 0.75 |

Confusion matrix, TCN features only, summed over 5 seeds (rows true, columns predicted):

| | correct | incorrect |
|---|---|---|
| correct | 414 | 86 |
| incorrect | 94 | 406 |

Per-participant macro F1:

| | s01 | s02 | s03 | s04 | s05 | s06 | s07 | s08 | s09 | s10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Rules, tuned | 0.85 | 0.85 | 0.95 | 0.75 | 0.33 | 0.33 | 0.44 | 0.79 | 0.95 | 0.90 |
| TCN, features only | 0.83 | 0.70 | 1.00 | 0.81 | 0.58 | 0.33 | 0.96 | 0.85 | 0.95 | 0.93 |
| TCN, landmarks and features | 0.63 | 0.80 | 0.39 | 0.89 | 0.33 | 0.33 | 0.55 | 0.78 | 0.87 | 0.79 |

Paired comparison against the rules (exact Wilcoxon signed-rank test over the 10 participants):

- TCN, features only: +0.081 mean difference, better for 6 of 10 participants, p = 0.164.
- TCN, landmarks and features: -0.077 mean difference, better for 2 of 10, p = 0.383.

Prediction time: about 0.12 ms per repetition for the TCN vs under 0.01 ms for the rules, after pose extraction. Both are negligible next to running MediaPipe on video.

### Observations

1. **The features-only TCN scores higher than the rules**, mostly by fixing the participants the rules could not handle: s07 goes from 0.44 to 0.96 and s05 from 0.33 to 0.58. Looking at the whole movement over time seems to cope better with each person's own baseline than three fixed cut-offs.
2. **The difference is not statistically significant** (p = 0.164 with 10 participants). The honest claim for the report is "higher on average and on 6 of 10 participants, but not significant at this sample size", in line with the proposal's framing of improvement as a hypothesis.
3. **Adding raw joint coordinates hurts.** With 44 inputs and about 180 training repetitions per fold, the model overfits: the inner validation picks a median of 6 epochs, vs 10 for features only, and the scores are lower and less stable. The hand-designed angle features carry the useful information more compactly.
4. **s06 scores 0.33 under every method**, meaning every repetition gets the same label. Their correct squats already lean about as much as other people's incorrect ones (see week 3), so a model trained on other people cannot tell their two classes apart. A short per-person calibration (recording a few reference squats first) is a possible extension to mention in future work.
5. Two TCN variants were compared, so reporting the better one carries a small selection effect. Both were specified in advance and both are reported.
