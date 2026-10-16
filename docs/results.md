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
