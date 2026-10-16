# Data notes: UI-PRMD

Findings from inspecting the dataset (Oct 15, 2026). These feed the report's data and limitations sections.

## Source

- UI-PRMD, Vakanski et al. (2018), public domain (PDDL v1.0).
- The University of Idaho page returned HTTP 403, so the data was obtained from the OpenDataLab mirror (OpenDataLab/UI-PRMD, 924.6 MB). File names and counts match the paper.
- Downloaded: Segmented Movements and Incorrect Segmented Movements (Kinect and Vicon, positions and angles).

## Inventory (from `scripts/inspect_uiprmd.py`)

| Sensor | Files per set | Columns | Frames per rep (median) | Rate |
|---|---|---|---|---|
| Kinect | 1000 | 66 (22 joints × 3) | 71 | 30 Hz |
| Vicon | 990 (m03 has 90) | 117 (39 markers × 3) | 236 | 100 Hz |

Deep squat (m01): 10 subjects × 10 correct + 10 incorrect repetitions, for both sensors. 200 reps, perfectly balanced per subject.

## Which sensor is used, and why

- **Kinect positions are relative.** Only the waist is absolute; the other 21 joints are offsets from their parent joint and barely change over a repetition. Recovering absolute positions needs forward kinematics through the joint angles (YXZ Euler) and a skeleton hierarchy the paper does not fully document. Out of scope.
- **Vicon positions are absolute marker coordinates** in mm, z up, subject facing +x, left at +y. Used directly.
- In the m01 Vicon files, 43 of about 46,000 marker-frames are dropped markers (stored as all zeros). They are treated as gaps; no NaNs and no rejected reps.

## Mapping to the 12 canonical joints

| Canonical | Vicon markers | MediaPipe index |
|---|---|---|
| shoulder | LSHO / RSHO | 11 / 12 |
| hip | mean of LASI+LPSI / RASI+RPSI | 23 / 24 |
| knee | LKNE / RKNE | 25 / 26 |
| ankle | LANK / RANK | 27 / 28 |
| heel | LHEE / RHEE | 29 / 30 |
| toe | LTOE / RTOE | 31 / 32 |

Limitations to state in the report:

- The Vicon "hip" is a pelvis-marker proxy that sits above the true hip joint centre. As a result, `depth` stays positive even in a full squat, and hip angle and trunk lean read a few degrees differently than they would from a hip joint centre.
- Knee and ankle are lateral skin markers, not joint centres. That adds a constant offset to `knee_in`; changes over the repetition are still meaningful.
- MediaPipe landmarks are model estimates of joint locations, so UI-PRMD results and webcam results are reported separately and are not assumed to transfer.

## Labels

- One binary label per repetition. The paper defines the incorrect deep squat as: "does not maintain upright trunk posture, unable to squat past parallel, demonstrates knee valgus collapse or trunk flexion greater than 30°". Subjects chose how to perform it badly, so **there are no per-fault labels**.
- Fault-specific results (depth, lean, knee-in) can therefore only come from the webcam data annotated with `docs/rubric.md`.

## First look at the preprocessed features

Median across repetitions of each repetition's extreme value (`scripts/build_uiprmd_dataset.py`):

| Feature | Correct | Incorrect |
|---|---|---|
| min knee angle (L / R) | 74° / 70° | 94° / 93° |
| min hip angle (L / R) | 65° / 69° | 79° / 79° |
| max trunk lean | 35° | 43° |
| min depth (torso lengths) | 0.15 | 0.37 |
| max knee-in (L / R) | -0.06 / -0.06 | -0.05 / -0.04 |

Incorrect repetitions are mainly shallower and more forward-leaning. Knee-in barely separates the classes at the median, so valgus may be rare in this set. These are descriptive medians only; thresholds for the rule baseline must be chosen on training folds (week 3).
