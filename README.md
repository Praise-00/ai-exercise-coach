# AI Exercise Coach

Pose-based squat technique assessment. Individual course project by Ogunrinde Gbolabo Praise.

## Research question

Can temporal human-pose information automatically classify correct and incorrect exercise technique, and does a learned temporal model outperform rules based on joint angles?

## Scope

- Minimum deliverable: squat assessment with binary correct or incorrect labels.
- Where annotations allow: separate (non-exclusive) labels for insufficient depth, excessive forward lean, and inward knee movement.
- Two methods on identical participant-disjoint splits: an angle and range-of-motion rule baseline, and a small temporal convolutional network.
- Output is technique feedback against the written rubric in `docs/rubric.md`. It is not clinical assessment or injury prediction.

## Layout

```
src/coach/
  preprocess.py   canonical joints, gap filling, normalization, features, resampling
  uiprmd.py       UI-PRMD Vicon loader and dataset builder
  video.py        MediaPipe pose extraction from video
  segment.py      repetition boundary proposals from hip height
  webcam.py       labels.csv + pose files -> webcam dataset
  rules.py        rule-based baseline
  model.py        temporal convolutional network
  evaluate.py     leave-one-participant-out evaluation and metrics
  app.py          Streamlit interface
scripts/
  inspect_uiprmd.py         dataset inventory and class balance report
  build_uiprmd_dataset.py   preprocessed deep squat dataset (.npz)
  run_baseline.py           leave-one-participant-out evaluation of the rule baseline
  run_tcn.py                temporal model evaluation and paired comparison
  extract_pose.py           video -> pose landmarks
  segment_reps.py           proposed reps, labels.csv rows, review images
  build_webcam_dataset.py   labelled webcam reps -> dataset (.npz)
results/                    raw evaluation output (JSON)
tests/                      pytest suite for preprocessing
docs/
  data_notes.md       UI-PRMD findings, joint mapping, limitations
  results.md          results log, updated as each method is evaluated
  rubric.md           annotation criteria
  webcam_workflow.md  record, extract, segment, label, build
  consent_form.md     volunteer consent form
  recruitment_message.md
data/                 git-ignored; datasets and recordings stay local
```

## Setup

```
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Data

1. Download UI-PRMD (Vakanski et al., 2018): Segmented Movements and Incorrect Segmented Movements. The University of Idaho page may return 403; the OpenDataLab mirror (OpenDataLab/UI-PRMD) has the same files. Unzip under `data/ui-prmd/`.
2. Run `python scripts/inspect_uiprmd.py data/ui-prmd` to get the file inventory, joint counts, and class balance.
3. Run `python scripts/build_uiprmd_dataset.py data/ui-prmd data/processed/uiprmd_m01.npz` to build the preprocessed deep squat dataset (Vicon positions, 12 joints, 100 frames per rep, 8 feature trajectories).

See `docs/data_notes.md` for what the dataset contains, why Vicon is used instead of Kinect, and the limitations.

## Tests

```
pytest -q
```

Volunteer recordings go under `data/webcam/` using participant codes only (P01, P02, ...). Nothing in `data/` is committed.

## Schedule (due before Dec 1, 2026)

| Dates | Work |
|---|---|
| Oct 3 to 11 | Repo, UI-PRMD inspection, rubric, consent form, recruitment |
| Oct 12 to 18 | Preprocessing pipeline |
| Oct 19 to 25 | Rule baseline and evaluation harness |
| Oct 26 to Nov 1 | Temporal convolutional network, first comparison. Nov 1: decide on webcam fallback if fewer than five volunteers |
| Nov 2 to 11 | Record volunteers, segment repetitions, annotate, webcam evaluation |
| Nov 12 to 17 | Interface |
| Nov 18 to 22 | Report and demo |
| Nov 23 to 30 | Buffer |

## References

- Bazarevsky et al. (2020). BlazePose: On-device real-time body pose tracking.
- Do & Kim (2024). SkateFormer: Skeletal-temporal transformer for human action recognition.
- Vakanski et al. (2018). A data set of human body movements for physical rehabilitation exercises.
- Yan et al. (2018). Spatial temporal graph convolutional networks for skeleton-based action recognition.
