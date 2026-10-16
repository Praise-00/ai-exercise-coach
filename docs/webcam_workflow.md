# Webcam workflow: from recording to dataset

Run everything from the project folder on your own computer, after `pip install -r requirements.txt`.

## 1. Record

Follow the setup and session plan in `docs/rubric.md`. Save one clip per participant per view, named with the participant code:

```
data/webcam/videos/P01_side.mp4
data/webcam/videos/P01_front.mp4
```

## 2. Extract pose

```
python scripts/extract_pose.py data/webcam/videos/P01_side.mp4 data/webcam/videos/P01_front.mp4
```

- The first run downloads the MediaPipe model to `models/` (about 9 MB).
- Writes `data/webcam/pose/P01_side.npz` and so on.
- A warning appears if the person is missing in more than 10% of frames. If so, check framing and lighting, and re-record if needed.

## 3. Propose repetition boundaries

```
python scripts/segment_reps.py data/webcam/pose/P01_side.npz data/webcam/pose/P01_front.npz
```

- Adds one row per detected squat to `data/webcam/labels.csv`, with start and end frames filled in and the label columns blank.
- Saves review images in `data/webcam/review/`:
  - `P01_side_trace.png`: hip height over time with each proposed rep shaded. Check that the count matches what was performed.
  - `P01_side_rep3.jpg`: five frames (start, descent, bottom, ascent, end) with the skeleton drawn. Use these to label quickly, and open the video when a call is unclear.

## 4. Check and label

Open `data/webcam/labels.csv` in Excel or any spreadsheet program.

1. Fix `start_frame` or `end_frame` if a proposal is off, and delete rows that are not real repetitions.
2. Fill the fault columns using `docs/rubric.md`: `0`, `1`, or `U` (uncertain).
   - Side view: `depth` and `lean`. Leave `knee_in` blank.
   - Front view: `knee_in`. Leave `depth` and `lean` blank.
3. `phase` (descent, bottom, ascent) is optional, but fill it in when a fault is present.
4. Leave `overall` blank and it is worked out from the faults. Put your initials in `annotator`.
5. Label from what is visible, not from what the participant was asked to do.

For the second-reviewer check, copy the CSV, clear the label columns for about 20% of the reps, and have the reviewer fill them in independently.

## 5. Build the dataset

```
python scripts/build_webcam_dataset.py
```

Writes `data/processed/webcam.npz` in the same format as the UI-PRMD file, plus `view` and per-fault labels. It prints counts per view and per fault, and lists every skipped rep with the reason (uncertain, unlabelled, too many missing landmarks).

## Privacy

Videos, pose files, review images and labels all sit under `data/`, which git ignores. Nothing from volunteers is committed to the repo.
