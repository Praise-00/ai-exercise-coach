# Squat Technique Rubric

Version 0.1 (draft). This rubric defines what "correct" means in this project. Labels are assigned by watching the video, using the visual criteria below. They are assigned before, and independently of, the rule-based baseline's angle thresholds.

## Movement

Bodyweight squat, feet about shoulder width, arms held forward or crossed on the chest. No added load.

## Recording setup

- Camera fixed at roughly hip height, 2.5 to 3 m from the participant, landscape orientation.
- Whole body in frame for the whole repetition, including feet and head.
- Side view: camera perpendicular to the participant (sagittal plane).
- Front view: participant faces the camera.
- Plain background and even lighting where possible. Fitted clothing so knees and hips are visible.

## Labels

Each repetition gets one value per fault: `0` (not present), `1` (present), or `U` (uncertain). Faults are independent, so a repetition can have more than one.

| Fault | Assessed from | Mark `1` when | Mark `0` when |
|---|---|---|---|
| Insufficient depth | Side view | At the lowest point, the hip crease is clearly above the top of the knee (thigh has not reached parallel with the floor). | Hip crease is level with or below the top of the knee. |
| Excessive forward lean | Side view | At or near the lowest point, the chest drops so that the torso is clearly more inclined than the shins and the shoulders travel well ahead of the knees. | Torso stays roughly parallel to the shins. |
| Inward knee movement | Front view | During descent or ascent, either knee moves visibly inside the line from hip to ankle (knee centre inside the big toe). | Knees track over the feet throughout. |

**Overall label:** `correct` if every fault assessable from that view is `0`; `incorrect` if any is `1`; `uncertain` if none is `1` and at least one is `U`.

A side-view clip is not labelled for inward knee movement, and a front-view clip is not labelled for depth or forward lean. Leave those cells blank.

## When to mark uncertain

- The criterion is borderline (for example, hip crease about level with the knee and hard to call).
- A relevant joint is hidden by clothing, an arm, or the frame edge.
- The camera view is noticeably off-angle.
- The repetition is incomplete or interrupted.

Uncertain repetitions are excluded from training and from headline metrics, and their count is reported.

## Movement phase

Where a fault is present, note the phase: `descent`, `bottom`, or `ascent`.

## Session plan per participant

For each view (side, then front):

1. 5 repetitions at the participant's natural technique.
2. 3 repetitions deliberately shallow (side view only).
3. 3 repetitions with a deliberate forward lean (side view only).
4. 3 repetitions with knees drifting slightly inward (front view only, optional, mild, and skipped on request).

Label what is actually visible in the clip, not what the participant was asked to do.

## Annotation record

One row per repetition in `data/webcam/labels.csv`:

`participant, view, clip, rep, start_frame, end_frame, depth, lean, knee_in, phase, overall, annotator, notes`

## Second review

A second reviewer independently labels a subset (target: 20 percent of repetitions, spread across participants). Report percent agreement and Cohen's kappa per fault. Disagreements are discussed and either resolved or set to `U`.

## Limits

These criteria describe observable agreement with this rubric from a single camera view. They do not establish that a squat is safe or unsafe for a given person.
