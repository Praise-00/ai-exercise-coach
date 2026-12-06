"""Build the final report PDF from results/*.json and the figures in this folder."""
import json
import os

import numpy as np
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
RES = os.path.join(ROOT, "results")
OUT = os.path.join(HERE, "Final_Report_Ogunrinde_Gbolabo.pdf")


def load(n):
    p = os.path.join(RES, n)
    return json.load(open(p)) if os.path.exists(p) else None


RULES, TCN, ST, WC = load("uiprmd_rules.json"), load("uiprmd_tcn.json"), load("uiprmd_stgcn.json"), load("webcam.json")
WC_SCORED = bool(WC and WC.get("scores"))


def runs_stats(runs):
    acc = [r["pooled"]["accuracy"] for r in runs]
    cm = np.sum([r["pooled"]["confusion"] for r in runs], 0)
    rec_c, rec_i = cm[0, 0] / cm[0].sum(), cm[1, 1] / cm[1].sum()
    return float(np.mean(acc)), rec_c, rec_i


rt, rf = RULES["rules_tuned"], RULES["rules_fixed"]
tf, tl = TCN["tcn_features_only"], TCN["tcn_landmarks_and_features"]
pp = lambda r: r["fold_macro_f1_mean"]  # noqa: E731
tf_pp, tl_pp = float(np.mean(tf["per_participant_f1_seed_mean"])), float(np.mean(tl["per_participant_f1_seed_mean"]))
tf_acc, tf_rc, tf_ri = runs_stats(tf["runs"])
tl_acc, tl_rc, tl_ri = runs_stats(tl["runs"])
if ST:
    st_pp = float(np.mean(ST["per_participant_f1_seed_mean"]))
    st_acc, st_rc, st_ri = runs_stats(ST["runs"])
    st_vs_rules, st_vs_tcn = ST["paired_vs_rules_tuned"], ST["paired_vs_tcn_features_only"]
    st_better_r = sum(d > 0 for d in st_vs_rules["diff"])
    st_better_t = sum(d > 0 for d in st_vs_tcn["diff"])
    st_epochs = int(np.median([e for r in ST["runs"] for e in r["epochs_per_fold"]]))
    st_seeds = len(ST["runs"])

# ------------------------------------------------------------------ styles
ss = getSampleStyleSheet()
body = ParagraphStyle("body", parent=ss["Normal"], fontName="Times-Roman", fontSize=11, leading=14.2,
                      spaceAfter=6, alignment=4)
h1 = ParagraphStyle("h1", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=12.5, spaceBefore=11,
                    spaceAfter=4, keepWithNext=1, textColor=colors.HexColor("#1f2933"))
h2 = ParagraphStyle("h2", parent=ss["Heading3"], fontName="Helvetica-Bold", fontSize=10.5, spaceBefore=6,
                    spaceAfter=2, keepWithNext=1, textColor=colors.HexColor("#1f2933"))
title = ParagraphStyle("title", parent=ss["Title"], fontName="Helvetica-Bold", fontSize=15.5, leading=19,
                       spaceAfter=6)
sub = ParagraphStyle("sub", parent=body, alignment=TA_CENTER, spaceAfter=2)
cap = ParagraphStyle("cap", parent=body, fontSize=9.5, leading=12, alignment=0,
                     textColor=colors.HexColor("#3d3d3a"))
cell = ParagraphStyle("cell", parent=body, fontSize=9.5, leading=11.5, alignment=0, spaceAfter=0)
cellb = ParagraphStyle("cellb", parent=cell, fontName="Times-Bold")
bullet = ParagraphStyle("bullet", parent=body, leftIndent=14, bulletIndent=3, spaceAfter=3)
ref = ParagraphStyle("ref", parent=body, fontSize=10, leading=12.5, leftIndent=16, firstLineIndent=-16,
                     alignment=0, spaceAfter=4)
box = ParagraphStyle("box", parent=body, backColor=colors.HexColor("#f3f2ee"), borderPadding=(7, 8, 7, 8),
                     spaceBefore=4, spaceAfter=12)


def P(t, s=body):
    return Paragraph(t, s)


def bullets(items):
    return [Paragraph(i, bullet, bulletText="•") for i in items]


def table(rows, widths, bold_rows=()):
    data = [[Paragraph(str(c), cellb if r == 0 or r in bold_rows else cell) for c in row]
            for r, row in enumerate(rows)]
    t = Table(data, colWidths=widths, hAlign="LEFT")
    t.setStyle(TableStyle([
        ("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black), ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black),
        ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black), ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)]))
    return t


def fig(name, width, caption):
    from PIL import Image as PI
    w, h = PI.open(os.path.join(HERE, name)).size
    return KeepTogether([Image(os.path.join(HERE, name), width=width, height=width * h / w), P(caption, cap)])


W = 6.7 * inch
s = []
s += [P("Squat Technique Assessment from Temporal Human Pose: Comparing Joint-Angle Rules, a Temporal "
        "Convolutional Network and ST-GCN", title),
      P("Final Project Report, ENSE 412: Machine Learning", sub),
      P("Student: Ogunrinde Gbolabo Praise (individual project)", sub),
      P("Instructor: Dr. Kin-Choong Yow. University of Regina, December 2026", sub), Spacer(1, 8)]

# ------------------------------------------------------------------ 1 summary
st_sum = (f", and a compact spatial temporal graph convolutional network (ST-GCN) reached {st_pp:.2f}"
          if ST else "")
s += [P("1. Project summary", h1), P(
    "This project asks whether sequences of estimated body-joint positions can classify a squat repetition as "
    "correct or incorrect, and whether learned temporal models do better than interpretable rules on joint "
    "angles. Using the 200 deep squat repetitions of the public UI-PRMD dataset (10 participants), three "
    "families of methods were compared under leave-one-participant-out evaluation: threshold rules on knee "
    "angle, trunk lean and inward knee movement; a small temporal convolutional network (TCN); and a compact "
    f"ST-GCN. The tuned rules reached a mean per-participant macro F1 of {pp(rt):.2f}, the TCN on eight angle "
    f"features reached {tf_pp:.2f}{st_sum}. None of the differences is statistically significant with ten "
    "participants. The same pipeline was then run on smartphone videos of consenting volunteers processed with "
    "MediaPipe Pose. Trained models did not transfer as whole classifiers, but the depth rule alone agreed with "
    "the manual labels on 88% of side-view repetitions, which locates the problem in specific features.", box)]

# ------------------------------------------------------------------ 2 problem
s += [P("2. Description of the problem", h1),
      P("Fitness and rehabilitation apps can count repetitions, but counting does not tell a person whether a "
        "movement was performed well. A trainer judges a squat by a few observable features: whether the hips "
        "reach knee height, whether the chest stays up, and whether the knees track over the feet. This project "
        "studies whether those judgements can be made automatically from a sequence of body-joint positions, "
        "which can be obtained either from a motion-capture system or, more cheaply, by running a pose "
        "estimator on an ordinary phone video."),
      P("The problem is harder than it looks for three reasons. First, the same squat looks different from "
        "different camera positions and for people of different heights and proportions, so raw coordinates "
        "cannot be compared directly. Second, what counts as \"deep enough\" or \"too much lean\" varies between "
        "people: a fixed threshold that suits one person can misjudge another. Third, labelled data for "
        "technique assessment is scarce. Public datasets contain a few hundred repetitions from about ten "
        "people, far less than the large action-recognition datasets that most skeleton models were designed for."),
      P("The system gives technique feedback against a written rubric. It is not a clinical assessment and does "
        "not predict injury. Following feedback on the proposal, the scope was narrowed from a complete coaching "
        "product to a method comparison with a small demonstration, and the title was changed to name the "
        "methods. Unlike Microsoft Kinect, no special depth sensor is needed for the video part: joint positions "
        "are estimated from ordinary RGB video.")]

# ------------------------------------------------------------------ 3 objectives
s += [P("3. Project objectives", h1)]
s += bullets([
    "Build one preprocessing pipeline that turns motion-capture data and phone video into the same skeleton "
    "and the same per-frame features, so every method can run on either source.",
    "Implement an interpretable rule baseline and evaluate it with thresholds chosen only on training participants.",
    "Implement a small TCN and a compact ST-GCN [6] and compare all methods on identical participant-disjoint "
    "splits, with macro F1, per-class recall, confusion matrices, paired tests and processing time.",
    "Collect a small set of consented phone videos, label them with a written rubric, and test whether models "
    "trained on motion-capture data transfer to video.",
    "Report honestly where the methods fail, rather than only where they succeed.",
])

# ------------------------------------------------------------------ 4 approaches
s += [P("4. Approaches and methodology", h1),
      fig("fig_pipeline.png", W, "<b>Figure 1.</b> Pipeline shared by both data sources. Only the pose step "
          "differs: Vicon markers for UI-PRMD, MediaPipe Pose landmarks for phone video."),
      P("4.1 Data", h2),
      P("<b>UI-PRMD</b> [5] contains ten movements, each performed ten times correctly and ten times "
        "incorrectly by ten healthy adults, recorded with a Vicon optical system (100 Hz, 39 markers) and a "
        "Kinect v2 (30 Hz). This project uses the deep squat (movement m01): 200 segmented repetitions, balanced "
        "per participant. The Vicon marker positions are used because they are absolute 3D coordinates. The "
        "Kinect positions are stored relative to each parent joint and would need forward kinematics through an "
        "undocumented skeleton, and the provided angle files were not used because the same angles had to be "
        "computable from phone video. The other nine movements are out of scope. UI-PRMD gives one label per "
        "repetition (correct or incorrect), not which fault occurred. The deep squat has previously been used "
        "for continuous quality scoring [4]; here it is used for binary classification."),
      P("<b>Phone videos.</b> Three adult volunteers recorded bodyweight squats with their own phones after "
        "signing a consent form (participant codes, local storage only, a withdrawal date and a deletion date). "
        "P01 recorded one side-view and three front-view clips, P02 one gym clip that turns between views, and "
        "P03 one side-view clip of a goblet squat holding a weight. Three further volunteers did not send "
        "videos in time. Repetitions are labelled per fault (0, 1 or uncertain) using a written rubric: depth "
        "and forward lean from the side view, inward knee movement from the front view."),
      P("4.2 Preprocessing and features", h2),
      P("Both sources are mapped to the same 12 joints: shoulders, hips, knees, ankles, heels and toes. Short "
        "gaps of up to 0.1 s are interpolated and longer gaps cause the repetition to be rejected. Every frame "
        "is centred on the mid-hip, rotated about the vertical axis so the person faces a common direction, and "
        "divided by the median torso length, which removes position, heading and body size. Eight features are "
        "computed per frame: left and right knee angle, left and right hip angle, trunk lean from vertical, "
        "squat depth (hip height above the knees in torso lengths) and left and right inward knee offset. Each "
        "repetition is resampled to 100 frames."),
      fig("fig_features.png", W, "<b>Figure 2.</b> UI-PRMD deep squat: per-repetition bottom knee angle and "
          "maximum trunk lean. Incorrect repetitions are shallower (larger knee angle) and lean more, but the "
          "two classes overlap."),
      P("4.3 Methods compared", h2)]
s += bullets([
    "<b>Joint-angle rules.</b> Each repetition is reduced to three numbers: bottom knee angle, maximum trunk "
    "lean and maximum inward knee offset. It is called incorrect if any threshold is exceeded. In the tuned "
    "version the three thresholds are chosen by grid search over training-set quantiles to maximise macro F1 "
    "(a rule may also be switched off). A fixed version uses textbook values with no tuning: knee angle above "
    "90 degrees or trunk lean above 30 degrees. Every decision comes with a reason such as \"did not squat "
    "deep enough (bottom knee angle 104, limit 98)\".",
    "<b>Temporal convolutional network.</b> Following [1], three residual blocks of dilated 1D convolutions "
    "over time (dilations 1, 2, 4; kernel 5; 32 channels; dropout 0.3), then mean and max pooling into one "
    "output. Two input variants were fixed before any result was seen: the 8 features only, and the 8 "
    "features plus the 36 normalized joint coordinates.",
    "<b>Compact ST-GCN.</b> Following [6]: graph convolutions over the 12-joint skeleton using the spatial "
    "configuration partition (the joint itself, neighbours closer to the mid-hip, neighbours further away) "
    "with learnable edge importance, each followed by a temporal convolution (kernel 9), three blocks of 16, "
    "32 and 32 channels, residual connections and global pooling. Inputs are joint positions and velocities. "
    "The original ST-GCN has ten blocks of up to 256 channels and was trained on tens of thousands of clips; "
    "with about 180 training repetitions per fold it was scaled down to avoid overfitting.",
])
s += [P("4.4 Evaluation protocol", h2),
      P("All UI-PRMD results use leave-one-participant-out evaluation: ten folds, each testing one "
        "participant's 20 repetitions with a model fit only on the other nine. Every threshold, normalization "
        "statistic and stopping epoch is chosen from training participants only. For the networks, two "
        "training participants are held back to choose the number of epochs (lowest smoothed validation loss), "
        "then the model is retrained on all nine. Reported metrics are macro F1 averaged over participants, "
        "accuracy, per-class recall, confusion matrices and prediction time. Network results are averaged over "
        "several random seeds, and methods are compared per participant with an exact Wilcoxon signed-rank "
        "test. For the phone videos, all models are trained on the full UI-PRMD set and applied unchanged.")]

# ------------------------------------------------------------------ 5 implementation
s += [P("5. Implementation details", h1),
      P("The system is written in Python and organised as a small package with scripts and tests "
        "(github.com/Praise-00/ai-exercise-coach). Volunteer videos, pose files and labels are kept out of the "
        "repository.")]
s.append(table([
    ["Component", "Implementation"],
    ["Pose estimation", "MediaPipe Pose (BlazePose, 33 landmarks [2]), world coordinates in metres, model complexity 1"],
    ["Preprocessing", "NumPy: joint mapping, gap filling, normalization, 8 features, resampling to 100 frames"],
    ["Rules", "NumPy grid search over 19 quantile thresholds per rule (plus off), maximising macro F1"],
    ["TCN and ST-GCN", "PyTorch, AdamW (lr 0.001, weight decay 0.001), batch 32, input noise, left-right mirror "
                       "augmentation, CPU training"],
    ["Repetition segmentation", "Automatic proposals from the hip-height trace, checked and corrected by hand"],
    ["Labelling aids", "Review videos with frame numbers and skeleton overlay, five-frame contact sheets"],
    ["Testing", "24 pytest unit tests: angle maths, invariance to position, heading and scale, gap filling, "
                "leave-one-out splits, rule logic, network shapes and learning on synthetic data"],
], [1.6 * inch, 5.1 * inch]))
s += [Spacer(1, 6), P("Several implementation problems shaped the final design:")]
s += bullets([
    "<b>Kinect versus Vicon.</b> Inspection showed that UI-PRMD's Kinect positions are relative to parent "
    "joints, which is why only Vicon is used. The Vicon \"hip\" is approximated as the mean of the pelvis "
    "markers (ASIS and PSIS), which sits above the true hip joint and inflates measured trunk lean.",
    "<b>Phone rotation.</b> Phones store portrait video as landscape frames with a rotation flag. The first "
    "pose extraction ignored the flag, so the pose model saw people lying sideways. The fix applies the "
    "rotation before extraction, and the error was caught only by overlaying skeletons on the frames.",
    "<b>Occlusion in side views.</b> From the side, the far leg is hidden and MediaPipe reports low "
    "visibility for it. Masking low-visibility joints rejected every side-view repetition, so all landmarks "
    "are kept and MediaPipe's own estimates of hidden joints are used.",
    "<b>MediaPipe versions.</b> Current MediaPipe needs a model file downloaded at run time; an earlier "
    "release with the model built in was used where the download was blocked. Both produce the same output format.",
])

# ------------------------------------------------------------------ 6 results
s += [P("6. Results", h1), P("6.1 UI-PRMD, leave one participant out", h2)]
rows = [["Method", "Macro F1 per participant", "Accuracy", "Recall: correct / incorrect"],
        ["Rules, fixed textbook thresholds", f"{pp(rf):.2f}", f"{rf['pooled']['accuracy']:.2f}",
         f"{rf['pooled']['correct']['recall']:.2f} / {rf['pooled']['incorrect']['recall']:.2f}"],
        ["Rules, tuned on training folds", f"{pp(rt):.2f}", f"{rt['pooled']['accuracy']:.2f}",
         f"{rt['pooled']['correct']['recall']:.2f} / {rt['pooled']['incorrect']['recall']:.2f}"],
        ["TCN, 8 features (5 seeds)", f"{tf_pp:.2f}", f"{tf_acc:.2f}", f"{tf_rc:.2f} / {tf_ri:.2f}"],
        ["TCN, 8 features + 36 coordinates (5 seeds)", f"{tl_pp:.2f}", f"{tl_acc:.2f}", f"{tl_rc:.2f} / {tl_ri:.2f}"]]
if ST:
    rows.append([f"ST-GCN, compact ({st_seeds} seeds)", f"{st_pp:.2f}", f"{st_acc:.2f}", f"{st_rc:.2f} / {st_ri:.2f}"])
best = 1 + int(np.argmax([float(r[1]) for r in rows[1:]]))
s.append(KeepTogether([P("<b>Table 1.</b> Deep squat, 10 participants, 200 repetitions. Network results are "
                         "means over random seeds.", cap),
                       table(rows, [2.75 * inch, 1.45 * inch, 0.8 * inch, 1.7 * inch], bold_rows=(best,))]))
s += [Spacer(1, 8), fig("fig_participants.png", W, "<b>Figure 3.</b> Macro F1 for each held-out participant. "
                        "The dashed line at 0.33 is the score when every repetition receives the same label.")]
s += bullets([
    f"<b>Fixed thresholds fail</b> (macro F1 {pp(rf):.2f}). The 30 degree lean limit flags almost every correct "
    "squat, partly because the pelvis-marker hip point inflates lean. Fixed thresholds have to be adapted to "
    "the measurement setup.",
    f"<b>The TCN on 8 features scores higher than the tuned rules</b> ({tf_pp:.2f} against {pp(rt):.2f}) and "
    f"is better for 6 of 10 participants, mainly those the rules cannot handle (s07 rises from 0.44 to 0.96). "
    f"The paired difference is not significant (p = {tf['paired_vs_rules']['wilcoxon_p']:.2f}).",
    f"<b>Adding raw coordinates hurts the TCN</b> ({tl_pp:.2f}). With 44 inputs and about 180 training "
    "repetitions it overfits within a few epochs. The compact angle features carry the useful information "
    "better at this data size.",
])
if ST:
    s += bullets([
        f"<b>ST-GCN</b> reached {st_pp:.2f}, better than the rules for {st_better_r} of 10 participants "
        f"(p = {st_vs_rules['wilcoxon_p']:.2f}) and better than the TCN for {st_better_t} of 10 "
        f"(p = {st_vs_tcn['wilcoxon_p']:.2f}). Its inner validation chose a median of {st_epochs} epochs. "
        f"It was also the least stable method: pooled macro F1 ranged from {min(r['pooled']['macro_f1'] for r in ST['runs']):.2f} to {max(r['pooled']['macro_f1'] for r in ST['runs']):.2f} across its {st_seeds} seeds, so a single training run would give a misleading picture. "
        + ("Working directly on joint coordinates, it faces the same small-data problem as the TCN with "
           "coordinates, which supports the view that architecture matters less here than the amount of data."
           if st_pp < tf_pp else
           "Its graph structure appears to use the skeleton more efficiently than raw coordinates fed to the TCN."),
    ])
s += bullets([
    "<b>One participant defeats every method.</b> Participant s06 scores 0.33 under all methods: their correct "
    "squats already lean as far as most people's incorrect ones, so a model trained on others cannot separate "
    "their two classes. Each person's incorrect squats are worse than their own correct ones, but from a "
    "different starting level.",
    "<b>Speed is not a constraint.</b> After pose extraction, the rules classify a repetition in under 0.01 ms "
    "and the TCN in about 0.1 ms on a laptop CPU; running the pose estimator on the video dominates the cost.",
])

s += [P("6.2 Phone videos: transfer from motion capture to video", h2)]
if WC:
    reps = WC["reps"]
    sc = WC["scores"]
    n_lab = sum(r["overall"] in ("correct", "incorrect") for r in reps)
    n_unc = len(reps) - n_lab
    side = [r for r in reps if r["view"] == "side" and r["overall"] in ("correct", "incorrect")]
    front = [r for r in reps if r["view"] == "front" and r["overall"] in ("correct", "incorrect")]
    s += [P(f"The volunteer clips gave {len(reps)} repetitions after manual correction of the automatic "
            f"boundaries: {len(side)} labelled side-view repetitions ({sum(r['overall'] == 'incorrect' for r in side)} "
            f"incorrect, all for insufficient depth), {len(front)} front-view repetitions (none with inward knee "
            f"movement) and {n_unc} marked uncertain and excluded. Every model was trained on all 200 UI-PRMD "
            "repetitions and applied unchanged."),
          fig("fig_webcam.png", 6.0 * inch, "<b>Figure 4.</b> Bottom knee angle against maximum trunk lean for "
              "UI-PRMD repetitions and the phone-video repetitions (diamonds).")]
    rows = [["Method", "Side view: accuracy", "Side view: macro F1", "Front view: accuracy"]]
    for m, nm in (("rules_tuned", "Rules, tuned"), ("tcn_features_only", "TCN, 8 features"), ("stgcn", "ST-GCN")):
        if f"side:{m}" in sc:
            rows.append([nm, f"{sc['side:' + m]['accuracy']:.2f}", f"{sc['side:' + m]['macro_f1']:.2f}",
                         f"{sc['front:' + m]['accuracy']:.2f}"])
    s.append(KeepTogether([P("<b>Table 2.</b> Models trained on UI-PRMD, tested on the labelled phone-video "
                             "repetitions (correct or incorrect overall).", cap),
                           table(rows, [2.2 * inch, 1.5 * inch, 1.5 * inch, 1.5 * inch])]))
    rd, rl, rk = sc["rule_depth"], sc["rule_lean"], sc["rule_knee_in"]
    acc = lambda d: f"{d['accuracy'] * 100:.0f}%"  # noqa: E731
    cnt = lambda d: sum(map(sum, d["confusion"]))  # noqa: E731
    s.append(Spacer(1, 6))
    s.append(KeepTogether([P("<b>Table 3.</b> Each rule checked against the label for its own fault.", cap),
                           table([["Rule", "Repetitions", "Agreement with label", "Errors"],
                                  ["Insufficient depth (side view)", str(cnt(rd)), acc(rd),
                                   f"{rd['confusion'][1][0]} shallow reps missed, {rd['confusion'][0][1]} false alarms"],
                                  ["Excessive lean (side view)", str(cnt(rl)), acc(rl),
                                   "no lean faults were present, so only false alarms can be checked"],
                                  ["Inward knee movement (front view)", str(cnt(rk)), acc(rk),
                                   f"fired on all {cnt(rk)} reps, none of which had the fault"]],
                                 [2.1 * inch, 0.9 * inch, 1.3 * inch, 2.4 * inch])]))
    s += [Spacer(1, 6),
          P("As whole classifiers, all three models fail on video: they call almost every repetition incorrect, "
            "including all front-view repetitions, which had no faults. On the side view this happens to give 76% "
            "accuracy only because most side-view repetitions really were incorrect; macro F1 is 0.43 and no "
            "correct repetition is recognised. Table 3 shows where the failure comes from. The depth rule, which "
            f"uses only the knee angle, agrees with the labels on {acc(rd)} of repetitions with no false alarms, "
            "so knee angle transfers well from motion capture to video. The inward-knee rule fires on every "
            "repetition. Its threshold was learned from Vicon's lateral knee and ankle skin markers, while "
            "MediaPipe estimates joint centres, so the same quantity is offset between the two systems. Because "
            "the rules combine faults with OR, this one miscalibrated feature makes every repetition "
            "\"incorrect\", and the networks, which use the same features, fail in the same way."),
          P("The labels have their own limits: one annotator, no second-rater agreement, and depth was judged "
            "from the video with the skeleton overlay visible, which may bring the labels closer to the pose "
            "estimate. P03 held a weight, which the UI-PRMD squats did not include. Even so, the pattern is clear: "
            "features measured the same way by both systems (joint angles) transfer, and features that depend "
            "on marker placement do not. Thresholds and models must be recalibrated on video data, feature by "
            "feature, before the system can be used with a phone.")]
else:
    s += [P("Phone-video results were not available when this report was built.")]

# ------------------------------------------------------------------ 7 conclusion
s += [P("7. Conclusion and future work", h1),
      P(f"On motion-capture data, all trained methods clearly beat textbook thresholds, and a small TCN on "
        f"eight joint-angle features gave the best average result ({tf_pp:.2f} macro F1 per participant). "
        "However, no learned model is significantly better than tuned angle rules with ten participants, and "
        "the rules have the advantage of explaining every decision. Feeding raw coordinates to the networks "
        "made them worse, not better, at this data size. The main obstacles are not the choice of architecture "
        "but individual differences between people and the gap between motion-capture and video measurements. On "
        "phone video, the knee-angle depth rule transferred well while the inward-knee measure did not, so "
        "recalibration can be targeted at specific features rather than the whole system."),
      P("Future work, in order of expected value:")]
s += bullets([
    "<b>Recalibrate for video.</b> Collect a larger labelled phone-video set (ideally ten or more people with "
    "both views) and fit thresholds and models on video data directly, instead of transferring from motion capture.",
    "<b>Per-person calibration.</b> Record a few reference squats from each user and express every repetition "
    "relative to that baseline, which targets the failures seen for participants s06 and s07.",
    "<b>Per-fault evaluation.</b> UI-PRMD has no per-fault labels; a video set labelled with the rubric would "
    "allow depth, lean and knee movement to be evaluated separately, including front-view knee tracking.",
    "<b>Inter-rater agreement.</b> Have a second person label a subset and report Cohen's kappa, to know how "
    "reliable the labels themselves are.",
    "<b>Larger pretrained skeleton models.</b> Models such as SkateFormer [3] pretrained on large action "
    "datasets and fine-tuned on squats may avoid the overfitting seen when training from scratch.",
])

# ------------------------------------------------------------------ refs
s += [P("References", h1)]
for r in [
    "[1] S. Bai, J. Z. Kolter, and V. Koltun, \"An empirical evaluation of generic convolutional and recurrent "
    "networks for sequence modeling,\" arXiv:1803.01271, 2018.",
    "[2] V. Bazarevsky, I. Grishchenko, K. Raveendran, T. Zhu, F. Zhang, and M. Grundmann, \"BlazePose: "
    "On-device real-time body pose tracking,\" arXiv:2006.10204, 2020.",
    "[3] J. Do and M. Kim, \"SkateFormer: Skeletal-temporal transformer for human action recognition,\" in "
    "<i>Proc. European Conference on Computer Vision (ECCV)</i>, 2024. arXiv:2403.09508.",
    "[4] Y. Liao, A. Vakanski, and M. Xian, \"A deep learning framework for assessing physical rehabilitation "
    "exercises,\" <i>IEEE Transactions on Neural Systems and Rehabilitation Engineering</i>, vol. 28, no. 2, "
    "pp. 468-477, 2020.",
    "[5] A. Vakanski, H.-P. Jun, D. Paul, and R. Baker, \"A data set of human body movements for physical "
    "rehabilitation exercises,\" <i>Data</i>, vol. 3, no. 1, Art. 2, 2018.",
    "[6] S. Yan, Y. Xiong, and D. Lin, \"Spatial temporal graph convolutional networks for skeleton-based "
    "action recognition,\" in <i>Proc. AAAI Conference on Artificial Intelligence</i>, vol. 32, no. 1, 2018.",
]:
    s.append(P(r, ref))


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8.5)
    canvas.setFillColor(colors.HexColor("#6b6a63"))
    canvas.drawRightString(letter[0] - 0.9 * inch, 0.55 * inch, f"Page {doc.page}")
    canvas.drawString(0.9 * inch, 0.55 * inch, "Ogunrinde Gbolabo Praise, ENSE 412 final project report")
    canvas.restoreState()


SimpleDocTemplate(OUT, pagesize=letter, leftMargin=0.9 * inch, rightMargin=0.9 * inch, topMargin=0.8 * inch,
                  bottomMargin=0.85 * inch, title="Squat Technique Assessment: Final Report",
                  author="Ogunrinde Gbolabo Praise").build(s, onFirstPage=footer, onLaterPages=footer)
print(OUT)
