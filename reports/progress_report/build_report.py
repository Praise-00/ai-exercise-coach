from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer,
                                Table, TableStyle)

import os
HERE = os.path.dirname(os.path.abspath(__file__)) + "/"
OUT = HERE + "Progress_Report_Ogunrinde_Gbolabo.pdf"

ss = getSampleStyleSheet()
body = ParagraphStyle("body", parent=ss["Normal"], fontName="Times-Roman", fontSize=11,
                      leading=14.2, spaceAfter=6, alignment=4)
h1 = ParagraphStyle("h1", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=12.5,
                    spaceBefore=10, spaceAfter=4, keepWithNext=1, textColor=colors.HexColor("#1f2933"))
h2 = ParagraphStyle("h2", parent=ss["Heading3"], fontName="Helvetica-Bold", fontSize=10.5,
                    spaceBefore=6, spaceAfter=2, keepWithNext=1, textColor=colors.HexColor("#1f2933"))
title = ParagraphStyle("title", parent=ss["Title"], fontName="Helvetica-Bold", fontSize=15.5,
                       leading=19, spaceAfter=6)
sub = ParagraphStyle("sub", parent=body, alignment=TA_CENTER, spaceAfter=2)
cap = ParagraphStyle("cap", parent=body, fontSize=9.5, leading=12, alignment=0,
                     textColor=colors.HexColor("#3d3d3a"))
cell = ParagraphStyle("cell", parent=body, fontSize=9.5, leading=11.5, alignment=0, spaceAfter=0)
cellb = ParagraphStyle("cellb", parent=cell, fontName="Times-Bold")
bullet = ParagraphStyle("bullet", parent=body, leftIndent=14, bulletIndent=3, spaceAfter=3)
ref = ParagraphStyle("ref", parent=body, fontSize=10, leading=12.5, leftIndent=16,
                     firstLineIndent=-16, alignment=0, spaceAfter=4)
summary_box = ParagraphStyle("sum", parent=body, backColor=colors.HexColor("#f3f2ee"),
                             borderPadding=(7, 8, 7, 8), spaceBefore=4, spaceAfter=12)

SUMMARY = (
    "This project asks whether temporal human-pose information can classify squat technique as "
    "correct or incorrect, and whether a learned temporal model outperforms interpretable "
    "joint-angle rules. Using the deep squat recordings in the public UI-PRMD dataset "
    "(10 participants, 200 repetitions), I compare tuned angle and depth rules with a small "
    "temporal convolutional network under leave-one-participant-out evaluation. The network "
    "reached a mean per-participant macro F1 of 0.79 against 0.71 for the rules, although the "
    "difference is not yet statistically significant. Remaining work adds an ST-GCN comparison "
    "and tests the pipeline on consented smartphone videos processed with MediaPipe."
)
assert len(SUMMARY.split()) <= 100, len(SUMMARY.split())


def P(t, s=body):
    return Paragraph(t, s)


def bullets(items):
    return [Paragraph(i, bullet, bulletText="•") for i in items]


def table(rows, widths, header=True, bold_rows=()):
    data = [[Paragraph(str(c), cellb if (header and r == 0) or r in bold_rows else cell)
             for c in row] for r, row in enumerate(rows)]
    t = Table(data, colWidths=widths, hAlign="LEFT")
    style = [
        ("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black),
        ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
    ]
    if header:
        style.append(("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black))
    t.setStyle(TableStyle(style))
    return t


s = []
s += [P("Squat Technique Assessment from Temporal Human Pose: Comparing a Temporal "
        "Convolutional Network with Joint-Angle Rules", title),
      P("Project Progress Report", sub),
      P("Student: Ogunrinde Gbolabo Praise (individual project)", sub),
      P("University of Regina, October 2026", sub), Spacer(1, 8)]

s += [P("Project summary", h1), P(SUMMARY, summary_box)]

# ------------------------------------------------------------------ problem
s += [P("1. Problem description", h1),
      P("Counting squats or recognising that a squat is happening does not tell a person whether "
        "the movement was performed well. This project addresses a narrower, testable question: "
        "<i>can a sequence of estimated body-joint positions be used to classify a squat repetition "
        "as correct or incorrect against a written technique rubric, and does a learned temporal "
        "model do better than explicit rules on joint angles?</i> The rubric targets three observable "
        "faults: insufficient depth, excessive forward trunk lean, and inward knee movement (knee "
        "valgus). Faults can occur together, so they are labelled separately rather than as "
        "mutually exclusive classes. The output is technique feedback against the rubric, not a "
        "clinical assessment or injury prediction."),
      P("Following the feedback on the proposal, the scope has been narrowed and clarified. The "
        "title now names the methods being compared. The project is a method comparison with a "
        "small demonstration, not a complete coaching product. On the Kinect comparison: Kinect "
        "required dedicated depth-camera hardware, whereas this project needs no special sensor. "
        "The volunteer videos are recorded with an ordinary smartphone or webcam, and joint "
        "positions are estimated from the RGB video with the pretrained MediaPipe Pose Landmarker "
        "(BlazePose, 33 landmarks) [2]. No Vicon or Kinect equipment is used for data collection. "
        "The Vicon recordings in UI-PRMD are used only as a controlled public benchmark, and both "
        "sources are mapped to the same 12-joint skeleton so the same code processes either.")]

# ------------------------------------------------------------------ data & algorithms
s += [P("2. Data and algorithms", h1), P("2.1 Data", h2),
      P("<b>UI-PRMD</b> [5] contains ten movements performed by ten healthy adults, ten times "
        "correctly and ten times incorrectly, captured with a Vicon optical system (100 Hz, 39 "
        "markers) and a Kinect v2 (30 Hz, 22 joints). Its deep squat has previously been used for continuous movement-quality scoring [4]; here it is used for correct versus incorrect classification. I use the deep squat (movement m01): "
        "200 segmented repetitions, balanced per participant. Inspection showed that the Kinect "
        "positions are stored relative to each parent joint, so only the waist moves in absolute "
        "coordinates; recovering absolute positions would require forward kinematics through an "
        "undocumented skeleton. The Vicon marker positions are absolute, so the Vicon data is used. "
        "Only 43 of about 46,000 marker-frames were dropped markers, and no repetition was "
        "rejected. The dataset gives a single correct or incorrect label per repetition (the "
        "incorrect squat may show poor trunk posture, insufficient depth, or knee valgus), so "
        "per-fault evaluation is only possible on the webcam data."),
      P("<b>Webcam data.</b> Five to six adult volunteers have agreed to take part, with recording "
        "scheduled for November 2 to 11 under a written consent form (participant codes, local "
        "storage only, agreed deletion date). Each performs natural and deliberately faulty "
        "bodyweight squats from a side view (for depth and lean) and a front view (for knee "
        "movement). Repetitions are labelled per fault (0, 1 or uncertain) from the written rubric, "
        "and a second reviewer will label about 20% independently to measure agreement."),
      P("2.2 Preprocessing", h2),
      P("Each repetition is mapped to 12 joints (shoulders, hips, knees, ankles, heels, toes). "
        "Short gaps of up to 0.1 s are interpolated and longer gaps cause rejection. Each frame is "
        "centred on the mid-hip, rotated about the vertical axis so the person faces a common "
        "direction, and scaled by torso length, which removes position, viewing direction and "
        "body size. Eight per-frame features are computed: left and right knee angle, left and "
        "right hip angle, trunk lean from vertical, squat depth (hip height relative to the "
        "knees), and left and right inward knee offset. Every repetition is resampled to 100 "
        "frames."),
      P("2.3 Methods compared", h2)]
s += bullets([
    "<b>Joint-angle rules (baseline).</b> Each repetition is summarised by its bottom knee angle, "
    "maximum trunk lean and maximum inward knee offset, and is called incorrect if any threshold "
    "is crossed. Thresholds are chosen by grid search to maximise macro F1 on the training "
    "participants only; a rule can also be switched off. A fixed-threshold version (knee angle "
    "above 90 degrees, trunk lean above 30 degrees) is included as a textbook reference. The "
    "rules explain each decision, for example \"did not squat deep enough\".",
    "<b>Temporal convolutional network (TCN).</b> A small 1D convolutional network over time "
    "[1]: three residual blocks with dilations 1, 2 and 4, 32 channels, dropout 0.3, and mean "
    "and max pooling into one output. It is trained with AdamW, input noise and left-right "
    "mirror augmentation. The number of epochs is chosen on two held-back training "
    "participants, then the model is retrained on all training participants. Two input variants "
    "were fixed in advance: the 8 features only, and the 8 features plus the 36 joint "
    "coordinates.",
    "<b>Why a TCN rather than only ST-GCN.</b> ST-GCN [6] and newer transformer models [3] were "
    "developed for action recognition on large datasets such as Kinetics and NTU RGB+D. Here "
    "the training set is about 180 repetitions per fold, so I started with a model small enough "
    "to train reliably. The project does not claim to beat the state of the art in action "
    "recognition. Its question is whether temporal learning beats interpretable rules for "
    "technique assessment on small data. ST-GCN will be added as a third method on the same "
    "splits (Section 4).",
])
s += [P("2.4 Evaluation", h2),
      P("All results use leave-one-participant-out evaluation: ten folds, each testing one "
        "participant's 20 repetitions with a model fit only on the other nine. Every threshold, "
        "scaler and stopping epoch is chosen from training participants only. I report macro F1 "
        "(mean over participants and pooled over all predictions), per-class precision and "
        "recall, confusion matrices and processing time. TCN results are averaged over five "
        "random seeds, and the TCN and rules are compared per participant with an exact "
        "Wilcoxon signed-rank test.")]

# ------------------------------------------------------------------ results
s += [P("3. Initial results", h1),
      P("Table 1 summarises the UI-PRMD results and Figure 1 shows them per participant. "
        "Hyperparameters were fixed before the first run and not changed after seeing test "
        "results, and both TCN variants are reported.")]
s.append(KeepTogether([
    P("<b>Table 1.</b> Deep squat, leave-one-participant-out (10 participants, 200 repetitions). "
      "TCN figures are means over 5 seeds.", cap),
    table([
        ["Method", "Macro F1 per participant (mean)", "Pooled macro F1", "Accuracy",
         "Recall: correct / incorrect"],
        ["Rules, fixed textbook thresholds", "0.38", "0.40", "0.52", "0.07 / 0.96"],
        ["Rules, tuned on training folds", "0.71", "0.76", "0.76", "0.67 / 0.85"],
        ["TCN, 8 features", "0.79", "0.82 (SD 0.03)", "0.82", "0.83 / 0.81"],
        ["TCN, 8 features + 36 joint coordinates", "0.64", "0.70 (SD 0.04)", "0.70", "0.72 / 0.68"],
    ], [2.05 * inch, 1.35 * inch, 1.05 * inch, 0.75 * inch, 1.3 * inch], bold_rows=(3,)),
    Spacer(1, 8),
    Image(HERE + "fig_participants.png", width=6.5 * inch, height=6.5 * inch * 2.6 / 6.6),
    P("<b>Figure 1.</b> Macro F1 for each held-out participant. The dashed line at 0.33 is the "
      "score obtained when every repetition receives the same label.", cap),
]))
s += [Spacer(1, 4), P("Main findings so far:", body)]
s += bullets([
    "<b>Fixed thresholds fail</b> (macro F1 0.38): a 30 degree lean limit flags 93 of 100 correct "
    "squats. Part of the cause is measurement, since the hip point is approximated from pelvis "
    "markers that sit above the hip joint. This supports the proposal's point that fixed "
    "thresholds need tuning for viewpoint and body proportions.",
    "<b>The TCN on the 8 features scores higher than the tuned rules</b> (0.79 against 0.71 per "
    "participant) and is better for 6 of 10 participants, mainly the ones the rules cannot "
    "handle: participant s07 rises from 0.44 to 0.96. However, the paired difference is not "
    "statistically significant (p = 0.16 with 10 participants), so for now improvement remains "
    "a hypothesis, as stated in the proposal.",
    "<b>One threshold does not fit everyone.</b> Each participant's incorrect squats are worse "
    "than their own correct ones, but the starting level differs: s07's correct squats are "
    "shallower than most people's incorrect ones, and s06's correct squats lean as far as most "
    "people's incorrect ones. s06 scores 0.33 under every method.",
    "<b>Adding raw joint coordinates hurts</b> (0.64). With 44 inputs and about 180 training "
    "repetitions the network overfits quickly, so the compact angle features carry the useful "
    "information better at this data size.",
    "<b>Speed is not a constraint:</b> classification takes about 0.1 ms per repetition once "
    "the pose is extracted, far less than running the pose estimator itself.",
])
s += [P("The webcam pipeline (pose extraction with MediaPipe, automatic proposal of repetition "
        "boundaries for manual checking, labelling and dataset building) is implemented and "
        "unit-tested, but has not yet been run on real footage. A test recording precedes the "
        "volunteer sessions.")]

# ------------------------------------------------------------------ directions
s += [P("4. Directions for the remainder of the semester", h1)]
s += bullets([
    "<b>ST-GCN comparison (by mid-November).</b> Train a compact ST-GCN [6] on the same 12-joint "
    "skeleton and the same leave-one-participant-out splits, so the three methods (rules, TCN, "
    "ST-GCN) are compared under identical conditions. Given the overfitting seen with raw "
    "coordinates, a reduced model size and the same inner-validation stopping will be used.",
    "<b>Webcam data (November 2 to 11).</b> Record the volunteers, label repetitions per fault "
    "with the rubric, and report inter-rater agreement (Cohen's kappa) on the double-labelled "
    "subset.",
    "<b>Per-fault and cross-source evaluation.</b> On the webcam data, evaluate depth and lean "
    "from the side view and knee movement from the front view separately. Test both models "
    "trained only on webcam data and models trained on UI-PRMD then applied to webcam data, "
    "reporting the two sources separately rather than assuming the models transfer.",
    "<b>Handling individual differences.</b> Test a short per-person calibration, in which a "
    "few reference squats are used to express each repetition relative to the person's own "
    "baseline, targeting participants such as s06 and s07.",
    "<b>Demonstration.</b> A simple script or interface that takes a short video and returns a "
    "per-repetition assessment, a confidence score, the triggered fault with a short "
    "explanation, and an unable-to-assess message for poor camera views.",
])
s += [P("The final report and demonstration are planned for November 22, leaving the last week "
        "of November as a buffer.")]

# ------------------------------------------------------------------ refs
s += [P("References", h1)]
refs = [
    "[1] S. Bai, J. Z. Kolter, and V. Koltun, \"An empirical evaluation of generic convolutional "
    "and recurrent networks for sequence modeling,\" arXiv:1803.01271, 2018.",
    "[2] V. Bazarevsky, I. Grishchenko, K. Raveendran, T. Zhu, F. Zhang, and M. Grundmann, "
    "\"BlazePose: On-device real-time body pose tracking,\" arXiv:2006.10204, 2020.",
    "[3] J. Do and M. Kim, \"SkateFormer: Skeletal-temporal transformer for human action "
    "recognition,\" in Proc. ECCV, 2024. arXiv:2403.09508.",
    "[4] Y. Liao, A. Vakanski, and M. Xian, \"A deep learning framework for assessing physical "
    "rehabilitation exercises,\" <i>IEEE Transactions on Neural Systems and Rehabilitation "
    "Engineering</i>, vol. 28, no. 2, pp. 468-477, 2020.",
    "[5] A. Vakanski, H.-P. Jun, D. Paul, and R. Baker, \"A data set of human body movements for "
    "physical rehabilitation exercises,\" <i>Data</i>, vol. 3, no. 1, Art. 2, 2018.",
    "[6] S. Yan, Y. Xiong, and D. Lin, \"Spatial temporal graph convolutional networks for "
    "skeleton-based action recognition,\" in <i>Proc. AAAI Conference on Artificial "
    "Intelligence</i>, vol. 32, no. 1, 2018.",
]
s += [P(r, ref) for r in refs]


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8.5)
    canvas.setFillColor(colors.HexColor("#6b6a63"))
    canvas.drawRightString(letter[0] - 0.9 * inch, 0.55 * inch, f"Page {doc.page}")
    canvas.drawString(0.9 * inch, 0.55 * inch, "Ogunrinde Gbolabo Praise, project progress report")
    canvas.restoreState()


doc = SimpleDocTemplate(OUT, pagesize=letter, leftMargin=0.9 * inch, rightMargin=0.9 * inch,
                        topMargin=0.8 * inch, bottomMargin=0.85 * inch,
                        title="Squat Technique Assessment from Temporal Human Pose: Progress Report",
                        author="Ogunrinde Gbolabo Praise")
doc.build(s, onFirstPage=footer, onLaterPages=footer)
print(OUT, len(SUMMARY.split()), "words in summary")
