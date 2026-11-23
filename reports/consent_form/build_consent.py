"""Build the one-page participant consent form PDF."""
import os

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "Consent_Form_ENSE412_Squat_Study.pdf")

ss = getSampleStyleSheet()
body = ParagraphStyle("b", parent=ss["Normal"], fontName="Helvetica", fontSize=9.6, leading=12.4,
                      spaceAfter=3)
h = ParagraphStyle("h", parent=body, fontName="Helvetica-Bold", fontSize=10.5, spaceBefore=6,
                   spaceAfter=2, textColor=colors.HexColor("#1f2933"), keepWithNext=1)
title = ParagraphStyle("t", parent=body, fontName="Helvetica-Bold", fontSize=15, leading=18,
                       spaceAfter=2)
meta = ParagraphStyle("m", parent=body, fontSize=9.2, leading=11.8, textColor=colors.HexColor("#3d3d3a"))
bullet = ParagraphStyle("bl", parent=body, leftIndent=12, bulletIndent=2, spaceAfter=1.5)
box = "☐"


def bl(items):
    return [Paragraph(i, bullet, bulletText="•") for i in items]


s = [
    Paragraph("Participant Consent Form", title),
    Paragraph("<b>Project:</b> Squat Technique Assessment from Temporal Human Pose "
              "(student course project)<br/>"
              "<b>Course:</b> ENSE 412: Machine Learning, University of Regina<br/>"
              "<b>Instructor:</b> Dr. Kin-Choong Yow<br/>"
              "<b>Student:</b> Ogunrinde Gbolabo Praise &nbsp; <b>Contact:</b> ogunrindegbolabo@gmail.com",
              meta),
    Spacer(1, 4),
    Paragraph("What this is", h),
    Paragraph("I am building a prototype that looks at short videos of squats and gives feedback on "
              "technique. I am asking adult volunteers to be recorded doing a few bodyweight squats "
              "so I can test it.", body),
    Paragraph("What you will do", h),
]
s += bl([
    "One session of about 15 minutes.",
    "About 20 bodyweight squats in total (no weights), recorded from the side and from the front, "
    "with rest whenever you want.",
    "A few repetitions are done slightly imperfectly on purpose (for example, not going as low). "
    "You can skip any of these.",
])
s += [Paragraph("Risks", h),
      Paragraph("This is light bodyweight exercise. Please do not take part if you have an injury or "
                "any condition that makes squatting uncomfortable or inadvisable. You can stop at any "
                "time, for any reason, without explanation.", body),
      Paragraph("What happens to your video", h)]
s += bl([
    "Your recordings are stored under a participant code (for example P03), not your name. The list "
    "linking codes to names is kept separately and seen only by me.",
    "Videos are kept on a password-protected device. They are not uploaded to public sites or to the "
    "project's code repository.",
    "The videos, and the body-position measurements extracted from them, are used only for this "
    "course project. A second reviewer may view some clips to check my labels.",
    "Results are reported as overall numbers. Your video or image will not appear in the report, "
    "presentation or demo unless you tick the optional box below.",
    "All videos and the code-to-name list will be deleted <b>15 days after final grades for "
    "ENSE 412 are posted</b>.",
])
s += [Paragraph("Your choices", h)]
s += bl([
    "Taking part is voluntary. There is no payment, and saying no has no effect on any course or on "
    "our relationship.",
    "You can withdraw until <b>November 30, 2026</b> by messaging or emailing me, and I will delete "
    "your recordings and data.",
    "The feedback the prototype gives is not medical, clinical or injury-prevention advice.",
])
s += [Paragraph("Consent", h)]
checks = [
    "I am 18 or older.",
    "I have read this form and had the chance to ask questions.",
    "I agree to be video recorded for the purposes described above.",
    "<i>Optional:</i> I agree that short clips or still images of me may be shown in the course "
    "report, presentation or demo.",
]
from reportlab.platypus.flowables import Flowable


class Box(Flowable):
    def wrap(self, *a):
        return 9, 9

    def draw(self):
        self.canv.setLineWidth(0.8)
        self.canv.rect(0, 1, 9, 9)


ct = Table([[Box(), Paragraph(c, body)] for c in checks], colWidths=[0.22 * inch, 6.5 * inch])
ct.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                        ("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5)]))
ct.hAlign = "LEFT"
s.append(ct)
s.append(Spacer(1, 10))

line = ParagraphStyle("l", parent=body, fontSize=9.6)
sig = Table([
    [Paragraph("Participant name", line), "", Paragraph("Date", line), ""],
    [Paragraph("Signature", line), "", Paragraph("Participant code<br/>(filled in by student)", line), ""],
], colWidths=[1.25 * inch, 2.9 * inch, 1.45 * inch, 1.2 * inch], rowHeights=[0.42 * inch] * 2)
sig.setStyle(TableStyle([
    ("LINEBELOW", (1, 0), (1, -1), 0.7, colors.black),
    ("LINEBELOW", (3, 0), (3, -1), 0.7, colors.black),
    ("VALIGN", (0, 0), (-1, -1), "BOTTOM"),
    ("LEFTPADDING", (2, 0), (2, -1), 14),
]))
s.append(sig)

doc = SimpleDocTemplate(OUT, pagesize=letter, leftMargin=0.85 * inch, rightMargin=0.85 * inch,
                        topMargin=0.6 * inch, bottomMargin=0.55 * inch,
                        title="Participant Consent Form", author="Ogunrinde Gbolabo Praise")
doc.build(s)
print(OUT)
