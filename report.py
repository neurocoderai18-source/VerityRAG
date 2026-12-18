"""Typeset the archived technical report. Run after visualize.py."""

import re
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph


def render():
    source = Path("docs/report.md").read_text(encoding="utf8")
    pages = source.split("\n## ")[1:]
    c = Canvas("docs/report.pdf", pagesize=A4, invariant=1)
    c.setTitle("VerityRAG | Evaluating evidence-grounded generation")
    c.setAuthor("VerityRAG project")
    for n, section in enumerate(pages, 1):
        title, body = section.split("\n", 1)
        c.setFillColorRGB(0.03, 0.46, 0.41)
        c.setFont("Helvetica-Bold", 10)
        c.drawString(46, 795, "VERITYRAG     /     TECHNICAL REPORT")
        c.drawRightString(548, 795, f"{n:02}     /     {len(pages):02}")
        c.setFont("Helvetica-Bold", 22)
        c.setFillColorRGB(0.07, 0.18, 0.25)
        c.drawString(46, 750, title)
        y = 726
        for block in body.strip().split("\n\n"):
            if block.startswith("!["):
                file = block.split("(")[1].rstrip(")")
                y -= 238
                c.drawImage(str(Path("docs") / file), 86, y, 420, 238)
                y -= 10
                continue
            head = block.startswith("### ")
            text = re.sub(
                r"\[([^\]]+)\]\((https:[^)]+)\)",
                r'<link href="\2" color="#087d72"><u>\1</u></link>',
                block.removeprefix("### "),
            )
            style = ParagraphStyle(
                "p",
                fontName="Helvetica-Bold" if head else "Helvetica",
                textColor="#087d72" if head else "#163246",
                fontSize=13 if head else 11.3,
                leading=16 if head else 16.1,
            )
            p = Paragraph(text, style)
            y -= p.wrap(502, 740)[1]
            p.drawOn(c, 46, y)
            y -= 9
        print(n, round(y))
        if y < 44:
            raise ValueError("Page overflow")
        c.setFont("Helvetica", 9)
        c.drawString(46, 32, "LOCAL INFERENCE     /     REPRODUCIBILITY STUDY")
        c.drawRightString(548, 32, "AI-assisted project    /    Exploratory findings")
        c.showPage()
    c.save()


if __name__ == "__main__":
    render()
