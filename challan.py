"""
challan.py
Generates challan PDFs and in-app challan data.
Uses ReportLab for PDF generation.
"""

import os
import datetime
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.platypus import (SimpleDocTemplate, Table, TableStyle,
                                  Paragraph, Spacer, HRFlowable)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT

CHALLAN_DIR = os.path.join("database", "challans")
os.makedirs(CHALLAN_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────
# Fine schedule
# ─────────────────────────────────────────────────────────
FINE_SCHEDULE = {
    "No Helmet":     500,
    "Triple Riding": 1000,
}


def calculate_fine(violation_types: list[str]) -> int:
    """Sum of fines for given violation types."""
    total = sum(FINE_SCHEDULE.get(v, 0) for v in violation_types)
    return total


def generate_challan_pdf(challan_id: str,
                          vehicle_number: str,
                          violation_types: list[str],
                          fine: int,
                          screenshot_path: str = "") -> str:
    """
    Generate a PDF challan and save it to the challans directory.
    Returns the path to the saved PDF.
    """
    filename = f"{challan_id}.pdf"
    out_path = os.path.join(CHALLAN_DIR, filename)

    doc    = SimpleDocTemplate(out_path, pagesize=A4,
                                topMargin=1.5*cm, bottomMargin=1.5*cm,
                                leftMargin=2*cm, rightMargin=2*cm)
    styles = getSampleStyleSheet()
    story  = []

    # ── Header ──────────────────────────────────────────
    header_style = ParagraphStyle("header",
        parent=styles["Title"],
        fontSize=18, textColor=colors.HexColor("#1a1a2e"),
        alignment=TA_CENTER, spaceAfter=4)
    sub_style = ParagraphStyle("sub",
        parent=styles["Normal"],
        fontSize=11, textColor=colors.HexColor("#e94560"),
        alignment=TA_CENTER, spaceAfter=2)
    body_style = ParagraphStyle("body",
        parent=styles["Normal"],
        fontSize=11, textColor=colors.HexColor("#333333"),
        alignment=TA_LEFT)

    story.append(Paragraph("🚔  TRAFFIC POLICE DEPARTMENT", header_style))
    story.append(Paragraph("Automated Violation Challan", sub_style))
    story.append(HRFlowable(width="100%", thickness=2,
                              color=colors.HexColor("#e94560")))
    story.append(Spacer(1, 0.4*cm))

    # ── Status badge ────────────────────────────────────
    status_style = ParagraphStyle("status",
        parent=styles["Normal"],
        fontSize=13, textColor=colors.white,
        alignment=TA_CENTER,
        backColor=colors.HexColor("#27ae60"),
        borderPadding=6, spaceAfter=10)
    story.append(Paragraph("✅  CHALLAN ISSUED SUCCESSFULLY", status_style))
    story.append(Spacer(1, 0.5*cm))

    # ── Challan details table ───────────────────────────
    now  = datetime.datetime.now()
    data = [
        ["Field", "Details"],
        ["Challan ID",       challan_id],
        ["Vehicle Number",   vehicle_number],
        ["Violation Type",   "\n".join(violation_types)],
        ["Fine Amount",      f"₹ {fine:,}"],
        ["Date",             now.strftime("%d %B %Y")],
        ["Time",             now.strftime("%I:%M:%S %p")],
        ["Issued By",        "AI Traffic Surveillance System"],
        ["Status",           "Challan Issued Successfully"],
    ]

    col_widths = [5*cm, 12*cm]
    table = Table(data, colWidths=col_widths, repeatRows=1)
    table.setStyle(TableStyle([
        # Header row
        ("BACKGROUND",   (0, 0), (-1, 0), colors.HexColor("#1a1a2e")),
        ("TEXTCOLOR",    (0, 0), (-1, 0), colors.white),
        ("FONTNAME",     (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE",     (0, 0), (-1, 0), 12),
        ("ALIGN",        (0, 0), (-1, 0), "CENTER"),
        # Alternating rows
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.HexColor("#f8f9fa"), colors.white]),
        # Left column bold
        ("FONTNAME",     (0, 1), (0, -1), "Helvetica-Bold"),
        ("TEXTCOLOR",    (0, 1), (0, -1), colors.HexColor("#1a1a2e")),
        # Grid
        ("GRID",         (0, 0), (-1, -1), 0.5, colors.HexColor("#cccccc")),
        ("VALIGN",       (0, 0), (-1, -1), "MIDDLE"),
        ("FONTSIZE",     (0, 1), (-1, -1), 11),
        ("TOPPADDING",   (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING",(0, 0), (-1, -1), 8),
        ("LEFTPADDING",  (0, 0), (-1, -1), 10),
    ]))

    story.append(table)
    story.append(Spacer(1, 0.8*cm))

    # ── Fine breakdown ───────────────────────────────────
    story.append(Paragraph("Fine Breakdown", ParagraphStyle(
        "h3", parent=styles["Heading3"],
        textColor=colors.HexColor("#e94560"))))
    for vtype in violation_types:
        amt = FINE_SCHEDULE.get(vtype, 0)
        story.append(Paragraph(f"  •  {vtype}:  ₹ {amt:,}", body_style))
    story.append(Paragraph(f"<b>Total Fine:  ₹ {fine:,}</b>", ParagraphStyle(
        "total", parent=body_style,
        textColor=colors.HexColor("#e94560"), fontSize=13, spaceBefore=8)))

    story.append(Spacer(1, 1*cm))
    story.append(HRFlowable(width="100%", thickness=1,
                              color=colors.HexColor("#cccccc")))
    story.append(Spacer(1, 0.3*cm))

    # ── Footer ───────────────────────────────────────────
    footer_style = ParagraphStyle("footer",
        parent=styles["Normal"],
        fontSize=9, textColor=colors.grey,
        alignment=TA_CENTER)
    story.append(Paragraph(
        "This is a system-generated challan for demonstration purposes only. "
        "No real government integration. | AI Traffic Violation Detection System",
        footer_style))

    doc.build(story)
    print(f"[CHALLAN] Saved: {out_path}")
    return out_path


def build_challan_dict(challan_id: str,
                        vehicle_number: str,
                        violation_types: list[str],
                        fine: int) -> dict:
    """Return a plain dict for in-app display (Streamlit popup)."""
    now = datetime.datetime.now()
    return {
        "challan_id":      challan_id,
        "vehicle_number":  vehicle_number,
        "violation_types": violation_types,
        "fine":            fine,
        "date":            now.strftime("%d %B %Y"),
        "time":            now.strftime("%I:%M:%S %p"),
        "status":          "✅ Challan Issued Successfully",
        "pdf_path":        os.path.join(CHALLAN_DIR, f"{challan_id}.pdf"),
    }
