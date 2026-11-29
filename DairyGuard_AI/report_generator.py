"""
report_generator.py - Professional PDF Quality Report Generator
---------------------------------------------------------------
Generates publication-quality dairy laboratory analysis reports using ReportLab.
Includes:
- Official DairyGuard AI branding and academic header
- Sample identification and supplier traceability details
- Executive verdict banner (NORMAL in Emerald Green / ABNORMAL in Crimson/Amber)
- Full physico-chemical and microbiological measurement audit table
- Applicable reference ranges and calculated deviations
- Gaussian Naive Bayes posterior probability breakdown
- Diagnostic root-cause explanations in plain English
- Prescribed dairy-industry corrective actions and confirmatory laboratory protocols
- Mandatory food safety and regulatory disclaimer
- Two-pass NumberedCanvas for professional "Page X of Y" footer pagination
"""

import os
from datetime import datetime
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    KeepTogether,
    HRFlowable
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT, TA_JUSTIFY
from reportlab.pdfgen import canvas

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPORTS_DIR = os.path.join(BASE_DIR, "generated_reports")
os.makedirs(REPORTS_DIR, exist_ok=True)


class NumberedCanvas(canvas.Canvas):
    """
    Two-pass canvas to dynamically compute and display total page count:
    'Page X of Y' on all generated PDF pages.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_page_decorations(self, page_count):
        self.saveState()
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#64748b"))

        # Running Header (pages > 1)
        if self._pageNumber > 1:
            self.drawString(54, letter[1] - 36, "DairyGuard AI — Milk Quality Analysis & Anomaly Report")
            self.drawRightString(letter[0] - 54, letter[1] - 36, "CONFIDENTIAL / QUALITY ASSURANCE")
            self.setStrokeColor(colors.HexColor("#cbd5e1"))
            self.setLineWidth(0.5)
            self.line(54, letter[1] - 42, letter[0] - 54, letter[1] - 42)

        # Running Footer (all pages)
        self.setStrokeColor(colors.HexColor("#e2e8f0"))
        self.setLineWidth(0.5)
        self.line(54, 42, letter[0] - 54, 42)

        footer_text = f"DairyGuard AI Systems | Academic Naive Bayes Anomaly Detection | Page {self._pageNumber} of {page_count}"
        self.drawString(54, 28, footer_text)
        self.drawRightString(letter[0] - 54, 28, "Not a legal food safety certificate without lab sign-off")
        self.restoreState()


def generate_pdf_report(sample_data: dict, output_filename: str = None) -> str:
    """
    Generates a complete, styled PDF report for a given sample data dictionary.
    Returns the absolute path to the generated PDF.
    """
    sample_id = sample_data.get("sample_id", "UNKNOWN")
    if not output_filename:
        output_filename = f"{sample_id}.pdf"

    pdf_path = os.path.join(REPORTS_DIR, output_filename)

    doc = SimpleDocTemplate(
        pdf_path,
        pagesize=letter,
        leftMargin=40,
        rightMargin=40,
        topMargin=46,
        bottomMargin=48
    )

    styles = getSampleStyleSheet()

    # Custom styles
    brand_title_style = ParagraphStyle(
        "BrandTitle",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=20,
        leading=24,
        textColor=colors.HexColor("#065f46"), # Emerald dark
        alignment=TA_LEFT
    )

    brand_subtitle_style = ParagraphStyle(
        "BrandSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=9,
        leading=12,
        textColor=colors.HexColor("#047857"),
        alignment=TA_LEFT
    )

    academic_note_style = ParagraphStyle(
        "AcademicNote",
        parent=styles["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=8,
        leading=10,
        textColor=colors.HexColor("#475569"),
        alignment=TA_RIGHT
    )

    section_heading_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=12,
        leading=16,
        textColor=colors.HexColor("#0f172a"),
        spaceBefore=10,
        spaceAfter=4
    )

    body_style = ParagraphStyle(
        "ReportBody",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.5,
        leading=12,
        textColor=colors.HexColor("#1e293b")
    )

    body_bold_style = ParagraphStyle(
        "ReportBodyBold",
        parent=body_style,
        fontName="Helvetica-Bold"
    )

    disclaimer_style = ParagraphStyle(
        "ReportDisclaimer",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=7.5,
        leading=10,
        textColor=colors.HexColor("#64748b"),
        alignment=TA_JUSTIFY
    )

    story = []

    # 1. Header with branding and academic context
    header_table_data = [
        [
            Paragraph("<b>DAIRYGUARD AI</b><br/><font size='8' color='#047857'>Intelligent Milk Quality Analysis & Anomaly Detection System</font>", brand_title_style),
            Paragraph("<b>Academic Project:</b><br/>Gaussian Naive Bayes Anomaly Classifier<br/>Food Industry Quality Screening", academic_note_style)
        ]
    ]
    header_table = Table(header_table_data, colWidths=[330, 202])
    header_table.setStyle(TableStyle([
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
        ('TOPPADDING', (0, 0), (-1, -1), 0),
        ('LEFTPADDING', (0, 0), (-1, -1), 0),
        ('RIGHTPADDING', (0, 0), (-1, -1), 0),
    ]))
    story.append(header_table)
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#10b981"), spaceBefore=6, spaceAfter=10))

    # 2. Sample Metadata & Supplier Information Box
    milk_type = sample_data.get("milk_type", "Cow")
    collection_date = sample_data.get("collection_date", "N/A")
    supplier_name = sample_data.get("supplier_name", "N/A")
    created_at = sample_data.get("created_at", datetime.now().strftime("%Y-%m-%d %H:%M"))

    metadata_table_data = [
        [
            Paragraph("<b>Sample Identifier:</b>", body_style),
            Paragraph(f"<b>{sample_id}</b>", body_bold_style),
            Paragraph("<b>Milk Species Type:</b>", body_style),
            Paragraph(f"{milk_type} Milk", body_style),
        ],
        [
            Paragraph("<b>Supplier / Facility:</b>", body_style),
            Paragraph(f"{supplier_name}", body_style),
            Paragraph("<b>Collection Date/Time:</b>", body_style),
            Paragraph(f"{collection_date}", body_style),
        ],
        [
            Paragraph("<b>Analysis Execution:</b>", body_style),
            Paragraph(f"{created_at}", body_style),
            Paragraph("<b>Inspection Protocol:</b>", body_style),
            Paragraph("Codex STAN 206 / FSSAI Screening", body_style),
        ]
    ]
    meta_table = Table(metadata_table_data, colWidths=[110, 160, 120, 142])
    meta_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor("#f8fafc")),
        ('BOX', (0, 0), (-1, -1), 0.75, colors.HexColor("#cbd5e1")),
        ('INNERGRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#e2e8f0")),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
        ('LEFTPADDING', (0, 0), (-1, -1), 8),
        ('RIGHTPADDING', (0, 0), (-1, -1), 8),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
    ]))
    story.append(meta_table)
    story.append(Spacer(1, 10))

    # 3. Overall Diagnostic Verdict Callout Banner
    overall_status = sample_data.get("overall_status", "UNKNOWN").upper()
    primary_anomaly = sample_data.get("primary_anomaly", "Normal Milk")
    confidence = sample_data.get("confidence_score", 0.0)
    conf_pct = round(confidence * 100, 1)

    is_normal = (overall_status == "NORMAL")
    verdict_bg = colors.HexColor("#ecfdf5") if is_normal else colors.HexColor("#fef2f2")
    verdict_border = colors.HexColor("#10b981") if is_normal else colors.HexColor("#ef4444")
    verdict_color = "#047857" if is_normal else "#b91c1c"

    secondary = sample_data.get("secondary_anomalies", [])
    secondary_str = ", ".join(secondary) if secondary else "None detected"

    verdict_content = [
        [
            Paragraph(f"<font size='14' color='{verdict_color}'><b>OVERALL ASSESSMENT: {overall_status}</b></font><br/>"
                      f"<b>Primary Diagnostic Category:</b> {primary_anomaly}<br/>"
                      f"<b>Secondary Anomaly Indicators:</b> {secondary_str}", body_style),
            Paragraph(f"<div align='center'><font size='9' color='#64748b'>Model Posterior Likelihood</font><br/>"
                      f"<font size='18' color='{verdict_color}'><b>{conf_pct}%</b></font><br/>"
                      f"<font size='7' color='#64748b'>Gaussian Naive Bayes</font></div>", body_style)
        ]
    ]
    verdict_table = Table(verdict_content, colWidths=[400, 132])
    verdict_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), verdict_bg),
        ('BOX', (0, 0), (-1, -1), 1.5, verdict_border),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('TOPPADDING', (0, 0), (-1, -1), 8),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
        ('LEFTPADDING', (0, 0), (-1, -1), 10),
        ('RIGHTPADDING', (0, 0), (-1, -1), 10),
    ]))
    story.append(verdict_table)
    story.append(Spacer(1, 10))

    # 4. Comprehensive Milk Measurements Audit Table
    story.append(Paragraph("<b>1. Detailed Laboratory Measurements vs Reference Standards</b>", section_heading_style))

    audit_headers = ["Parameter", "Measured", "Standard Reference", "Deviation", "Audit Status"]
    audit_rows = [
        [
            Paragraph(f"<b>{h}</b>", ParagraphStyle("TH", parent=body_style, fontName="Helvetica-Bold", textColor=colors.white))
            for h in audit_headers
        ]
    ]

    audit_results = sample_data.get("audit_results", [])
    for item in audit_results:
        status = item.get("status", "NORMAL")
        if status == "CRITICAL":
            status_cell = Paragraph("<font color='#b91c1c'><b>CRITICAL</b></font>", body_style)
        elif status == "WARNING":
            status_cell = Paragraph("<font color='#b45309'><b>WARNING</b></font>", body_style)
        else:
            status_cell = Paragraph("<font color='#047857'><b>NORMAL</b></font>", body_style)

        val_str = f"{item['measured']} {item.get('unit', '')}"
        ref_str = f"{item.get('min', '')} - {item.get('max', '')} {item.get('unit', '')}"
        diff_str = item.get("difference", "Normal")

        audit_rows.append([
            Paragraph(item.get("name", item.get("parameter")), body_style),
            Paragraph(f"<b>{val_str}</b>", body_style),
            Paragraph(ref_str, body_style),
            Paragraph(diff_str, body_style),
            status_cell
        ])

    audit_table = Table(audit_rows, colWidths=[140, 85, 115, 125, 67])
    audit_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#1e293b")),
        ('ALIGN', (0, 0), (-1, 0), 'LEFT'),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#e2e8f0")),
        ('TOPPADDING', (0, 0), (-1, -1), 3),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
        ('LEFTPADDING', (0, 0), (-1, -1), 6),
        ('RIGHTPADDING', (0, 0), (-1, -1), 6),
    ]))
    story.append(audit_table)
    story.append(Spacer(1, 10))

    # 5. Gaussian Naive Bayes Posterior Probabilities Table
    story.append(Paragraph("<b>2. Gaussian Naive Bayes Class Posterior Probability Distribution</b>", section_heading_style))

    probs = sample_data.get("class_probabilities", {})
    prob_headers = ["Category", "Posterior Probability", "Status Indication"]
    prob_rows = [
        [
            Paragraph(f"<b>{h}</b>", ParagraphStyle("PTH", parent=body_style, fontName="Helvetica-Bold", textColor=colors.white))
            for h in prob_headers
        ]
    ]

    for cat_name, prob_val in probs.items():
        prob_pct = round(prob_val * 100, 2)
        if prob_val >= 0.5:
            indicator = Paragraph(f"<font color='#047857'><b>Dominant Class ({prob_pct}%)</b></font>", body_style)
        elif prob_val > 0.1:
            indicator = Paragraph(f"<font color='#b45309'>Secondary Tendency ({prob_pct}%)</font>", body_style)
        else:
            indicator = Paragraph(f"<font color='#94a3b8'>Negligible ({prob_pct}%)</font>", body_style)

        prob_rows.append([
            Paragraph(cat_name, body_style),
            Paragraph(f"{prob_val:.4f} ({prob_pct}%)", body_style),
            indicator
        ])

    prob_table = Table(prob_rows, colWidths=[200, 150, 182])
    prob_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#334155")),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#e2e8f0")),
        ('TOPPADDING', (0, 0), (-1, -1), 3),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
        ('LEFTPADDING', (0, 0), (-1, -1), 6),
        ('RIGHTPADDING', (0, 0), (-1, -1), 6),
    ]))
    story.append(prob_table)
    story.append(Spacer(1, 10))

    # 6. Diagnostic Explanation of Detected Anomalies
    story.append(Paragraph("<b>3. Diagnostic Anomaly Explanation (Why was this classified?)</b>", section_heading_style))

    abnormal_items = [it for it in audit_results if it.get("status") != "NORMAL"]
    if not abnormal_items:
        story.append(Paragraph("• <b>All Parameters In Specification:</b> The submitted measurements conform with expected biological and physicochemical reference ranges for fresh chilled milk. No sensory or bacterial anomalies were flagged.", body_style))
    else:
        for it in abnormal_items:
            expl_text = f"• <b>{it.get('name')}:</b> Measured at <b>{it.get('measured')} {it.get('unit')}</b> ({it.get('difference')}). {it.get('explanation')}"
            story.append(Paragraph(expl_text, body_style))
            story.append(Spacer(1, 2))

    story.append(Spacer(1, 8))

    # 7. Recommended Corrective Actions & Laboratory Guidance
    story.append(Paragraph("<b>4. Recommended Corrective Actions & Laboratory Follow-Up Protocol</b>", section_heading_style))

    actions = sample_data.get("corrective_actions", [])
    if not actions:
        actions = ["Conduct standard reception and processing in accordance with facility HACCP rules."]

    for idx, act in enumerate(actions, 1):
        act_text = f"<b>{idx}.</b> {act}"
        story.append(Paragraph(act_text, body_style))
        story.append(Spacer(1, 2))

    story.append(Spacer(1, 10))

    # 8. Mandatory Academic & Food Safety Disclaimer
    story.append(HRFlowable(width="100%", thickness=0.75, color=colors.HexColor("#94a3b8"), spaceBefore=4, spaceAfter=6))
    disclaimer_p = (
        "<b>MANDATORY FOOD SAFETY & REGULATORY DISCLAIMER:</b> DairyGuard AI is an academic machine learning screening "
        "system based on Gaussian Naive Bayes probabilistic classification. Predictions reflect statistical variance "
        "against reference distributions and do NOT replace official laboratory assays (e.g. ISO 1211 / Gerber fat, "
        "ISO 8968 / Kjeldahl protein, ISO 5764 / Cryoscopy, or standard microbial culture). Do not accept or condemn "
        "commercial milk shipments solely based on automated AI screening without certified quality assurance sign-off."
    )
    story.append(Paragraph(disclaimer_p, disclaimer_style))

    # Build document with custom two-pass canvas
    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"[✓] Generated PDF report: {pdf_path}")
    return pdf_path


if __name__ == "__main__":
    from database import get_sample_by_id
    sample = get_sample_by_id("DG-2026-104")
    if sample:
        generate_pdf_report(sample)
