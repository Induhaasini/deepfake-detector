from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image as ReportImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from backend.presentation import display_prediction, format_exif_datetime, format_timestamp


def create_report(data, original_path, heatmap_path, overlay_path, output_path, title):
    """Create a PDF using display-only date and label formatting."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    document = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
    )

    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="Sub",
            parent=styles["Normal"],
            textColor=colors.HexColor("#64748b"),
            fontSize=8,
            leading=11,
        )
    )
    styles.add(
        ParagraphStyle(
            name="CenterTitle",
            parent=styles["Title"],
            alignment=TA_CENTER,
            textColor=colors.HexColor("#0f172a"),
        )
    )

    story = [
        Paragraph(escape(title), styles["CenterTitle"]),
        Paragraph("AI-GENERATED IMAGE SCREENING REPORT", styles["Heading2"]),
        Spacer(1, 5 * mm),
        Paragraph(
            f"<b>Report ID:</b> {escape(data['report_id'])} &nbsp;&nbsp; "
            f"<b>Timestamp:</b> {escape(format_timestamp(data['timestamp']))}",
            styles["Normal"],
        ),
        Spacer(1, 4 * mm),
        Paragraph(
            f"MODEL OUTPUT: <b>{escape(display_prediction(data['prediction']))}</b>",
            styles["Heading1"],
        ),
    ]

    rows = [
        ["Measure", "Value"],
        ["AI score", f"{data['fake_score'] * 100:.2f}%"],
        ["Real score", f"{data['real_score'] * 100:.2f}%"],
        ["Decision threshold", f"{data['threshold']:.2f}"],
        ["Processing time", f"{data['processing_seconds']:.3f} s"],
        ["Architecture", escape(data["architecture"])],
        ["Device", escape(data["device"])],
    ]
    table = Table(rows, colWidths=[55 * mm, 110 * mm])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e2e8f0")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
                ("PADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    story.extend([table, Spacer(1, 5 * mm), Paragraph("Image properties", styles["Heading2"])])

    image_properties = [
        ("Filename", data["filename"]),
        ("Format", data["format"]),
        ("Dimensions", data["dimensions"]),
        ("File size", data["file_size_human"]),
        ("Color mode", data["color_mode"]),
        (
            "EXIF capture time (camera timezone unknown)",
            format_exif_datetime(data.get("exif_datetime")),
        ),
    ]
    for key, value in image_properties:
        story.append(Paragraph(f"<b>{escape(key)}:</b> {escape(str(value))}", styles["Normal"]))

    story.extend([Spacer(1, 4 * mm), Paragraph("Grad-CAM visualization", styles["Heading2"])])
    visualizations = [
        ("Original image", original_path),
        ("Grad-CAM heatmap", heatmap_path),
        ("Grad-CAM overlay", overlay_path),
    ]
    for label, image_path in visualizations:
        image_path = Path(image_path)
        if not image_path.is_file():
            raise FileNotFoundError(f"Required analysis artifact is missing: {image_path}")
        story.append(Paragraph(label, styles["Heading3"]))
        image = ReportImage(str(image_path))
        image._restrictSize(165 * mm, 90 * mm)
        story.extend([image, Spacer(1, 3 * mm)])

    limitations = (
        "Imager-1-Pro screens for AI-generated imagery. This result does not establish image "
        "provenance or reliably identify every kind of editing or manipulation. Grad-CAM is an "
        "explanation aid, not proof. Scores are model outputs and are not calibrated guarantees. "
        "Preserve original evidence and seek independent corroboration."
    )
    story.extend(
        [
            Paragraph("Scope and limitations", styles["Heading2"]),
            Paragraph(limitations, styles["Normal"]),
            Paragraph(escape(data["metadata_note"]), styles["Sub"]),
        ]
    )
    document.build(story)
