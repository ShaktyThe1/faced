"""
Report Generation Service
=========================
Exports attendance data to:
- Excel (XLSX) via openpyxl
- PDF via reportlab
"""
from __future__ import annotations

import csv
import io
import logging
from datetime import date, datetime, timezone
from pathlib import Path
from typing import List, Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.models import AttendanceLog, Person
from config import settings

logger = logging.getLogger(__name__)

try:
    import openpyxl
    from openpyxl.styles import Alignment, Font, PatternFill
    _OPENPYXL = True
except ImportError:
    _OPENPYXL = False
    logger.warning("openpyxl not installed – Excel export disabled.")

try:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import (
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )
    _REPORTLAB = True
except ImportError:
    _REPORTLAB = False
    logger.warning("reportlab not installed – PDF export disabled.")


async def _fetch_logs(
    db: AsyncSession,
    start: date,
    end: date,
    person_id: Optional[str] = None,
) -> List[AttendanceLog]:
    """Retrieve attendance logs between *start* and *end* (inclusive)."""
    start_dt = datetime.combine(start, datetime.min.time()).replace(tzinfo=timezone.utc)
    end_dt = datetime.combine(end, datetime.max.time()).replace(tzinfo=timezone.utc)

    q = (
        select(AttendanceLog)
        .options(selectinload(AttendanceLog.person), selectinload(AttendanceLog.camera))
        .where(AttendanceLog.timestamp >= start_dt)
        .where(AttendanceLog.timestamp <= end_dt)
    )
    if person_id:
        q = q.where(AttendanceLog.person_id == person_id)

    result = await db.execute(q.order_by(AttendanceLog.timestamp))
    return list(result.scalars().all())


async def export_csv(
    db: AsyncSession,
    start: date,
    end: date,
    person_id: Optional[str] = None,
) -> bytes:
    """Return CSV bytes for attendance logs in the date range."""
    logs = await _fetch_logs(db, start, end, person_id)

    buf = io.StringIO(newline="")
    writer = csv.writer(buf)
    writer.writerow(
        ["#", "Person", "Employee ID", "Department", "Event", "Timestamp", "Camera", "Confidence", "Notes"]
    )
    for idx, log in enumerate(logs, start=1):
        person_name = log.person.name if log.person else "?"
        employee_id = log.person.employee_id if log.person and log.person.employee_id else ""
        department = log.person.department if log.person and log.person.department else ""
        camera_name = log.camera.name if log.camera else ""
        writer.writerow([
            idx,
            person_name,
            employee_id,
            department,
            log.event.value,
            log.timestamp.strftime("%Y-%m-%d %H:%M:%S") if log.timestamp else "",
            camera_name,
            f"{log.confidence:.2%}" if log.confidence is not None else "",
            log.notes or "",
        ])

    return buf.getvalue().encode("utf-8-sig")


async def export_excel(
    db: AsyncSession,
    start: date,
    end: date,
    person_id: Optional[str] = None,
) -> bytes:
    """Return XLSX bytes for attendance logs in the date range."""
    if not _OPENPYXL:
        raise RuntimeError("openpyxl is not installed.")

    logs = await _fetch_logs(db, start, end, person_id)

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Attendance"

    # Header row
    headers = ["#", "Person", "Employee ID", "Department", "Event", "Timestamp", "Camera", "Confidence", "Notes"]
    header_font = Font(bold=True, color="FFFFFF")
    header_fill = PatternFill(fill_type="solid", fgColor="2B579A")
    for col, hdr in enumerate(headers, start=1):
        cell = ws.cell(row=1, column=col, value=hdr)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = Alignment(horizontal="center")

    # Data rows
    for row_num, log in enumerate(logs, start=2):
        person_name = log.person.name if log.person else "?"
        employee_id = log.person.employee_id if log.person else ""
        department = log.person.department if log.person else ""
        camera_name = log.camera.name if log.camera else ""
        ws.append([
            row_num - 1,
            person_name,
            employee_id,
            department,
            log.event.value,
            log.timestamp.strftime("%Y-%m-%d %H:%M:%S") if log.timestamp else "",
            camera_name,
            f"{log.confidence:.2%}" if log.confidence is not None else "",
            log.notes or "",
        ])

    # Auto-fit columns (approximate)
    for col in ws.columns:
        max_len = max((len(str(cell.value or "")) for cell in col), default=10)
        ws.column_dimensions[col[0].column_letter].width = min(max_len + 4, 40)

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


async def export_pdf(
    db: AsyncSession,
    start: date,
    end: date,
    person_id: Optional[str] = None,
) -> bytes:
    """Return PDF bytes for attendance logs in the date range."""
    if not _REPORTLAB:
        raise RuntimeError("reportlab is not installed.")

    logs = await _fetch_logs(db, start, end, person_id)

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=1.5 * cm, rightMargin=1.5 * cm)
    styles = getSampleStyleSheet()
    elements = []

    # Title
    title = Paragraph(
        f"<b>Attendance Report</b><br/>{start} – {end}",
        styles["Title"],
    )
    elements.append(title)
    elements.append(Spacer(1, 0.5 * cm))

    # Table data
    table_data = [["Person", "Employee ID", "Event", "Timestamp", "Camera", "Confidence"]]
    for log in logs:
        person_name = log.person.name if log.person else "?"
        employee_id = log.person.employee_id if log.person else ""
        camera_name = log.camera.name if log.camera else ""
        table_data.append([
            person_name,
            employee_id or "",
            log.event.value,
            log.timestamp.strftime("%Y-%m-%d %H:%M:%S") if log.timestamp else "",
            camera_name,
            f"{log.confidence:.1%}" if log.confidence is not None else "",
        ])

    table = Table(table_data, repeatRows=1)
    table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2B579A")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#EEF2FA")]),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ])
    )
    elements.append(table)

    doc.build(elements)
    return buf.getvalue()
