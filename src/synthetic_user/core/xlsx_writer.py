"""Write a simple .xlsx workbook (stdlib only, D269): the results download opens in Excel as is.

No Excel package (the same reason ``spreadsheet.py`` reads .xlsx itself): a workbook is a zip of
XML parts. Every cell is text (inline strings, nothing interpreted as a formula), the header row
is bold, frozen and filterable, long text wraps, and column widths follow the content (bounded).
"""

from __future__ import annotations

import io
import re
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from xml.sax.saxutils import escape

# Excel limits: characters per cell, characters per sheet name.
MAX_CELL_CHARS = 32_767
MAX_SHEET_NAME = 31
MIN_WIDTH, MAX_WIDTH = 8, 60
# Characters not allowed in XML 1.0 (control characters other than tab / newline / return).
_INVALID_XML = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_SHEET_NAME_CHARS = re.compile(r"[\[\]:*?/\\]")

_XML = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
_OOXML = "http://schemas.openxmlformats.org"
_DOC_REL = f"{_OOXML}/officeDocument/2006/relationships"
_SHEET_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml"
_CONTENT_TYPES = "".join(
    [
        _XML,
        f'<Types xmlns="{_OOXML}/package/2006/content-types">',
        '<Default Extension="rels" ContentType="application/',
        'vnd.openxmlformats-package.relationships+xml"/>',
        '<Default Extension="xml" ContentType="application/xml"/>',
        f'<Override PartName="/xl/workbook.xml" ContentType="{_SHEET_MIME}.sheet.main+xml"/>',
        f'<Override PartName="/xl/styles.xml" ContentType="{_SHEET_MIME}.styles+xml"/>',
        "{sheets}</Types>",
    ]
)
_ROOT_RELS = "".join(
    [
        _XML,
        f'<Relationships xmlns="{_OOXML}/package/2006/relationships">',
        f'<Relationship Id="rId1" Type="{_DOC_REL}/officeDocument" Target="xl/workbook.xml"/>',
        "</Relationships>",
    ]
)
_FONT = '<sz val="11"/><name val="Calibri"/>'
_WRAP = '<alignment vertical="top" wrapText="1"/>'
_STYLES = "".join(
    [
        _XML,
        f'<styleSheet xmlns="{_OOXML}/spreadsheetml/2006/main">',
        f'<fonts count="2"><font>{_FONT}</font><font><b/>{_FONT}</font></fonts>',
        '<fills count="3"><fill><patternFill patternType="none"/></fill>',
        '<fill><patternFill patternType="gray125"/></fill>',
        '<fill><patternFill patternType="solid"><fgColor rgb="FFE8EEF7"/>',
        '<bgColor indexed="64"/></patternFill></fill></fills>',
        '<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>',
        '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/>',
        "</cellStyleXfs>",
        '<cellXfs count="3"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>',
        '<xf numFmtId="0" fontId="1" fillId="2" borderId="0" xfId="0" applyFont="1" ',
        f'applyFill="1" applyAlignment="1">{_WRAP}</xf>',
        '<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0" applyAlignment="1">',
        f"{_WRAP}</xf></cellXfs>",
        '<cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles>',
        "</styleSheet>",
    ]
)


@dataclass(frozen=True)
class Sheet:
    name: str
    header: Sequence[str]
    rows: Sequence[Sequence[str]]


def write_xlsx(sheets: Sequence[Sheet]) -> bytes:
    if not sheets:
        raise ValueError("a workbook needs at least one sheet")
    names = _unique_names([s.name for s in sheets])
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        overrides = "".join(
            f'<Override PartName="/xl/worksheets/sheet{i}.xml" '
            f'ContentType="{_SHEET_MIME}.worksheet+xml"/>'
            for i in range(1, len(sheets) + 1)
        )
        archive.writestr("[Content_Types].xml", _CONTENT_TYPES.format(sheets=overrides))
        archive.writestr("_rels/.rels", _ROOT_RELS)
        archive.writestr("xl/workbook.xml", _workbook(names))
        archive.writestr("xl/_rels/workbook.xml.rels", _workbook_rels(len(sheets)))
        archive.writestr("xl/styles.xml", _STYLES)
        for index, sheet in enumerate(sheets, start=1):
            archive.writestr(f"xl/worksheets/sheet{index}.xml", _worksheet(sheet))
    return buffer.getvalue()


def _unique_names(names: Sequence[str]) -> list[str]:
    out: list[str] = []
    for name in names:
        base = _SHEET_NAME_CHARS.sub(" ", name).strip()[:MAX_SHEET_NAME] or "Sheet"
        candidate, n = base, 2
        while candidate.casefold() in {o.casefold() for o in out}:
            suffix = f" ({n})"
            candidate, n = base[: MAX_SHEET_NAME - len(suffix)] + suffix, n + 1
        out.append(candidate)
    return out


def _workbook(names: Sequence[str]) -> str:
    sheets = "".join(
        f'<sheet name="{escape(name, {chr(34): "&quot;"})}" sheetId="{i}" r:id="rId{i}"/>'
        for i, name in enumerate(names, start=1)
    )
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        f"<sheets>{sheets}</sheets></workbook>"
    )


def _workbook_rels(count: int) -> str:
    rels = "".join(
        f'<Relationship Id="rId{i}" Type="http://schemas.openxmlformats.org/officeDocument/2006/'
        f'relationships/worksheet" Target="worksheets/sheet{i}.xml"/>'
        for i in range(1, count + 1)
    )
    styles_id = count + 1
    rels += (
        f'<Relationship Id="rId{styles_id}" Type="http://schemas.openxmlformats.org/'
        'officeDocument/2006/relationships/styles" Target="styles.xml"/>'
    )
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        f"{rels}</Relationships>"
    )


def column_letter(index: int) -> str:
    """0 -> A, 25 -> Z, 26 -> AA."""
    letters = ""
    index += 1
    while index:
        index, rest = divmod(index - 1, 26)
        letters = chr(65 + rest) + letters
    return letters


def _cell(ref: str, value: str, style: int) -> str:
    text = _INVALID_XML.sub("", value)[:MAX_CELL_CHARS]
    return (
        f'<c r="{ref}" t="inlineStr" s="{style}"><is><t xml:space="preserve">'
        f"{escape(text)}</t></is></c>"
    )


def _worksheet(sheet: Sheet) -> str:
    width = len(sheet.header)
    widths = [len(h) for h in sheet.header]
    rows_xml = []
    all_rows = [list(sheet.header), *[list(r) for r in sheet.rows]]
    for r, row in enumerate(all_rows, start=1):
        cells = []
        for c in range(width):
            value = str(row[c]) if c < len(row) and row[c] is not None else ""
            if r > 1:
                longest = max((len(line) for line in value.splitlines()), default=0)
                widths[c] = max(widths[c], longest)
            if value or r == 1:
                cells.append(_cell(f"{column_letter(c)}{r}", value, 1 if r == 1 else 2))
        rows_xml.append(f'<row r="{r}">{"".join(cells)}</row>')
    cols = "".join(
        f'<col min="{i}" max="{i}" width="{min(max(w + 2, MIN_WIDTH), MAX_WIDTH)}" '
        'customWidth="1"/>'
        for i, w in enumerate(widths, start=1)
    )
    last = f"{column_letter(max(width - 1, 0))}{len(all_rows)}"
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<sheetViews><sheetView workbookViewId="0"><pane ySplit="1" topLeftCell="A2" '
        'activePane="bottomLeft" state="frozen"/></sheetView></sheetViews>'
        f"<cols>{cols}</cols><sheetData>{''.join(rows_xml)}</sheetData>"
        f'<autoFilter ref="A1:{last}"/></worksheet>'
    )
