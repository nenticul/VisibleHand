"""Minimal readers for .xlsx sheets and PDF text, using only the standard library.

The repo's environment has no pandas, openpyxl or PDF library; these readers cover
what the label sources need and nothing more.
"""

from __future__ import annotations

import re
import zipfile
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path

_NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
       "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships"}
_REL = "{http://schemas.openxmlformats.org/package/2006/relationships}Relationship"


def _col(ref: str) -> int:
    n = 0
    for ch in re.match(r"[A-Z]+", ref).group():
        n = n * 26 + ord(ch) - 64
    return n - 1


def xlsx_sheet(path: Path, sheet_name: str) -> list[list[str]]:
    """All rows of one sheet as lists of strings (empty cells as '')."""
    with zipfile.ZipFile(path) as z:
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            root = ET.fromstring(z.read("xl/sharedStrings.xml"))
            shared = ["".join(si.itertext()) for si in root.findall("m:si", _NS)]
        book = ET.fromstring(z.read("xl/workbook.xml"))
        rels = {r.get("Id"): r.get("Target") for r in ET.fromstring(z.read("xl/_rels/workbook.xml.rels")).iter(_REL)}
        target = None
        for s in book.iter(f"{{{_NS['m']}}}sheet"):
            if s.get("name") == sheet_name:
                target = rels[s.get(f"{{{_NS['r']}}}id")]
        if target is None:
            raise KeyError(f"{path.name} has no sheet {sheet_name!r}")
        target = target.lstrip("/")
        target = target if target.startswith("xl/") else "xl/" + target
        rows = []
        for r in ET.fromstring(z.read(target)).iterfind(".//m:sheetData/m:row", _NS):
            cells = {}
            for c in r.findall("m:c", _NS):
                v = c.find("m:v", _NS)
                x = v.text if v is not None else "".join(c.itertext())
                if c.get("t") == "s" and x:
                    x = shared[int(x)]
                cells[_col(c.get("r"))] = x or ""
            rows.append([cells.get(i, "") for i in range(max(cells) + 1)] if cells else [])
        return rows


def xlsx_sheet_names(path: Path) -> list[str]:
    with zipfile.ZipFile(path) as z:
        book = ET.fromstring(z.read("xl/workbook.xml"))
        return [s.get("name") for s in book.iter(f"{{{_NS['m']}}}sheet")]


def _unescape(raw: bytes) -> str:
    """Decode a PDF literal string: octal escapes are single bytes in the font's encoding."""
    out = bytearray()
    i = 0
    while i < len(raw):
        b = raw[i]
        if b == 0x5C and i + 1 < len(raw):  # backslash
            m = re.match(rb"[0-7]{1,3}", raw[i + 1:i + 4])
            if m:
                out.append(int(m.group(), 8) & 0xFF)
                i += 1 + len(m.group())
                continue
            out.append(raw[i + 1])
            i += 2
            continue
        out.append(b)
        i += 1
    return out.decode("cp1252", errors="replace")


def pdf_text(path: Path) -> str:
    """Text of a PDF whose content streams are Flate-compressed and use literal strings.

    Good enough for tables in IMF working papers; not a general PDF parser. Text
    pieces within a stream are joined in drawing order.
    """
    data = path.read_bytes()
    pieces = []
    for m in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", data, re.S):
        try:
            content = zlib.decompress(m.group(1))
        except zlib.error:
            continue
        strings = re.findall(rb"\(((?:[^()\\]|\\.)*)\)", content, re.S)
        if strings:
            pieces.append("".join(_unescape(s) for s in strings))
    return "\n".join(pieces)
