"""Đọc các bảng số trong docs/report/Baocao.docx theo tên bảng (vd "Bảng 4.5") để đối chiếu tự động."""
import re
from pathlib import Path
import docx
from docx.oxml.ns import qn

M = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"
ROOT = Path(__file__).resolve().parents[3]
DOCX = ROOT / "docs" / "report" / "Baocao.docx"


def _txt(e):
    return "".join(x.text or "" for x in e.iter(qn("w:t"), M + "t"))


def doc_cac_bang(path=DOCX):
    """Trả về {"Bảng 4.5": [[ô,...], ...]} cho bảng nằm ngay sau dòng chú thích 'Bảng x.y.'"""
    d = docx.Document(str(path))
    out, ten = {}, None
    for e in d.element.body.iterchildren():
        if e.tag == qn("w:p"):
            t = _txt(e).strip()
            m = re.match(r"^(Bảng \d+\.\d+)\.", t)
            if m:
                ten = m.group(1)
            elif t:
                ten = None
        elif e.tag == qn("w:tbl") and ten:
            out[ten] = [[_txt(tc).strip() for tc in tr.iter(qn("w:tc"))] for tr in e.iter(qn("w:tr"))]
            ten = None
    return out


def so(s):
    """'0,9483± 0,0091' -> (0.9483, 0.0091); '+0,0597 (3/3)p = 0,029' -> các số theo thứ tự."""
    s = s.replace("−", "-").replace("\u2009", "").replace(" ", "")
    return [float(x.replace(".", "").replace(",", ".")) if re.search(r"\d,\d", x) or re.fullmatch(r"-?\d+", x.replace(".", ""))
            else float(x) for x in re.findall(r"[+-]?\d[\d.]*,?\d*", s)]


def toan_van(path=DOCX):
    d = docx.Document(str(path))
    return [_txt(p._p) for p in d.paragraphs]
