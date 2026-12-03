"""Phase 11: the final report as a Word document, and a PDF of it made by Microsoft Word.

Writes reports/11_report.docx in the structure of a formal work term report: letter of transmittal,
title page, summary, table of contents, lists of figures and tables, introduction, methods and
materials, discussion, conclusions, recommendations, references, bibliography and appendices. Pages
before the introduction are numbered i, ii, iii... (the title page counts as i but shows no number);
the body starts again at 1 (unnumbered on the first page of the introduction), and the appendices
continue that numbering. Every major section starts on a new page.

The prose is written here; every number in the report's tables is read from the Phase 7 tables
(reports/analysis/*.csv), the Phase 2 and 4 reference scores and the Phase 1 splits, so the tables
cannot drift from the analysis. The figures come from scripts/report_figures.py (run it first).

The .docx is built from plain XML with the standard library, so the script needs nothing beyond the
project's environment. With --word (the default on a Mac with Microsoft Word), Word opens the file,
fills in the table of contents and both lists with their page numbers, saves the .docx again and
exports reports/11_report.pdf. Without Word the file asks Word to update its fields when it is
first opened instead.

Placeholders that only the author can fill (names, addresses, student number, dates, the
confidentiality statement) are highlighted in yellow in the document.

Usage: .venv/bin/python scripts/build_report.py            (Word must be installed; about 30 s)
       .venv/bin/python scripts/build_report.py --no-word  (.docx only, page numbers filled in on opening)
"""

import argparse
import datetime
import re
import struct
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from xml.dom import minidom
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze as A  # noqa: E402  (reference scores and number formatting shared with Phase 7)

ROOT = A.ROOT
ANALYSIS = ROOT / "reports" / "analysis"
FIGS = ROOT / "reports" / "report"
OUT_DOCX = ROOT / "reports" / "11_report.docx"
OUT_PDF = ROOT / "reports" / "11_report.pdf"

TEXT_WIDTH = 9360  # twips: 6.5 inches, a US Letter page with 1-inch margins
EMU_PER_INCH = 914400

TITLE = "Generic versus Specialized Text-to-Speech Models under Data Scarcity"
SUBTITLE = "A controlled comparison of shared and per-speaker voices trained on 10 to 120 minutes of speech"

# =============================================================================================
# A minimal WordprocessingML writer
# =============================================================================================

NS = ('xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
      'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
      'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
      'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
      'xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"')
MARKUP = re.compile(r"(\*\*.+?\*\*|\*.+?\*|\[\[.+?\]\]|\^\{.+?\}|_\{.+?\})")


def plain(text):
    """Text without markup, for word counts."""
    return MARKUP.sub(lambda m: m.group(0).strip("*[]^_{}"), text)


def run(text, bold=False, italic=False, highlight=False, vert=None, size=None, font=None, color=None):
    props = ""
    if font:
        props += f'<w:rFonts w:ascii="{font}" w:hAnsi="{font}" w:cs="{font}"/>'
    if bold:
        props += "<w:b/><w:bCs/>"
    if italic:
        props += "<w:i/><w:iCs/>"
    if color:
        props += f'<w:color w:val="{color}"/>'
    if size:
        props += f'<w:sz w:val="{int(size * 2)}"/><w:szCs w:val="{int(size * 2)}"/>'
    if highlight:
        props += '<w:highlight w:val="yellow"/>'
    if vert:
        props += f'<w:vertAlign w:val="{vert}"/>'
    rpr = f"<w:rPr>{props}</w:rPr>" if props else ""
    parts = []
    for k, line in enumerate(text.split("\n")):
        if k:
            parts.append("<w:br/>")
        for j, chunk in enumerate(line.split("\t")):
            if j:
                parts.append("<w:tab/>")
            if chunk:
                parts.append(f'<w:t xml:space="preserve">{escape(chunk)}</w:t>')
    return f"<w:r>{rpr}{''.join(parts)}</w:r>"


def runs(text, **base):
    """Inline markup: **bold**, *italic*, [[placeholder]] (highlighted), ^{superscript}, _{subscript}."""
    out = []
    for piece in MARKUP.split(text):
        if not piece:
            continue
        kw = dict(base)
        if piece.startswith("**") and piece.endswith("**"):
            kw["bold"], piece = True, piece[2:-2]
        elif piece.startswith("[[") and piece.endswith("]]"):
            kw["highlight"], piece = True, "[" + piece[2:-2] + "]"
        elif piece.startswith("^{"):
            kw["vert"], piece = "superscript", piece[2:-1]
        elif piece.startswith("_{"):
            kw["vert"], piece = "subscript", piece[2:-1]
        elif piece.startswith("*") and piece.endswith("*") and len(piece) > 2:
            kw["italic"], piece = True, piece[1:-1]
        out.append(run(piece, **kw))
    return "".join(out)


def ppr(style=None, keep_next=False, page_break=False, num=None, spacing=None, ind=None, jc=None, sect=""):
    x = ""
    if style:
        x += f'<w:pStyle w:val="{style}"/>'
    if keep_next:
        x += "<w:keepNext/>"
    if page_break:
        x += "<w:pageBreakBefore/>"
    if num:
        x += f'<w:numPr><w:ilvl w:val="0"/><w:numId w:val="{num}"/></w:numPr>'
    if spacing:
        x += "<w:spacing " + " ".join(f'w:{k}="{v}"' for k, v in spacing.items()) + "/>"
    if ind:
        x += "<w:ind " + " ".join(f'w:{k}="{v}"' for k, v in ind.items()) + "/>"
    if jc:
        x += f'<w:jc w:val="{jc}"/>'
    x += sect
    return f"<w:pPr>{x}</w:pPr>" if x else ""


def png_size(path):
    with open(path, "rb") as f:
        head = f.read(24)
    return struct.unpack(">II", head[16:24])


class Doc:
    def __init__(self):
        self.body = []
        self.images = []  # (rel id, file name, source path)
        self.counting = False
        self.words = 0
        self.fig_ids = 0
        self.captions = {"figure": [], "table": []}

    # -- text ------------------------------------------------------------------------------
    def p(self, text, style=None, count=True, **kw):
        if self.counting and count:
            self.words += len(plain(text).split())
        base = {k: kw.pop(k) for k in ("size", "font", "color", "bold", "italic") if k in kw}
        self.body.append(f"<w:p>{ppr(style, **kw)}{runs(text, **base)}</w:p>")

    def h1(self, text, page_break=None):
        self.body.append(f"<w:p>{ppr('Heading1')}{runs(text)}</w:p>")

    def h2(self, text):
        self.body.append(f"<w:p>{ppr('Heading2')}{runs(text)}</w:p>")

    def bullets(self, items, style="ListParagraph", num=1):
        for t in items:
            self.p(t, style=style, num=num)

    def blank(self, n=1, style=None):
        for _ in range(n):
            self.body.append(f"<w:p>{ppr(style)}</w:p>")

    def page_break(self):
        self.body.append('<w:p><w:r><w:br w:type="page"/></w:r></w:p>')

    # -- fields ----------------------------------------------------------------------------
    def field(self, instr, placeholder, style):
        self.body.append(
            f"<w:p>{ppr(style)}"
            '<w:r><w:fldChar w:fldCharType="begin" w:dirty="true"/></w:r>'
            f'<w:r><w:instrText xml:space="preserve"> {escape(instr)} </w:instrText></w:r>'
            '<w:r><w:fldChar w:fldCharType="separate"/></w:r>'
            f"{run(placeholder)}"
            '<w:r><w:fldChar w:fldCharType="end"/></w:r></w:p>')

    # -- sections --------------------------------------------------------------------------
    @staticmethod
    def sect_pr(default_footer, first_footer=None, fmt=None, start=None):
        refs = f'<w:footerReference w:type="default" r:id="{default_footer}"/>'
        if first_footer:
            refs += f'<w:footerReference w:type="first" r:id="{first_footer}"/>'
        num = ""
        if fmt:
            num = f'<w:pgNumType w:fmt="{fmt}"' + (f' w:start="{start}"' if start else "") + "/>"
        return (f'<w:sectPr>{refs}<w:type w:val="nextPage"/><w:pgSz w:w="12240" w:h="15840"/>'
                '<w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440" w:header="720" '
                f'w:footer="720" w:gutter="0"/>{num}<w:cols w:space="720"/>'
                + ("<w:titlePg/>" if first_footer else "") + "</w:sectPr>")

    def end_section(self, **kw):
        self.body.append(f"<w:p>{ppr(spacing={'before': 0, 'after': 0}, sect=self.sect_pr(**kw))}</w:p>")

    # -- figures and tables ----------------------------------------------------------------
    def figure(self, path, number, title, note=None, width_in=6.5):
        w_px, h_px = png_size(path)
        cx = int(width_in * EMU_PER_INCH)
        cy = int(cx * h_px / w_px)
        self.fig_ids += 1
        rid = f"rIdImg{self.fig_ids}"
        name = Path(path).name
        self.images.append((rid, name, Path(path)))
        n = self.fig_ids
        drawing = (
            f'<w:r><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="{cx}" cy="{cy}"/>'
            '<wp:effectExtent l="0" t="0" r="0" b="0"/>'
            f'<wp:docPr id="{n}" name="Figure {escape(str(number))}" descr="{escape(plain(title))}"/>'
            '<wp:cNvGraphicFramePr><a:graphicFrameLocks noChangeAspect="1"/></wp:cNvGraphicFramePr>'
            '<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:pic>'
            f'<pic:nvPicPr><pic:cNvPr id="{n}" name="{escape(name)}"/><pic:cNvPicPr/></pic:nvPicPr>'
            f'<pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
            f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
            '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic></a:graphicData></a:graphic>'
            "</wp:inline></w:drawing></w:r>")
        self.body.append(f"<w:p>{ppr('FigureImage')}{drawing}</w:p>")
        cap = f"**Figure {number}.** {title}"
        self.captions["figure"].append(f"Figure {number}. {title}")
        self.body.append(f"<w:p>{ppr('FigureCaption', keep_next=bool(note))}{runs(cap)}</w:p>")
        if note:
            self.body.append(f"<w:p>{ppr('Note')}{runs(note)}</w:p>")

    def table(self, number, title, header, rows, widths, align=None, note=None, size=9, new_page=False):
        """header: list of header rows; a cell is text or (text, span). rows: lists of cell texts, or
        ("group", text) for a full-width label row."""
        assert sum(widths) == TEXT_WIDTH, (number, sum(widths))
        n_cols = len(widths)
        align = align or ["left"] + ["center"] * (n_cols - 1)
        self.captions["table"].append(f"Table {number}. {title}")
        self.body.append(f"<w:p>{ppr('TableCaption', page_break=new_page)}{runs(f'**Table {number}.** {title}')}</w:p>")
        border = lambda side, sz, color="000000": f'<w:{side} w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'  # noqa: E731
        x = ['<w:tbl><w:tblPr><w:tblW w:w="9360" w:type="dxa"/><w:jc w:val="center"/><w:tblBorders>'
             + border("top", 8) + border("bottom", 8) + border("insideH", 2, "BFBFBF")
             + '</w:tblBorders><w:tblLayout w:type="fixed"/><w:tblCellMar><w:top w:w="29" w:type="dxa"/>'
             '<w:left w:w="72" w:type="dxa"/><w:bottom w:w="29" w:type="dxa"/><w:right w:w="72" w:type="dxa"/>'
             '</w:tblCellMar><w:tblLook w:val="04A0" w:firstRow="1" w:lastRow="0" w:firstColumn="1" '
             'w:lastColumn="0" w:noHBand="0" w:noVBand="1"/></w:tblPr><w:tblGrid>']
        x += [f'<w:gridCol w:w="{w}"/>' for w in widths]
        x.append("</w:tblGrid>")

        def cell(text, width, span=1, jc="left", head=False, last_head=False, fill=None):
            props = f'<w:tcW w:w="{width}" w:type="dxa"/>'
            if span > 1:
                props += f'<w:gridSpan w:val="{span}"/>'
            if last_head:
                props += "<w:tcBorders>" + border("bottom", 6) + "</w:tcBorders>"
            if fill:
                props += f'<w:shd w:val="clear" w:color="auto" w:fill="{fill}"/>'
            props += '<w:vAlign w:val="center"/>'
            content = runs(text, bold=head, size=size, font="Arial")
            para = f"<w:p>{ppr('TableText', jc=jc)}{content}</w:p>"
            return f"<w:tc><w:tcPr>{props}</w:tcPr>{para}</w:tc>"

        for k, hrow in enumerate(header):
            x.append("<w:tr><w:trPr><w:cantSplit/><w:tblHeader/></w:trPr>")
            col = 0
            for c in hrow:
                text, span = (c if isinstance(c, tuple) else (c, 1))
                w = sum(widths[col:col + span])
                jc = "center" if span > 1 else align[col]
                x.append(cell(text, w, span, jc, head=True, last_head=(k == len(header) - 1) or span > 1,
                              fill="F2F2F2"))
                col += span
            x.append("</w:tr>")
        for r in rows:
            x.append("<w:tr><w:trPr><w:cantSplit/></w:trPr>")
            if isinstance(r, tuple) and r[0] == "group":
                x.append(cell(f"**{r[1]}**", TEXT_WIDTH, n_cols, "left", fill="FAFAFA"))
            else:
                for col, (text, w) in enumerate(zip(r, widths)):
                    x.append(cell(str(text), w, 1, align[col]))
            x.append("</w:tr>")
        x.append("</w:tbl>")
        self.body.append("".join(x))
        if note:
            self.body.append(f"<w:p>{ppr('Note')}{runs(note)}</w:p>")
        else:
            self.body.append(f"<w:p>{ppr('Note', spacing={'before': 0, 'after': 120})}</w:p>")


# =============================================================================================
# Package parts
# =============================================================================================

STYLES = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
<w:docDefaults><w:rPrDefault><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:eastAsia="Times New Roman" w:cs="Times New Roman"/><w:sz w:val="24"/><w:szCs w:val="24"/><w:lang w:val="en-CA" w:eastAsia="en-US" w:bidi="ar-SA"/></w:rPr></w:rPrDefault>
<w:pPrDefault><w:pPr><w:spacing w:after="160" w:line="276" w:lineRule="auto"/></w:pPr></w:pPrDefault></w:docDefaults>
<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/><w:qFormat/><w:pPr><w:widowControl/></w:pPr></w:style>
<w:style w:type="character" w:default="1" w:styleId="DefaultParagraphFont"><w:name w:val="Default Paragraph Font"/><w:uiPriority w:val="1"/><w:semiHidden/><w:unhideWhenUsed/></w:style>
<w:style w:type="table" w:default="1" w:styleId="TableNormal"><w:name w:val="Normal Table"/><w:uiPriority w:val="99"/><w:semiHidden/><w:unhideWhenUsed/><w:tblPr><w:tblInd w:w="0" w:type="dxa"/><w:tblCellMar><w:top w:w="0" w:type="dxa"/><w:left w:w="108" w:type="dxa"/><w:bottom w:w="0" w:type="dxa"/><w:right w:w="108" w:type="dxa"/></w:tblCellMar></w:tblPr></w:style>
<w:style w:type="numbering" w:default="1" w:styleId="NoList"><w:name w:val="No List"/><w:uiPriority w:val="99"/><w:semiHidden/><w:unhideWhenUsed/></w:style>
<w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:uiPriority w:val="9"/><w:qFormat/><w:pPr><w:keepNext/><w:keepLines/><w:pageBreakBefore/><w:tabs><w:tab w:val="left" w:pos="567"/></w:tabs><w:spacing w:before="0" w:after="240" w:line="240" w:lineRule="auto"/><w:outlineLvl w:val="0"/></w:pPr><w:rPr><w:rFonts w:ascii="Arial" w:hAnsi="Arial" w:cs="Arial"/><w:b/><w:bCs/><w:sz w:val="30"/><w:szCs w:val="30"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Heading2"><w:name w:val="heading 2"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:uiPriority w:val="9"/><w:unhideWhenUsed/><w:qFormat/><w:pPr><w:keepNext/><w:keepLines/><w:tabs><w:tab w:val="left" w:pos="720"/></w:tabs><w:spacing w:before="280" w:after="100" w:line="240" w:lineRule="auto"/><w:outlineLvl w:val="1"/></w:pPr><w:rPr><w:rFonts w:ascii="Arial" w:hAnsi="Arial" w:cs="Arial"/><w:b/><w:bCs/><w:sz w:val="24"/><w:szCs w:val="24"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="ContentsTitle"><w:name w:val="Contents Title"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/><w:pPr><w:keepNext/><w:pageBreakBefore/><w:spacing w:before="0" w:after="240" w:line="240" w:lineRule="auto"/></w:pPr><w:rPr><w:rFonts w:ascii="Arial" w:hAnsi="Arial" w:cs="Arial"/><w:b/><w:bCs/><w:sz w:val="30"/><w:szCs w:val="30"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="TOC1"><w:name w:val="toc 1"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:uiPriority w:val="39"/><w:unhideWhenUsed/><w:pPr><w:tabs><w:tab w:val="left" w:pos="440"/><w:tab w:val="right" w:leader="dot" w:pos="9350"/></w:tabs><w:spacing w:before="60" w:after="60" w:line="240" w:lineRule="auto"/><w:ind w:left="0" w:right="720"/></w:pPr></w:style>
<w:style w:type="paragraph" w:styleId="TOC2"><w:name w:val="toc 2"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:uiPriority w:val="39"/><w:unhideWhenUsed/><w:pPr><w:tabs><w:tab w:val="left" w:pos="1000"/><w:tab w:val="right" w:leader="dot" w:pos="9350"/></w:tabs><w:spacing w:before="0" w:after="40" w:line="240" w:lineRule="auto"/><w:ind w:left="440" w:right="720"/></w:pPr></w:style>
<w:style w:type="paragraph" w:styleId="ListParagraph"><w:name w:val="List Paragraph"/><w:basedOn w:val="Normal"/><w:uiPriority w:val="34"/><w:qFormat/><w:pPr><w:spacing w:after="100"/><w:ind w:left="360" w:hanging="360"/></w:pPr></w:style>
<w:style w:type="paragraph" w:styleId="FigureImage"><w:name w:val="Figure Image"/><w:basedOn w:val="Normal"/><w:pPr><w:keepNext/><w:spacing w:before="200" w:after="60" w:line="240" w:lineRule="auto"/><w:jc w:val="center"/></w:pPr></w:style>
<w:style w:type="paragraph" w:styleId="FigureCaption"><w:name w:val="Figure Caption"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/><w:pPr><w:keepLines/><w:spacing w:before="60" w:after="240" w:line="240" w:lineRule="auto"/></w:pPr><w:rPr><w:sz w:val="21"/><w:szCs w:val="21"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="TableCaption"><w:name w:val="Table Caption"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/><w:pPr><w:keepNext/><w:keepLines/><w:spacing w:before="240" w:after="100" w:line="240" w:lineRule="auto"/></w:pPr><w:rPr><w:sz w:val="21"/><w:szCs w:val="21"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Note"><w:name w:val="Figure or Table Note"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:pPr><w:spacing w:before="60" w:after="240" w:line="240" w:lineRule="auto"/></w:pPr><w:rPr><w:color w:val="333333"/><w:sz w:val="18"/><w:szCs w:val="18"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="TableText"><w:name w:val="Table Text"/><w:basedOn w:val="Normal"/><w:pPr><w:spacing w:before="0" w:after="0" w:line="240" w:lineRule="auto"/></w:pPr><w:rPr><w:rFonts w:ascii="Arial" w:hAnsi="Arial" w:cs="Arial"/><w:sz w:val="18"/><w:szCs w:val="18"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Formula"><w:name w:val="Formula"/><w:basedOn w:val="Normal"/><w:pPr><w:keepLines/><w:spacing w:before="60" w:after="160" w:line="240" w:lineRule="auto"/><w:ind w:left="360"/></w:pPr><w:rPr><w:rFonts w:ascii="Courier New" w:hAnsi="Courier New" w:cs="Courier New"/><w:sz w:val="18"/><w:szCs w:val="18"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Reference"><w:name w:val="Reference Entry"/><w:basedOn w:val="Normal"/><w:pPr><w:keepLines/><w:spacing w:after="140" w:line="250" w:lineRule="auto"/><w:ind w:left="567" w:hanging="567"/></w:pPr></w:style>
<w:style w:type="paragraph" w:styleId="Letter"><w:name w:val="Letter Text"/><w:basedOn w:val="Normal"/><w:pPr><w:spacing w:after="170" w:line="240" w:lineRule="auto"/></w:pPr><w:rPr><w:sz w:val="22"/><w:szCs w:val="22"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="TitleMain"><w:name w:val="Report Title"/><w:basedOn w:val="Normal"/><w:qFormat/><w:pPr><w:spacing w:before="2400" w:after="360" w:line="240" w:lineRule="auto"/><w:jc w:val="center"/></w:pPr><w:rPr><w:rFonts w:ascii="Arial" w:hAnsi="Arial" w:cs="Arial"/><w:b/><w:bCs/><w:caps/><w:sz w:val="36"/><w:szCs w:val="36"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="TitleSub"><w:name w:val="Report Subtitle"/><w:basedOn w:val="Normal"/><w:pPr><w:spacing w:after="1400" w:line="276" w:lineRule="auto"/><w:jc w:val="center"/></w:pPr><w:rPr><w:rFonts w:ascii="Arial" w:hAnsi="Arial" w:cs="Arial"/><w:sz w:val="26"/><w:szCs w:val="26"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="TitleInfo"><w:name w:val="Title Page Text"/><w:basedOn w:val="Normal"/><w:pPr><w:spacing w:after="480" w:line="276" w:lineRule="auto"/><w:jc w:val="center"/></w:pPr></w:style>
<w:style w:type="paragraph" w:styleId="Footer"><w:name w:val="footer"/><w:basedOn w:val="Normal"/><w:uiPriority w:val="99"/><w:unhideWhenUsed/><w:pPr><w:spacing w:after="0"/><w:jc w:val="center"/></w:pPr><w:rPr><w:sz w:val="22"/><w:szCs w:val="22"/></w:rPr></w:style>
<w:style w:type="character" w:styleId="Hyperlink"><w:name w:val="Hyperlink"/><w:uiPriority w:val="99"/><w:unhideWhenUsed/></w:style>
</w:styles>"""

NUMBERING = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:numbering xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
<w:abstractNum w:abstractNumId="0"><w:multiLevelType w:val="hybridMultilevel"/><w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="bullet"/><w:lvlText w:val="•"/><w:lvlJc w:val="left"/><w:pPr><w:ind w:left="360" w:hanging="360"/></w:pPr><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman"/></w:rPr></w:lvl></w:abstractNum>
<w:abstractNum w:abstractNumId="1"><w:multiLevelType w:val="hybridMultilevel"/><w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="decimal"/><w:lvlText w:val="%1."/><w:lvlJc w:val="left"/><w:pPr><w:ind w:left="360" w:hanging="360"/></w:pPr></w:lvl></w:abstractNum>
<w:num w:numId="1"><w:abstractNumId w:val="0"/></w:num>
<w:num w:numId="2"><w:abstractNumId w:val="1"/></w:num>
<w:num w:numId="3"><w:abstractNumId w:val="1"/><w:lvlOverride w:ilvl="0"><w:startOverride w:val="1"/></w:lvlOverride></w:num>
</w:numbering>"""

FOOTER_PAGE = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
               f'<w:ftr {NS}><w:p><w:pPr><w:pStyle w:val="Footer"/></w:pPr>'
               '<w:fldSimple w:instr=" PAGE "><w:r><w:t>1</w:t></w:r></w:fldSimple></w:p></w:ftr>')
FOOTER_EMPTY = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                f'<w:ftr {NS}><w:p><w:pPr><w:pStyle w:val="Footer"/></w:pPr></w:p></w:ftr>')


def settings(update_fields):
    return ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<w:settings xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            '<w:zoom w:percent="100"/><w:defaultTabStop w:val="720"/><w:characterSpacingControl w:val="doNotCompress"/>'
            + ('<w:updateFields w:val="true"/>' if update_fields else "")
            + '<w:compat><w:compatSetting w:name="compatibilityMode" w:uri="http://schemas.microsoft.com/office/word" w:val="15"/></w:compat>'
            '<w:themeFontLang w:val="en-CA"/></w:settings>')


def write_package(doc, path, update_fields):
    body = "".join(doc.body)
    final_sect = Doc.sect_pr("rIdFtrPage", "rIdFtrEmpty", "decimal", 1)
    document = (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:document {NS}><w:body>'
                f"{body}{final_sect}</w:body></w:document>")
    minidom.parseString(document.encode("utf-8"))  # fails loudly on malformed XML
    rels = ['<Relationship Id="rIdStyles" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>',
            '<Relationship Id="rIdSettings" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/settings" Target="settings.xml"/>',
            '<Relationship Id="rIdNumbering" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/numbering" Target="numbering.xml"/>',
            '<Relationship Id="rIdFtrPage" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/footer" Target="footer1.xml"/>',
            '<Relationship Id="rIdFtrEmpty" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/footer" Target="footer2.xml"/>']
    rels += [f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" '
             f'Target="media/{name}"/>' for rid, name, _ in doc.images]
    ct = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
          '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
          '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
          '<Default Extension="xml" ContentType="application/xml"/><Default Extension="png" ContentType="image/png"/>'
          '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
          '<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>'
          '<Override PartName="/word/settings.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.settings+xml"/>'
          '<Override PartName="/word/numbering.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.numbering+xml"/>'
          '<Override PartName="/word/footer1.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml"/>'
          '<Override PartName="/word/footer2.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml"/>'
          '<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>'
          '<Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>'
          "</Types>")
    root_rels = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                 '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                 '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
                 '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>'
                 '<Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" Target="docProps/app.xml"/>'
                 "</Relationships>")
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    core = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
            'xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" '
            'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
            f"<dc:title>{escape(TITLE)}</dc:title><dc:subject>{escape(SUBTITLE)}</dc:subject>"
            f'<dcterms:created xsi:type="dcterms:W3CDTF">{now}</dcterms:created>'
            f'<dcterms:modified xsi:type="dcterms:W3CDTF">{now}</dcterms:modified></cp:coreProperties>')
    app = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
           '<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties">'
           "<Application>Microsoft Office Word</Application></Properties>")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", ct)
        z.writestr("_rels/.rels", root_rels)
        z.writestr("docProps/core.xml", core)
        z.writestr("docProps/app.xml", app)
        z.writestr("word/document.xml", document)
        z.writestr("word/styles.xml", STYLES)
        z.writestr("word/numbering.xml", NUMBERING)
        z.writestr("word/settings.xml", settings(update_fields))
        z.writestr("word/footer1.xml", FOOTER_PAGE)
        z.writestr("word/footer2.xml", FOOTER_EMPTY)
        z.writestr("word/_rels/document.xml.rels",
                   '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                   '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                   + "".join(rels) + "</Relationships>")
        for _, name, src in doc.images:
            z.write(src, f"word/media/{name}")


# =============================================================================================
# Numbers from the analysis
# =============================================================================================

def minus(s):
    """Typographic minus signs in numbers ("-0.07" -> "−0.07"), leaving en-dash ranges alone."""
    return re.sub(r"(?<![\w.])-(?=\d)", "−", s)


def num(metric, v, signed=False):
    return minus(A.fmt(metric, v, signed))


def ci(metric, est, lo, hi, signed=True, sep=" "):
    return minus(f"{A.fmt(metric, est, signed)}{sep}[{A.fmt(metric, lo, signed)}, {A.fmt(metric, hi, signed)}]")


class Data:
    def __init__(self):
        self.refs = A.load_references()
        ref = pd.read_csv(A.REF_DIR / "summary.csv")
        self.vocoder = ref[ref["condition"] == "vocoder"].set_index("speaker")
        self.cond = pd.read_csv(ANALYSIS / "conditions.csv")
        runs = pd.read_csv(ANALYSIS / "runs.csv")
        self.runs = runs[runs["target"] != A.ALL]
        self.gaps = pd.read_csv(ANALYSIS / "gaps.csv", dtype={"at": str})
        self.mixed = pd.read_csv(ANALYSIS / "mixed_models.csv")
        self.eff = pd.read_csv(ANALYSIS / "efficiency.csv")
        self.selection = pd.read_csv(ANALYSIS / "selection.csv")
        self.summary = pd.read_csv(ROOT / "results" / "summary.csv")

    def cond_value(self, arm, level, target, metric, subset="a"):
        r = self.cond.query("arm == @arm and level == @level and target == @target and metric == @metric "
                            "and subset == @subset").iloc[0]
        return r

    def mixed_term(self, metric, fit, term):
        return self.mixed.query("metric == @metric and fit == @fit and term == @term").iloc[0]

    def gap(self, arm, versus, at, metric, target="all"):
        return self.gaps.query("arm == @arm and versus == @versus and target == @target and metric == @metric "
                               "and at == @at").iloc[0]


# =============================================================================================
# The report
# =============================================================================================

def letter(doc):
    L = "Letter"
    doc.p("[[Your street address]]\n[[City, Province  Postal code]]", style=L)
    doc.p("[[Date]]", style=L)
    doc.p("[[Coordinator's full name]]\n[[Coordinator's title]]\n[[Co-operative Education Program]]\n"
          "[[University]]\n[[University address]]", style=L)
    doc.p("Dear [[Coordinator's name]]:", style=L)
    doc.p(f"**Re: Work term report, “{TITLE}”**", style=L)
    doc.p(f"Please accept the enclosed report, “{TITLE}”, which I prepared for [[Manager's name]], "
          "[[Manager's title]], [[Department]], [[Company]], during my [[term and year]] work term.", style=L)
    doc.p("The terms of reference were to determine, under controlled conditions, whether one shared "
          "multi-speaker text-to-speech model loses quality more slowly than separate models for each speaker "
          "as the recorded speech available for each speaker falls from two hours to ten minutes, and to "
          "recommend which approach to use when only minutes of a new voice are available. The investigation "
          "was authorized by [[Manager's name]] as [[my thesis project / a work term project]]. "
          "[[Confidentiality: for example, “The report contains no confidential information: all speech "
          "data come from a public corpus released under the CC BY 4.0 licence.”]]", style=L)
    doc.p("The work took twelve weeks. I built a data pipeline on a public corpus, an automatic evaluation "
          "pipeline and a training harness, ran a pilot study, trained 50 models on rented cloud graphics "
          "processors over about five days, and analysed the results statistically. Every result comes from "
          "objective measurements on 100 held-out sentences per speaker, repeated with two training seeds; no "
          "human listening test was run.", style=L)
    doc.p("I believe the recommendations are well supported for the conditions tested: the main finding holds "
          "for all three speakers and survives a statistical model that accounts for variation between training "
          "runs. They rest, however, on one model architecture, three English speakers and two seeds, so the "
          "report states these limits and recommends how to extend the work before the results are applied "
          "more widely.", style=L)
    doc.p("I would like to thank [[Manager's name]] for [[their guidance and support throughout the project]].",
          style=L)
    doc.p("Yours sincerely,", style=L, spacing={"after": 900})
    doc.p("[[Your full name]]\n[[Student number]]", style=L)
    doc.p("Enclosure: Work term report", style=L, size=10)


def title_page(doc):
    doc.p(TITLE, style="TitleMain")
    doc.p(SUBTITLE, style="TitleSub")
    doc.p("**Prepared for**\n[[Manager's name]], [[Manager's title]]\n[[Department]]\n[[Company]], [[City]]",
          style="TitleInfo")
    doc.p("**Prepared by**\n[[Your full name]]\n[[Student number]]\n[[Program]], [[University]]\n"
          "[[Work term number, e.g. Work Term 3]]", style="TitleInfo")
    doc.p("[[Date of submission]]", style="TitleInfo")
    doc.p("[[Confidentiality statement, e.g. Not confidential]]", style="TitleInfo", spacing={"after": 0})


def summary(doc):
    doc.h1("Summary")
    doc.p("Building a synthetic voice for a new speaker normally needs hours of recorded speech, yet in many "
          "settings only minutes exist and no suitable pretrained model is available. This report compares two "
          "ways of training text-to-speech (TTS) models from scratch in that situation: a specialized model for "
          "each speaker, and one generic model shared by several speakers. Three hypotheses were tested: that the "
          "generic model degrades more slowly as each speaker’s data shrinks (H1); that adding extra speakers "
          "helps beyond adding more of the target speakers’ data (H2); and that specialized models stop "
          "producing intelligible speech somewhere between 10 and 30 minutes (H3).")
    doc.p("Three target speakers from the public Hi-Fi TTS corpus were given 10, 30, 60 or 120 minutes each in "
          "three arms: specialized models (S), one generic model of the three targets (G3), and one generic model "
          "with seven extra speakers of two hours each (G+). All 50 models used the same Matcha-TTS architecture, "
          "frozen HiFi-GAN vocoder and 150,000-step training budget, with two random seeds and a second "
          "10-minute sample. Each model read the same 100 unseen sentences per speaker, scored automatically for "
          "intelligibility (word error rate, WER), speaker similarity (SIM) and predicted naturalness (UTMOS).")
    doc.p("H1 was supported. Specialized models lost 5.6 more points of WER per halving of data than G+ (95% "
          "confidence interval 1.2 to 10.1, with variation between training runs modelled), and also lost "
          "similarity and naturalness faster. The difference is concentrated at 10 minutes: from 30 minutes "
          "upward, all arms stayed within about one WER point of the real recordings, and specialized models "
          "were the most similar to their speakers. H2 was partly supported: at 10 minutes G+ was more "
          "intelligible (0.8 points) and more natural (0.36 UTMOS) than G3 on both 10-minute samples, but not "
          "reliably more similar, and at 120 minutes G3 was ahead on similarity and naturalness. H3 was "
          "supported for one speaker of three: two of four specialized 10-minute models of that speaker were "
          "unintelligible (96% and 99% WER), depending on the seed, while no generic model failed. Specialized "
          "models needed about 2.5 to 3 times as much data to come within one point of real-recording WER.")
    doc.p("The report recommends a generic model with extra speakers whenever a voice has 30 minutes of "
          "recordings or less, specialized models only from about an hour upward where similarity matters most, "
          "and several seeds for any model trained on little data. These conclusions assume that automatic "
          "metrics stand in for listeners, and they are limited to one architecture, three English speakers and "
          "two seeds.")


def introduction(doc):
    doc.h1("1\tIntroduction")
    doc.h2("1.1\tSubject and purpose")
    doc.p("Text-to-speech (TTS) synthesis converts written text into spoken audio. Most current neural systems "
          "work in two stages: an *acoustic model* predicts a mel spectrogram (a time–frequency image of the "
          "sound on a perceptual frequency scale) from the text, and a *vocoder* turns that spectrogram into a "
          "waveform. The acoustic model is the part that learns a particular voice, and it is trained on "
          "recordings of that voice paired with their transcripts.")
    doc.p("When only minutes of a new speaker are available, an acoustic model can be trained from scratch in two "
          "ways. A *specialized* model is trained on that speaker alone. A *generic*, or multi-speaker, model is "
          "trained on several speakers at once and is told which voice to produce through a *speaker embedding*, "
          "a vector it learns for each speaker (Gibiansky et al., 2017). The generic model can learn pronunciation "
          "from every speaker’s data but must share its capacity between voices. Latorre et al. (2019) found "
          "that a multi-speaker Tacotron 2 model (Shen et al., 2018) trained on 5,000 sentences from seven speakers "
          "sounded more natural and was more stable than single-speaker models trained on 15,000 sentences. Their "
          "smallest per-speaker set, however, was 1,250 sentences, and their model generated speech one frame at "
          "a time. Whether the advantage holds at a few minutes per speaker, with a modern parallel model, had "
          "not been measured.")
    doc.p("The purpose of this report is to determine which approach degrades more slowly as each speaker’s "
          "data falls from 120 to 10 minutes, and to recommend an approach for building voices from minutes of "
          "speech. Three hypotheses were tested:")
    doc.bullets([
        "**H1:** the generic model degrades more slowly; its advantage in intelligibility and speaker "
        "similarity grows as per-speaker data shrinks.",
        "**H2:** the number of speakers matters, not only the amount of data; at 10 to 30 minutes, a generic "
        "model with seven extra speakers beats one trained on the three target speakers alone, and the two "
        "converge by two hours.",
        "**H3:** specialized models have a breakdown point, expected between 10 and 30 minutes, below which "
        "their word error rate on test sentences exceeds 50%."])
    doc.h2("1.2\tScope")
    doc.p("Every model was trained from scratch on English speech from one public corpus, with one acoustic model "
          "(Matcha-TTS) and one shared pretrained vocoder. The study covers three target speakers at four data "
          "levels (10, 30, 60 and 120 minutes), two random seeds, and a second 10-minute sample of each speaker. "
          "Quality was measured with automatic metrics only. Adapting a large pretrained or voice-cloning model "
          "(Jia et al., 2018), the usual answer when such a model exists, is outside the scope: the question "
          "matters most where none exists, as for many low-resource languages.")
    doc.h2("1.3\tPlan of development")
    doc.p("Section 2 describes the data, the experimental design, the model and its training, and the "
          "evaluation and statistical methods in enough detail to repeat the study. Section 3 discusses the "
          "results for each hypothesis, the amount of data each approach needs, and the limitations. Sections 4 "
          "and 5 give the conclusions and recommendations. The appendices hold the data details, complete "
          "results, the pilot study, the training settings and the software.")
    doc.h2("1.4\tThesis")
    doc.p("A generic model that includes extra speakers is the safer choice when a voice has 30 minutes of "
          "recordings or less: at 10 minutes it stayed within one point of the real recordings’ word error "
          "rate for every speaker, while specialized models lost intelligibility for all three speakers and "
          "collapsed for one. From 30 minutes upward, specialized models are competitive and sound most like "
          "their speakers.")


def methods(doc, d):
    doc.h1("2\tMethods and Materials")
    doc.h2("2.1\tData")
    doc.p("All speech came from Hi-Fi TTS (Bakhturina et al., 2021), a public corpus of English audiobook "
          "recordings with 17 hours or more for each of ten speakers, released under the CC BY 4.0 licence; "
          "common multi-speaker corpora give each speaker under 30 minutes, too little for a two-hour level. "
          "Three speakers with clean recordings were chosen as targets: A (female), B and C (both male). The "
          "other seven formed a fixed pool of extra speakers (Table A1, Appendix A).")
    doc.p("Each clip was resampled from 44.1 to 22.05 kHz to match the vocoder, trimmed of leading and trailing "
          "silence and normalized to a loudness of −23 LUFS. Clips shorter than 1 s or longer than 15 s were "
          "discarded, as was any clip whose transcript from the Whisper speech recognizer (Radford et al., 2023) "
          "differed from its text by more than 5% of characters, which removed 0.6 to 2.4% of each speaker’s "
          "clips. Text was converted to phonemes with the espeak-ng phonemizer.")
    doc.p("For each target, 50 development (dev) sentences, used only to choose checkpoints, and 100 test "
          "sentences, used only for results, were set aside first and never trained on. Training subsets of 10, "
          "30, 60 and 120 minutes were then drawn with a fixed random seed so that each subset contains the next "
          "smaller one; each is within 0.3% of its nominal length (Table A2). A second, independent 10-minute "
          "subset per target shows how much the choice of clips matters at the smallest level. Each pool speaker "
          "contributed a fixed two hours at every level. Automatic checks confirmed the nesting, the durations, "
          "and that no dev or test sentence appeared in any training set.")
    doc.h2("2.2\tExperimental design")
    doc.p("Three training arms were crossed with the four data levels (Figure 1, Table 1). The specialized arm "
          "(S) trained one model per target; the generic arm G3 trained one model on the three targets together; "
          "and G+ added the seven pool speakers. Between levels only the targets’ data changed. Comparing S "
          "with the generic arms tests H1 and H3; comparing G3 with G+ separates the effect of more speakers "
          "from that of more target data (H2). Each configuration was trained with two seeds (40 runs), and the "
          "10-minute configurations were repeated on the second subset, for 50 runs in all.")
    doc.figure(FIGS / "fig1_design.png", 1, "The three training arms",
               note="Each outer box is one trained model and the rows inside it are its training data. Only the "
                    "target speakers’ data changes between levels.", width_in=6.3)
    doc.table(1, "The three training arms",
              [["Arm", "Training data of each model", "Speaker conditioning", "Models per level", "Runs"]],
              [["S (specialized)", "One target at the level", "None", "3", "30"],
               ["G3 (generic, targets only)", "Targets A, B and C, each at the level", "Learned speaker embedding", "1", "10"],
               ["G+ (generic + pool)", "A, B and C at the level, plus 7 pool speakers × 2 h", "Learned speaker embedding", "1", "10"]],
              [2200, 3200, 1960, 1000, 1000], align=["left", "left", "left", "center", "center"],
              note="Runs: 4 levels × 2 seeds, plus the second 10-minute subset × 2 seeds, per model.")
    doc.h2("2.3\tModel and training")
    doc.p("The acoustic model was Matcha-TTS (Mehta et al., 2024), a non-autoregressive model of about 18 "
          "million parameters: its encoder predicts how long each phoneme lasts, and its decoder generates the "
          "whole spectrogram at once by conditional flow matching, integrating a learned flow from random noise. "
          "It learns its own alignment between text and audio with monotonic alignment search (Kim et al., 2020), "
          "so no external aligner is needed. All models shared one pretrained universal HiFi-GAN vocoder (Kong et "
          "al., 2020), kept frozen; it is the only pretrained component.")
    doc.p("Every run used the same recipe: 150,000 training steps of 32 clips, the Adam optimizer at a learning "
          "rate of 10^{−4}, and mixed-precision arithmetic. The generic arms drew speaker-balanced batches, "
          "so that a 10-minute target was not outweighed by the 14-hour pool. The step budget was fixed by a "
          "pilot study: dev WER stopped improving by 70,000 steps, but the similarity of G+ kept rising until "
          "about 150,000 (Appendix C). A checkpoint (a saved copy of the model) was kept every 10,000 steps, and "
          "the one with the lowest dev WER was selected, so that small-data models that overfit early are not "
          "judged on a worse final state. It then synthesized the 100 test sentences with fixed settings "
          "(Table D1, Appendix D).")
    doc.p("Training ran on one rented cloud machine with two NVIDIA RTX 4090 graphics processing units (GPUs), "
          "four runs at a time, for about five days. Data preparation, evaluation and analysis ran on an Apple "
          "M4 Pro laptop (software in Appendix E).")
    doc.h2("2.4\tEvaluation")
    doc.p("Each test clip was scored on the metrics in Table 2. Word error rate (WER) is the share of words that "
          "a speech recognizer gets wrong when transcribing the clip. The primary recognizer, HuBERT-large (Hsu et "
          "al., 2021), has no language model and so cannot guess unclear words from context; Whisper served as a "
          "check. Speaker similarity (SIM) is the cosine similarity between speaker embeddings of the clip and of "
          "the target’s real dev recordings, computed with WavLM-large (Chen et al., 2022) as in the Seed-TTS "
          "protocol (Anastassiou et al., 2024). UTMOS (Saeki et al., 2022) predicts the mean opinion score, from "
          "1 to 5, that listeners would give for naturalness.")
    doc.table(2, "Evaluation metrics",
              [["Metric", "Measures", "Computed with", "Better"]],
              [["WER", "Intelligibility", "HuBERT-large speech recognizer; Whisper large-v3 as a check; text "
                                          "normalized, scored with jiwer", "Lower"],
               ["SIM", "Speaker similarity", "Mean cosine similarity of WavLM-large speaker embeddings with the "
                                             "target’s 50 dev recordings; ECAPA-TDNN (Desplanques et al., 2020) as a check", "Higher"],
               ["UTMOS", "Predicted naturalness", "UTMOS22 strong learner (predicted mean opinion score, 1–5)",
                "Higher"],
               ["MCD, log-F0 RMSE", "Spectral and pitch distance from the recording",
                "ESPnet scripts (Hayashi et al., 2020), aligned by dynamic time warping", "Lower"]],
              [1500, 2000, 4860, 1000], align=["left", "left", "left", "center"])
    doc.p("Every score is read against reference points (Table 3): the real recordings; their copies through "
          "the vocoder alone, the best a model in this setup can be expected to reach; other speakers’ "
          "recordings, the floor for similarity; and ten untrained models with random weights, which show where "
          "a model that learned nothing scores.")
    r, v = d.refs, d.vocoder
    rows = [["Real recordings"] + [num("wer", r.loc[t, "real_wer"]) for t in A.TARGETS]
            + [num("sim", r.loc[t, "sim_ceiling"]) for t in A.TARGETS] + [num("utmos", r.loc[t, "real_utmos"]) for t in A.TARGETS],
            ["Vocoder copies"] + [num("wer", v.loc[t, "wer_hubert"]) for t in A.TARGETS]
            + [num("sim", v.loc[t, "sim_wavlm"]) for t in A.TARGETS] + [num("utmos", v.loc[t, "utmos"]) for t in A.TARGETS],
            ["Other speakers"] + ["–"] * 3 + [num("sim", r.loc[t, "sim_other_speakers"]) for t in A.TARGETS] + ["–"] * 3,
            ["Untrained models"] + ["100%" if r.loc[t, "untrained_wer"] > 0.995 else num("wer", r.loc[t, "untrained_wer"]) for t in A.TARGETS]
            + [num("sim", r.loc[t, "sim_untrained_mean"]) for t in A.TARGETS] + [num("utmos", r.loc[t, "untrained_utmos"]) for t in A.TARGETS]]
    doc.table(3, "Reference scores on the 100 test sentences of each target",
              [["Reference", ("WER, HuBERT", 3), ("SIM, WavLM", 3), ("UTMOS", 3)],
               [""] + A.TARGETS * 3],
              rows, [1620] + [860] * 9,
              note="Other speakers: real recordings of the other nine speakers compared with the target. Untrained "
                   "models: mean of six random-weight models per target.")
    doc.h2("2.5\tAnalysis")
    doc.p("Two derived metrics put the targets on a common scale. *Excess WER* is a model’s WER minus that of "
          "the real recordings of the same sentences. *Normalized SIM* is (SIM − floor) / (ceiling − "
          "floor), where the ceiling is the target’s own recordings and the floor is other speakers’, so "
          "that 1 means as similar as the speaker’s own recordings and 0 means no more similar than a "
          "stranger. A run was marked as non-converged if its best dev WER exceeded 50% or its test scores fell "
          "to the untrained level; such runs were kept in every analysis.")
    doc.p("The rate of degradation was summarized as the *loss per halving*, the slope of a metric against "
          "log_{2} of the minutes. H1 was tested with a linear mixed-effects model fitted to every test clip with "
          "statsmodels (Seabold and Perktold, 2010):")
    doc.p("metric ~ arm × log2(minutes) + (1|speaker) + (1|sentence) + (1|model:target)", style="Formula",
          count=False)
    doc.p("The arm-by-minutes interaction measures how much faster one arm degrades than another. The random "
          "effect per trained model accounts for the 100 clips of one model sharing its training seed, which "
          "widens the intervals honestly. Differences between arms at each level carry 95% confidence intervals "
          "(CIs) from 2,000 paired bootstrap resamples of the test sentences (Efron and Tibshirani, 1993).")


def discussion(doc, d):
    doc.h1("3\tDiscussion")
    doc.h2("3.1\tValidity of the measurements")
    doc.p("The reference points behave as a working measurement setup should (Table 3). Real recordings scored "
          "0.7 to 1.6% WER and their vocoder copies 0.9 to 1.8%; each target’s own recordings had a SIM of "
          "0.55 to 0.72, against 0.07 to 0.08 for other speakers; and untrained models scored 100% WER, a SIM "
          "below the other-speaker floor and a UTMOS of about 1.35. All 50 runs finished and 48 converged. Both "
          "exceptions were specialized models of speaker C at 10 minutes with seed 2, one on each 10-minute "
          "subset (dev WER 93% and 95%).")
    doc.h2("3.2\tRate of degradation (H1)")
    doc.p("Figure 2 shows the three metrics against minutes for each target. At 60 and 120 minutes the arms are "
          "almost indistinguishable on WER, within about one point of the real recordings. As data shrinks, the "
          "specialized models lose ground first and fastest: at 10 minutes their test WER was 3.3%, 4.9% and "
          "55.4% for speakers A, B and C (Table B1), or 1.9, 3.3 and 54.7 points above the real recordings "
          "(Table 3). G3 was 0.6, 0.7 and 2.0 points above them; G+ was 0.4 below for A and 0.4 and 1.0 above "
          "for B and C. "
          "G+ hardly changed over the whole range, losing 0.07 WER points per halving against 6.0 for S "
          "(Figure 3).")
    doc.p("Table 4 gives the test of H1. Specialized models lost 5.6 more WER points per halving than G+ and 5.3 "
          "more than G3, and both intervals exclude zero with variation between training runs modelled. The size "
          "of the effect comes mostly from the collapse of speaker C, but its direction does not: without the two "
          "non-converged runs S still lost 1.5 points more than G+ per halving, and the slopes favour the generic "
          "arms for all three speakers (Figure 3). Naturalness agrees: S lost 0.23 more UTMOS per halving than G+.")
    m = lambda metric, fit, term: d.mixed_term(metric, fit, term)  # noqa: E731
    rows = []
    for metric, label in [("excess_wer", "Excess WER (points)"), ("sim_norm", "Normalized SIM"), ("utmos", "UTMOS")]:
        a, b, c = m(metric, "seed", "H1: S minus G3"), m(metric, "seed", "H1: S minus G+"), m(metric, "converged", "H1: S minus G+")
        rows.append([label] + [ci(metric, x.estimate, x.lo, x.hi) for x in (a, b, c)])
    doc.table(4, "Test of H1: additional loss per halving of data in the specialized arm",
              [["Metric", "S against G3", "S against G+", "S against G+, without the two non-converged runs"]],
              rows, [2160, 2300, 2300, 2600],
              note="Mixed-model estimate of how much more S loses per halving than the generic arm (positive "
                   "supports H1), with 95% CIs; the model includes a random effect per trained model. Appendix B, "
                   "Table B3 gives every fit.")
    doc.figure(FIGS / "fig2_metric_vs_minutes.png", 2, "Test WER, SIM and UTMOS against minutes of data per target",
               note="Lines: mean of two seeds with 95% CIs over sentences; small marks: single runs. Less data is "
                    "further right. WER is on a logarithmic scale so that the real recordings (about 1%) and the "
                    "untrained models (100%) both fit.")
    doc.figure(FIGS / "fig3_slopes.png", 3, "Loss per halving of data for every arm and target",
               note="Slope of each metric against log2(minutes), signed so that positive means the metric gets "
                    "worse as data is halved; 95% CIs over sentences.")
    doc.p("Similarity tells a more nuanced story (Figure 4). From 30 to 120 minutes the specialized models were "
          "the most similar to their speakers; at 120 minutes G+ was 0.073 normalized SIM below S. Only at 10 "
          "minutes did the generic arms pull ahead, and that lead comes mostly from speaker C: for speakers A and "
          "B, G3 was still slightly less similar than S. The faster loss of similarity in S is therefore clear "
          "against G+ (0.053 per halving, CI 0.026 to 0.080) but depends on the two collapsed runs against G3. A "
          "plausible mechanism is that a generic model learns pronunciation from every speaker’s data, so "
          "shrinking one speaker’s share costs mainly that speaker’s identity, whereas a specialized "
          "model must learn both from the same few minutes.")
    doc.figure(FIGS / "fig4_gap.png", 4, "Advantage of the generic arms over the specialized arm at each level",
               note="All targets pooled; mean of two seeds with paired 95% CIs over sentences. Positive means the "
                    "generic arm is better (lower WER, higher SIM or UTMOS).")
    doc.h2("3.3\tEffect of extra speakers (H2)")
    doc.p("Table 5 compares G+ with G3. At 10 minutes the seven extra speakers made the model more intelligible "
          "by 0.8 WER points and more natural by 0.36 UTMOS, and both gains recurred on the second 10-minute "
          "subset. Their effect on similarity was not robust: positive on the first subset and negative on the "
          "second. At 30 minutes only the naturalness gain remained, and at 120 minutes G3 was ahead on "
          "similarity and naturalness. The arms did more than converge: extra speakers helped while target data "
          "was scarce and diluted the targets’ identity once it was plentiful.")
    rows = []
    for metric, label in [("excess_wer", "Excess WER (points)"), ("sim_norm", "Normalized SIM"), ("utmos", "UTMOS")]:
        cells = []
        for at in ["10", "10b", "30", "60", "120"]:
            g = d.gap("G+", "G3", at, metric)
            cells.append(ci(metric, g.advantage, g.lo, g.hi, sep="\n"))
        rows.append([label] + cells)
    doc.table(5, "Advantage of G+ over G3 at each level (test of H2)",
              [["Metric", "10 min", "10 min, second subset", "30 min", "60 min", "120 min"]],
              rows, [1660, 1540, 1540, 1540, 1540, 1540],
              note="G+ minus G3, all targets pooled, mean of two seeds, paired 95% CIs over sentences; positive "
                   "means G+ is better (lower WER, higher SIM or UTMOS).")
    doc.p("Part of the reversal is probably due to the fixed step budget rather than the extra speakers "
          "themselves. At 120 minutes G+ trains on about 20 hours of audio and had seen each target clip only "
          "about 150 times by its selected checkpoint, against about 590 times for G3 and 1,400 for S (Table D2). "
          "Even its best checkpoint by dev similarity was less similar at 120 minutes than at 10 (0.611 against "
          "0.623), which points to a less finished model rather than an overfitted one.")
    doc.h2("3.4\tBreakdown of specialized models (H3)")
    doc.p("Figure 5 shows every 10-minute run. Two of the four specialized models of speaker C broke down, with "
          "96.0% and 99.5% test WER: they babbled in roughly the right voice, scoring well above the untrained "
          "models on SIM and UTMOS while remaining unintelligible. The two trained on the same data with the "
          "other seed reached 14.7% and 24.6%, so at this level the seed decides whether a specialized model of "
          "speaker C succeeds. From 30 minutes upward every specialized run stayed under 3% WER, which places "
          "speaker C’s breakdown point between 10 and 30 minutes. Speakers A and B never broke down (at most "
          "5.6% at 10 minutes), so their breakdown points, if any, lie below the tested range. No generic run "
          "broke down; at 10 minutes they kept speaker C at 1.1 to 3.9% WER (Table B2).")
    doc.figure(FIGS / "fig5_spread_10min.png", 5, "Every 10-minute run: each seed and each 10-minute subset",
               note="95% CIs over sentences. Crosses mark the two runs that did not converge.")
    doc.p("Speaker C differs from A and B in ways that plausibly explain this. Its clips are longer (4.1 s on "
          "average, against 2.7 to 3.0 s), so 10 minutes holds only 145 clips against 204 to 220, and its "
          "recordings have the lowest similarity to each other (0.55), suggesting a more variable voice.")
    doc.h2("3.5\tData efficiency")
    doc.p("Table 6 restates the results as the data each arm needs to reach a quality bar. To come within one "
          "WER point of the real recordings, S needed about 29 minutes per speaker against 12 for G3 and 10 or "
          "less for G+: 2.5 times and at least 2.9 times as much. At the strictest similarity bar the order "
          "reverses, because the generic arms level off below their speakers’ own similarity (Table B4).")
    rows = []
    for metric, bar in [("excess_wer", 0.005), ("excess_wer", 0.01), ("sim_norm", 0.90), ("sim_norm", 0.95)]:
        e = d.eff[(d.eff["metric"] == metric) & np.isclose(d.eff["bar"], bar) & (d.eff["target"] == "all")].iloc[0]
        label = A.bar_label(metric, bar).replace("excess WER", "Excess WER").replace("normalized SIM", "Normalized SIM")
        rows.append([label, A.fmt_min(e["S_min"]), A.fmt_min(e["G3_min"]), A.fmt_min(e["G+_min"]),
                     A.fmt_ratio(e["S_min"], e["G3_min"]), A.fmt_ratio(e["S_min"], e["G+_min"])])
    doc.table(6, "Minutes per target needed to reach a quality bar",
              [["Quality bar", "S", "G3", "G+", "S ÷ G3", "S ÷ G+"]],
              rows, [2760, 1100, 1100, 1100, 1600, 1700],
              note="All targets pooled, mean of two seeds, read off each arm’s curve by interpolation on "
                   "log2(minutes). “≤10”: already reached at the smallest level; “>120”: "
                   "not reached in the tested range.")
    doc.h2("3.6\tLimitations")
    doc.p("The results rest on three target speakers and two seeds, so differences between speakers are poorly "
          "estimated and the size of the H1 effect depends on one speaker. One architecture and one frozen "
          "vocoder were used, and the vocoder caps every model’s quality. Naturalness was predicted by UTMOS "
          "rather than judged by listeners. Every arm received the same number of steps, so specialized models "
          "saw their data 3 to 10 times as often, which favours S at large data and may understate G+ at 120 "
          "minutes. No level below 10 minutes and no pretrain-and-fine-tune arm was run.")


def conclusions(doc):
    doc.h1("4\tConclusions")
    doc.bullets([
        "Under data scarcity, a generic multi-speaker TTS model loses intelligibility more slowly than specialized "
        "per-speaker models. Specialized models lost 5.6 more WER points per halving of data than the generic "
        "model with extra speakers (95% CI 1.2 to 10.1), and the direction held for all three speakers.",
        "The generic advantage is concentrated at the smallest data level. From 30 to 120 minutes per speaker all "
        "three approaches were within about one WER point of the real recordings, and specialized models were the "
        "most similar to their speakers.",
        "Extra speakers help when target data is scarce, but only partly as H2 predicted. At 10 minutes the model "
        "with seven extra speakers was more intelligible (0.8 WER points) and more natural (0.36 UTMOS) than the "
        "model of the three targets alone on both 10-minute subsets, but not reliably more similar; at 120 minutes "
        "the model without extra speakers was more similar and more natural.",
        "Specialized models can break down at 10 minutes. Two of four specialized models of one speaker of three "
        "were unintelligible, depending on the random seed, which places that speaker’s breakdown point between "
        "10 and 30 minutes. No generic model broke down.",
        "Specialized models need about 2.5 to 3 times as much data per speaker as generic models to come within one "
        "point of the real recordings’ WER (about 29 minutes against 12 or fewer).",
        "Training randomness is a major source of variation with little data. Changing the seed moved similarity "
        "and naturalness more than the choice of test sentences did, and decided between success and failure for "
        "one speaker at 10 minutes.",
        "Under a fixed training budget, the generic models level off below their speakers’ own similarity; the "
        "model with extra speakers did not reach the strictest similarity bar within 120 minutes per speaker."],
        num=2)


def recommendations(doc):
    doc.h1("5\tRecommendations")
    doc.bullets([
        "When a new voice has 30 minutes of recordings or less and no suitable pretrained model exists, train one "
        "generic model that includes additional speakers with ample data, rather than a specialized model for "
        "each voice (Conclusions 1, 3 and 5).",
        "When an hour or more per speaker is available and similarity to the speaker matters most, train "
        "specialized models or a generic model of the target speakers only (Conclusions 2 and 3).",
        "Train any model with little data with at least two seeds, select checkpoints on held-out sentences, and "
        "reject runs whose development WER exceeds 50% before use (Conclusions 4 and 6).",
        "When adding extra speakers, scale the training budget with the total amount of audio, and repeat the "
        "120-minute comparison with a longer budget before concluding that extra speakers dilute speaker identity "
        "(Conclusion 7).",
        "Before applying these results more widely, extend the study with more target speakers and seeds, a level "
        "below 10 minutes, a pretrain-and-fine-tune arm, a listening test and a second language (Conclusions 4 "
        "and 6)."],
        num=3)


REFERENCES = [
    "Anastassiou, P., Chen, J., Chen, J., Chen, Y., Chen, Z., Chen, Z. et al. “Seed-TTS: A family of "
    "high-quality versatile speech generation models”, *arXiv preprint* arXiv:2406.02430, 2024.",
    "Bakhturina, E., Lavrukhin, V., Ginsburg, B. and Zhang, Y. “Hi-Fi multi-speaker English TTS dataset”, "
    "*Proceedings of Interspeech 2021*, Brno, Czechia, pp. 2776–2780, 2021. doi:10.21437/Interspeech.2021-1599.",
    "Chen, S., Wang, C., Chen, Z., Wu, Y., Liu, S., Chen, Z. et al. “WavLM: Large-scale self-supervised "
    "pre-training for full stack speech processing”, *IEEE Journal of Selected Topics in Signal Processing*, "
    "Vol. 16 No. 6, pp. 1505–1518, 2022. doi:10.1109/JSTSP.2022.3188113.",
    "Desplanques, B., Thienpondt, J. and Demuynck, K. “ECAPA-TDNN: Emphasized channel attention, propagation "
    "and aggregation in TDNN based speaker verification”, *Proceedings of Interspeech 2020*, Shanghai, China, "
    "pp. 3830–3834, 2020. doi:10.21437/Interspeech.2020-2650.",
    "Efron, B. and Tibshirani, R. J. *An Introduction to the Bootstrap*, Monographs on Statistics and Applied "
    "Probability 57, 1993, Chapman & Hall, New York, ISBN 978-0-412-04231-7.",
    "Gibiansky, A., Arik, S., Diamos, G., Miller, J., Peng, K., Ping, W., Raiman, J. and Zhou, Y. “Deep Voice 2: "
    "Multi-speaker neural text-to-speech”, *Advances in Neural Information Processing Systems 30 (NIPS 2017)*, "
    "pp. 2962–2970, 2017.",
    "Hayashi, T., Yamamoto, R., Inoue, K., Yoshimura, T., Watanabe, S., Toda, T. et al. “ESPnet-TTS: "
    "Unified, reproducible, and integratable open source end-to-end text-to-speech toolkit”, *Proceedings of "
    "the IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP 2020)*, Barcelona, "
    "Spain, pp. 7654–7658, 2020. doi:10.1109/ICASSP40776.2020.9053512.",
    "Hsu, W.-N., Bolte, B., Tsai, Y.-H. H., Lakhotia, K., Salakhutdinov, R. and Mohamed, A. “HuBERT: "
    "Self-supervised speech representation learning by masked prediction of hidden units”, *IEEE/ACM "
    "Transactions on Audio, Speech, and Language Processing*, Vol. 29, pp. 3451–3460, 2021. "
    "doi:10.1109/TASLP.2021.3122291.",
    "Jia, Y., Zhang, Y., Weiss, R. J., Wang, Q., Shen, J., Ren, F. et al. “Transfer learning from speaker "
    "verification to multispeaker text-to-speech synthesis”, *Advances in Neural Information Processing "
    "Systems 31 (NeurIPS 2018)*, pp. 4480–4490, 2018.",
    "Kim, J., Kim, S., Kong, J. and Yoon, S. “Glow-TTS: A generative flow for text-to-speech via monotonic "
    "alignment search”, *Advances in Neural Information Processing Systems 33 (NeurIPS 2020)*, "
    "pp. 8067–8077, 2020.",
    "Kong, J., Kim, J. and Bae, J. “HiFi-GAN: Generative adversarial networks for efficient and high fidelity "
    "speech synthesis”, *Advances in Neural Information Processing Systems 33 (NeurIPS 2020)*, "
    "pp. 17022–17033, 2020.",
    "Latorre, J., Lachowicz, J., Lorenzo-Trueba, J., Merritt, T., Drugman, T., Ronanki, S. and Klimkov, V. "
    "“Effect of data reduction on sequence-to-sequence neural TTS”, *Proceedings of the IEEE International "
    "Conference on Acoustics, Speech and Signal Processing (ICASSP 2019)*, Brighton, United Kingdom, "
    "pp. 7075–7079, 2019. doi:10.1109/ICASSP.2019.8682168.",
    "Mehta, S., Tu, R., Beskow, J., Székely, É. and Henter, G. E. “Matcha-TTS: A fast TTS "
    "architecture with conditional flow matching”, *Proceedings of the IEEE International Conference on "
    "Acoustics, Speech and Signal Processing (ICASSP 2024)*, Seoul, Korea, pp. 11341–11345, 2024. "
    "doi:10.1109/ICASSP48485.2024.10448291.",
    "Radford, A., Kim, J. W., Xu, T., Brockman, G., McLeavey, C. and Sutskever, I. “Robust speech "
    "recognition via large-scale weak supervision”, *Proceedings of the 40th International Conference on "
    "Machine Learning*, PMLR Vol. 202, Honolulu, USA, pp. 28492–28518, 2023.",
    "Saeki, T., Xin, D., Nakata, W., Koriyama, T., Takamichi, S. and Saruwatari, H. “UTMOS: UTokyo-SaruLab "
    "system for VoiceMOS Challenge 2022”, *Proceedings of Interspeech 2022*, Incheon, Korea, "
    "pp. 4521–4525, 2022. doi:10.21437/Interspeech.2022-439.",
    "Seabold, S. and Perktold, J. “Statsmodels: Econometric and statistical modeling with Python”, "
    "*Proceedings of the 9th Python in Science Conference (SciPy 2010)*, Austin, USA, pp. 92–96, 2010. "
    "doi:10.25080/Majora-92bf1922-011.",
    "Shen, J., Pang, R., Weiss, R. J., Schuster, M., Jaitly, N., Yang, Z. et al. “Natural TTS synthesis by "
    "conditioning WaveNet on mel spectrogram predictions”, *Proceedings of the IEEE International Conference "
    "on Acoustics, Speech and Signal Processing (ICASSP 2018)*, Calgary, Canada, pp. 4779–4783, 2018. "
    "doi:10.1109/ICASSP.2018.8461368.",
]

BIBLIOGRAPHY = [
    "Arik, S., Chen, J., Peng, K., Ping, W. and Zhou, Y. “Neural voice cloning with a few samples”, "
    "*Advances in Neural Information Processing Systems 31 (NeurIPS 2018)*, pp. 10019–10029, 2018.",
    "Bates, D., Mächler, M., Bolker, B. and Walker, S. “Fitting linear mixed-effects models using "
    "lme4”, *Journal of Statistical Software*, Vol. 67 No. 1, pp. 1–48, 2015. doi:10.18637/jss.v067.i01.",
    "Huang, W.-C., Cooper, E., Tsao, Y., Wang, H.-M., Toda, T. and Yamagishi, J. “The VoiceMOS Challenge "
    "2022”, *Proceedings of Interspeech 2022*, Incheon, Korea, pp. 4536–4540, 2022. "
    "doi:10.21437/Interspeech.2022-970.",
    "Kubichek, R. F. “Mel-cepstral distance measure for objective speech quality assessment”, *Proceedings "
    "of the IEEE Pacific Rim Conference on Communications, Computers and Signal Processing*, Victoria, Canada, "
    "Vol. 1, pp. 125–128, 1993. doi:10.1109/PACRIM.1993.407206.",
    "Lipman, Y., Chen, R. T. Q., Ben-Hamu, H., Nickel, M. and Le, M. “Flow matching for generative "
    "modeling”, *International Conference on Learning Representations (ICLR 2023)*, Kigali, Rwanda, 2023.",
    "Ren, Y., Hu, C., Tan, X., Qin, T., Zhao, S., Zhao, Z. and Liu, T.-Y. “FastSpeech 2: Fast and "
    "high-quality end-to-end text to speech”, *International Conference on Learning Representations "
    "(ICLR 2021)*, 2021.",
    "Yamagishi, J., Veaux, C. and MacDonald, K. “CSTR VCTK Corpus: English multi-speaker corpus for CSTR "
    "voice cloning toolkit (version 0.92)”, University of Edinburgh, Centre for Speech Technology Research, "
    "Edinburgh, 2019. doi:10.7488/ds/2645.",
    "Zen, H., Dang, V., Clark, R., Zhang, Y., Weiss, R. J., Jia, Y., Chen, Z. and Wu, Y. “LibriTTS: A corpus "
    "derived from LibriSpeech for text-to-speech”, *Proceedings of Interspeech 2019*, Graz, Austria, "
    "pp. 1526–1530, 2019. doi:10.21437/Interspeech.2019-2441.",
]


def references(doc):
    doc.h1("References")
    for ref in REFERENCES:
        doc.p(ref, style="Reference")
    doc.h1("Bibliography")
    for ref in BIBLIOGRAPHY:
        doc.p(ref, style="Reference")


def appendices(doc, d):
    # ---- A: data --------------------------------------------------------------------------------
    doc.h1("Appendix A: Data")
    doc.p("Table A1 lists the ten Hi-Fi TTS speakers. “Usable” hours count clips of 1 to 15 s whose text "
          "has no digits or symbols. Table A2 gives the held-out sets and the training subsets of each target; the "
          "subsets are nested (each contains the next smaller one), and each pool speaker contributes a fixed two "
          "hours at every level.")
    speakers = [("Target A", "92", "Female", "Clean", "27.0"), ("Target B", "6097", "Male", "Clean", "29.7"),
                ("Target C", "9017", "Male", "Clean", "55.7"), ("Pool P1", "6670", "Male", "Other", "17.6"),
                ("Pool P2", "6671", "Male", "Other", "23.9"), ("Pool P3", "8051", "Female", "Other", "30.2"),
                ("Pool P4", "9136", "Female", "Other", "24.1"), ("Pool P5", "11614", "Female", "Other", "22.0"),
                ("Pool P6", "11697", "Female", "Other", "26.0"), ("Pool P7", "12787", "Female", "Other", "27.2")]
    doc.table("A1", "Speakers used in the study",
              [["Role", "Hi-Fi TTS reader ID", "Gender", "Recording quality", "Usable hours"]],
              [list(s) for s in speakers], [1960, 1900, 1700, 1900, 1900])
    rows = []
    sets = [("test", "Test sentences"), ("dev", "Dev sentences"), ("train_010min", "Training, 10 min"),
            ("train_030min", "Training, 30 min"), ("train_060min", "Training, 60 min"),
            ("train_120min", "Training, 120 min"), ("train_010min_b", "Training, second 10 min")]
    table = split_table()
    for key, label in sets:
        rows.append([label] + [f"{table[(t, key)][0]:,} ({table[(t, key)][1]:.1f})" for t in A.TARGETS])
    rows.append(["Mean training clip (s), 120 min"] + [f"{table[(t, 'train_120min')][2]:.2f}" for t in A.TARGETS])
    doc.table("A2", "Held-out sets and training subsets of each target: clips (minutes)",
              [["Set", "Target A", "Target B", "Target C"]], rows, [3360, 2000, 2000, 2000],
              note="Every training subset is within 0.3% of its nominal length after silence trimming.")

    # ---- B: complete results --------------------------------------------------------------------
    doc.h1("Appendix B: Complete Results")
    doc.p("Table B1 gives the raw test scores of every arm and level for each target (first 10-minute subset, mean "
          "of two seeds). Table B2 gives the test WER of every run at 10 and 30 minutes, the basis of the "
          "breakdown points. Table B3 gives every fit of the mixed model: the planned model, the model with a "
          "random effect per trained model used in the discussion, that model with the second 10-minute subset "
          "added, and that model without the two non-converged runs. Table B4 gives the normalized similarity of "
          "every arm and level, for each target and for all three together.")
    rows = []
    for arm in A.ARMS:
        rows.append(("group", {"S": "S (specialized)", "G3": "G3 (generic, targets only)", "G+": "G+ (generic + pool)"}[arm]))
        for lv in A.LEVELS_DOWN:
            cells = [f"{lv} min"]
            for metric in ("wer", "sim", "utmos"):
                cells += [num(metric, d.cond_value(arm, lv, t, metric).estimate) for t in A.TARGETS]
            rows.append(cells)
    doc.table("B1", "Test scores per arm, level and target",
              [["Level", ("WER, HuBERT", 3), ("SIM, WavLM", 3), ("UTMOS", 3)], [""] + A.TARGETS * 3],
              rows, [1080] + [920] * 9,
              note="Mean of two seeds, first 10-minute subset. Reference scores are in Table 3.")
    rows = []
    r = d.runs
    for t in A.TARGETS:
        for arm in A.ARMS:
            cells = [f"{t}", arm]
            for lv, subset, seed in [(10, "a", 1), (10, "a", 2), (10, "b", 1), (10, "b", 2), (30, "a", 1), (30, "a", 2)]:
                x = r.query("arm == @arm and target == @t and level == @lv and subset == @subset and seed == @seed").iloc[0]
                cells.append(num("wer", x.wer) + (" †" if x.non_converged else ""))
            rows.append(cells)
    doc.table("B2", "Test WER of every run at 10 and 30 minutes",
              [["Target", "Arm", ("10 min, first subset", 2), ("10 min, second subset", 2), ("30 min", 2)],
               ["", "", "Seed 1", "Seed 2", "Seed 1", "Seed 2", "Seed 1", "Seed 2"]],
              rows, [1000, 800, 1260, 1260, 1260, 1260, 1260, 1260],
              note="† Did not converge (best dev WER above 50%). A run breaks down when its test WER exceeds 50%.")
    rows = []
    fits = [("planned", "Planned model"), ("seed", "+ random effect per model"), ("subset", "+ second 10-min subset"),
            ("converged", "Without non-converged runs")]
    for metric, label in [("excess_wer", "Excess WER (points)"), ("sim_norm", "Normalized SIM"), ("utmos", "UTMOS")]:
        rows.append(("group", label))
        for fit, flabel in fits:
            cells = [flabel]
            for term in ("H1: S minus G3", "H1: S minus G+", "H2: G3 minus G+"):
                x = d.mixed_term(metric, fit, term)
                cells.append(ci(metric, x.estimate, x.lo, x.hi, sep="\n"))
            cells.append(f"{int(d.mixed_term(metric, fit, 'H1: S minus G3').runs)}")
            rows.append(cells)
    doc.table("B3", "Mixed-model estimates of the additional loss per halving",
              [["Fit", "S more than G3", "S more than G+", "G3 more than G+", "Runs"]],
              rows, [2460, 2000, 2000, 2000, 900], new_page=True,
              note="How much more the first arm loses per halving of data than the second, with 95% CIs. Positive "
                   "values support H1 (first two columns) and H2 (third column).")
    rows = []
    for arm in A.ARMS:
        rows.append(("group", {"S": "S (specialized)", "G3": "G3 (generic, targets only)", "G+": "G+ (generic + pool)"}[arm]))
        for t in A.TARGETS + ["all"]:
            cells = ["All three" if t == "all" else f"Speaker {t}"]
            cells += [num("sim_norm", d.cond_value(arm, lv, t, "sim_norm").estimate) for lv in A.LEVELS_DOWN]
            rows.append(cells)
    doc.table("B4", "Normalized SIM per arm, level and target",
              [["Target"] + [f"{lv} min" for lv in A.LEVELS_DOWN]],
              rows, [1760, 1900, 1900, 1900, 1900], new_page=True,
              note="Mean of two seeds, first 10-minute subset. 1 means as similar as the speaker’s own recordings "
                   "are to each other; 0 means no more similar than another speaker. Values slightly above 1 are "
                   "within measurement noise. Table 6 reads its similarity bars off these values.")

    # ---- C: pilot ----------------------------------------------------------------------------------
    doc.h1("Appendix C: Pilot Study and Step Budget")
    doc.p("Before the main grid, a specialized model of speaker A (S-A) and a G+ model, both at 10 minutes, were "
          "trained for 200,000 steps to check that alignment learning works with little data and to fix the step "
          "budget. Both learned to align and were intelligible after 10,000 steps (Figure C1). A curve was taken "
          "to have flattened at the first checkpoint whose three-checkpoint moving average came within 0.5 WER "
          "points, or 0.01 SIM, of its best (Table C1). The budget was set to the larger of 1.5 times the latest "
          "WER plateau (1.5 × 70,000 = 105,000) and the latest SIM plateau (150,000), so that the multi-speaker "
          "arms were not stopped while their similarity was still improving. G+ gained at most 0.009 SIM between "
          "150,000 and 200,000 steps.")
    doc.figure(FIGS / "figc1_pilot_dev.png", "C1", "Pilot study: dev WER and SIM at every checkpoint",
               note="Dev WER and SIM per target over 200,000 steps; rings mark the checkpoint each run selected.")
    doc.table("C1", "Pilot study: step at which each dev curve flattened",
              [["Run", "Target", "WER flat from", "Best smoothed WER", "SIM flat from", "Best smoothed SIM"]],
              [["S-A", "A", "50k", "2.74%", "40k", "0.665"],
               ["G+", "A", "110k", "1.27%", "130k", "0.687"],
               ["G+", "B", "110k", "2.52%", "150k", "0.681"],
               ["G+", "C", "90k", "1.03%", "130k", "0.524"],
               ["G+", "All (pooled)", "70k", "1.82%", "–", "–"]],
              [1200, 1560, 1500, 1700, 1500, 1900],
              note="From reports/5_pilot.md. Checkpoint selection pools dev WER over a run’s targets.")

    # ---- D: training settings and compute -----------------------------------------------------------
    doc.h1("Appendix D: Training Settings and Compute")
    doc.p("Table D1 lists the settings shared by every run. Table D2 shows where checkpoint selection landed and "
          "how often each arm saw each target clip by then: every run trains for the same number of steps, so the "
          "less data, the more passes.")
    doc.table("D1", "Training and synthesis settings shared by every run",
              [["Setting", "Value"]],
              [["Acoustic model", "Matcha-TTS (vendored; changes listed in third_party/README.md), about 18 million parameters"],
               ["Speakers per model", "1 (S), 3 (G3) or 10 (G+); learned speaker embedding in G3 and G+"],
               ["Training steps", "150,000 (pilot runs 200,000)"],
               ["Batch size", "32 clips; speaker-balanced batches in G3 and G+"],
               ["Optimizer", "Adam, learning rate 1 × 10⁻⁴ (Matcha-TTS default)"],
               ["Precision", "16-bit mixed precision"],
               ["Checkpoints", "Every 10,000 steps, all kept; validation loss every 2,000 steps"],
               ["Checkpoint selection", "Lowest WER on the 50 dev sentences per target (pooled over a run’s targets), ties broken by SIM"],
               ["Seeds", "1 and 2 for every configuration; 0 for the two pilot runs"],
               ["Synthesis", "10 flow-matching solver steps, temperature 0.667, speaking rate 1.0, fixed noise seed per sentence"],
               ["Vocoder", "Pretrained universal HiFi-GAN, frozen; denoiser strength 0.00025; 22.05 kHz output"],
               ["Hardware", "vast.ai instance with 2 × NVIDIA RTX 4090 (24 GB), four runs at a time; Apple M4 Pro for everything else"],
               ["Speed and time", "About 3.2 to 5.5 steps per second per run with two runs per GPU; about 9 to 13 h per run; 50 runs in about five days"]],
              [2600, 6760], align=["left", "left"])
    rows = []
    main = d.summary[(d.summary["purpose"] == "main") & (d.summary["speaker"] != "all")]
    passes = main.groupby(["arm", "level_min"])["passes"].mean()
    sel = d.selection[d.selection["subset"] == "a"].groupby(["arm", "level"])["selected_step"].mean()
    for arm in A.ARMS:
        rows.append([arm] + [f"{sel.loc[(arm, lv)] / 1000:.0f}k / {passes.loc[(arm, lv)]:,.0f}" for lv in A.LEVELS_DOWN])
    doc.table("D2", "Selected checkpoint and passes over each target clip",
              [["Arm", "120 min", "60 min", "30 min", "10 min"]], rows, [1760, 1900, 1900, 1900, 1900],
              note="Each cell: mean selected step / mean number of times each target clip was seen by that step "
                   "(first subset, two seeds, all targets).")

    # ---- E: software --------------------------------------------------------------------------------
    doc.h1("Appendix E: Software and Reproduction")
    doc.p("The study is one repository of Python scripts that run in order, each writing a report that the next "
          "step reads. Every random choice uses a fixed seed, so rerunning a step gives the same result. The main "
          "packages are Python 3.10, PyTorch 2.8, Lightning 2.6, Hydra 1.3, transformers 4.48, SpeechBrain 1.1, "
          "jiwer 4.0 and statsmodels 0.15. A local demonstration page (scripts/demo_app.py) speaks any typed "
          "text with any model of the study, next to its test scores.")
    doc.table("E1", "Scripts of the study, in the order they run",
              [["Step", "Scripts", "Output"]],
              [["Data", "speaker_stats.py, prepare_data.py, make_splits.py, make_filelists.py, check_data.py",
                "Processed audio, locked dev/test sets, nested subsets, 52 run configurations"],
               ["Evaluation", "evaluate.py, eval_references.py", "Per-clip metrics; real, vocoder and other-speaker references"],
               ["Training", "make_grid.py, run_queue.sh (train, select_checkpoint.py, synthesize.py, evaluate.py, "
                            "export_demo_models.py, collect_results.py)", "Selected checkpoint, test clips and metrics of every run"],
               ["Floor", "untrained_baseline.py", "Scores of ten untrained models"],
               ["Pilot", "pilot_report.py, step_rate.py", "Step budget and timing"],
               ["Analysis", "analyze.py", "Derived metrics, slopes, mixed models, bootstrap intervals, figures"],
               ["Report", "report_figures.py, build_report.py", "This report"]],
              [1300, 4460, 3600], align=["left", "left", "left"],
              note="All scripts are in scripts/; the commands are in the repository’s README.md.")


def split_table():
    """(target, set) -> (clips, minutes, mean clip seconds), from splits/summary.md."""
    out = {}
    for line in (ROOT / "splits" / "summary.md").read_text().splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 7 and cells[0][:1] in "ABC" and cells[0][1:3] == " (":
            out[(cells[0][0], cells[1])] = (int(cells[2]), float(cells[3]), float(cells[6]))
    return out


def build(update_fields):
    d = Data()
    doc = Doc()
    letter(doc)
    doc.end_section(default_footer="rIdFtrEmpty")
    title_page(doc)
    summary(doc)
    doc.p("Table of Contents", style="ContentsTitle")
    doc.field('TOC \\o "1-2" \\h \\z \\u', "Right-click and choose Update Field to build the table of contents.", "TOC1")
    doc.h1("List of Figures")
    doc.field('TOC \\h \\z \\t "Figure Caption,1"', "Right-click and choose Update Field to build this list.", "TOC1")
    doc.h1("List of Tables")
    doc.field('TOC \\h \\z \\t "Table Caption,1"', "Right-click and choose Update Field to build this list.", "TOC1")
    doc.end_section(default_footer="rIdFtrPage", first_footer="rIdFtrEmpty", fmt="lowerRoman", start=1)
    doc.counting = True
    introduction(doc)
    methods(doc, d)
    discussion(doc, d)
    conclusions(doc)
    recommendations(doc)
    doc.counting = False
    references(doc)
    appendices(doc, d)
    return doc


APPLESCRIPT = r'''
on run argv
    set inPath to POSIX file (item 1 of argv)
    set docName to item 2 of argv
    set outDocx to (POSIX file (item 3 of argv)) as text
    set savedName to item 4 of argv
    set outPdf to (POSIX file (item 5 of argv)) as text
    tell application "Microsoft Word"
        open inPath
        set d to document docName
        repeat 2 times
            set tocs to (get tables of contents of d)
            repeat with i from 1 to (count of tocs)
                update (item i of tocs)
            end repeat
        end repeat
        save as d file name outPdf file format format PDF
        save as d file name outDocx file format format document
        close document savedName saving no
    end tell
end run
'''


def render_with_word(docx):
    """Word fills in the table of contents and both lists with page numbers, then saves .docx and .pdf.
    Word is sandboxed: the first time, it may ask to be granted access to the reports/ folder."""
    saved = docx.with_name(docx.stem + "_word.docx")
    for f in (saved, OUT_PDF):
        f.unlink(missing_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".applescript", delete=False) as f:
        f.write(APPLESCRIPT)
        script = f.name
    subprocess.run(["osascript", script, str(docx), docx.name, str(saved), saved.name, str(OUT_PDF)], check=True,
                   timeout=600)
    saved.replace(docx)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--no-word", action="store_true", help="write the .docx only, without Word")
    args = ap.parse_args()
    use_word = not args.no_word and sys.platform == "darwin" and Path("/Applications/Microsoft Word.app").exists()
    for f in ["fig1_design.png", "fig2_metric_vs_minutes.png", "fig3_slopes.png", "fig4_gap.png",
              "fig5_spread_10min.png", "figc1_pilot_dev.png"]:
        if not (FIGS / f).exists():
            sys.exit(f"missing {FIGS / f}: run scripts/report_figures.py first")
    doc = build(update_fields=not use_word)
    write_package(doc, OUT_DOCX, update_fields=not use_word)
    print(f"wrote {OUT_DOCX.relative_to(ROOT)}: body (Introduction to Recommendations) {doc.words:,} words, "
          f"excluding headings, tables, figures, captions and notes")
    print(f"  {len(doc.captions['figure'])} figures, {len(doc.captions['table'])} tables")
    if use_word:
        render_with_word(OUT_DOCX)
        print(f"Word filled in the page numbers: wrote {OUT_DOCX.relative_to(ROOT)} and {OUT_PDF.relative_to(ROOT)}")
    else:
        print("Word not used: the table of contents and lists fill in when the file is first opened in Word")
    return 0


if __name__ == "__main__":
    sys.exit(main())
