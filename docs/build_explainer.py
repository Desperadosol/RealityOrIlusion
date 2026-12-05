"""Build docs/Reality_or_Illusion_explained.pdf: a human-readable explanation of the whole program.

Figures come from docs/make_figures.py (run it first if docs/figures/ is empty).

Usage:
    .venv/bin/python docs/build_explainer.py
"""
from pathlib import Path

from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    Image,
    KeepTogether,
    ListFlowable,
    ListItem,
    PageBreak,
    PageTemplate,
    Paragraph,
    Preformatted,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.platypus.tableofcontents import TableOfContents

DOCS = Path(__file__).resolve().parent
FIG = DOCS / "figures"
OUT = DOCS / "Reality_or_Illusion_explained.pdf"
FONT_DIR = Path("/System/Library/Fonts/Supplemental")
TITLE = "Reality or Illusion: how the PCB change detector works"

ACCENT = colors.HexColor("#1F4E79")
LIGHT = colors.HexColor("#EEF3F8")
CODEBG = colors.HexColor("#F4F4F4")
GRID = colors.HexColor("#B8C4D0")


# ----------------------------------------------------------------------------- fonts and styles

def register_fonts() -> None:
    pdfmetrics.registerFont(TTFont("Body", str(FONT_DIR / "Arial.ttf")))
    pdfmetrics.registerFont(TTFont("Body-Bold", str(FONT_DIR / "Arial Bold.ttf")))
    pdfmetrics.registerFont(TTFont("Body-Italic", str(FONT_DIR / "Arial Italic.ttf")))
    pdfmetrics.registerFont(TTFont("Body-BoldItalic", str(FONT_DIR / "Arial Bold Italic.ttf")))
    pdfmetrics.registerFont(TTFont("Mono", str(FONT_DIR / "Courier New.ttf")))
    pdfmetrics.registerFont(TTFont("Mono-Bold", str(FONT_DIR / "Courier New Bold.ttf")))
    pdfmetrics.registerFontFamily("Body", normal="Body", bold="Body-Bold", italic="Body-Italic",
                                  boldItalic="Body-BoldItalic")
    pdfmetrics.registerFontFamily("Mono", normal="Mono", bold="Mono-Bold", italic="Mono", boldItalic="Mono-Bold")


register_fonts()
S = {
    "title": ParagraphStyle("title", fontName="Body-Bold", fontSize=26, leading=32, textColor=ACCENT,
                            alignment=TA_CENTER, spaceAfter=10),
    "subtitle": ParagraphStyle("subtitle", fontName="Body", fontSize=13, leading=18, alignment=TA_CENTER,
                               textColor=colors.HexColor("#444444")),
    "h1": ParagraphStyle("h1", fontName="Body-Bold", fontSize=18, leading=23, textColor=ACCENT, spaceBefore=6,
                         spaceAfter=8),
    "h2": ParagraphStyle("h2", fontName="Body-Bold", fontSize=13.5, leading=18, textColor=ACCENT, spaceBefore=10,
                         spaceAfter=4),
    "h3": ParagraphStyle("h3", fontName="Body-Bold", fontSize=11, leading=15, spaceBefore=6, spaceAfter=2),
    "body": ParagraphStyle("body", fontName="Body", fontSize=10, leading=14.2, spaceAfter=6),
    "small": ParagraphStyle("small", fontName="Body", fontSize=8.6, leading=11.5),
    "cell": ParagraphStyle("cell", fontName="Body", fontSize=8.8, leading=11.4),
    "cellb": ParagraphStyle("cellb", fontName="Body-Bold", fontSize=8.8, leading=11.4),
    "caption": ParagraphStyle("caption", fontName="Body-Italic", fontSize=8.8, leading=11.5,
                              textColor=colors.HexColor("#333333"), spaceBefore=3, spaceAfter=10),
    "code": ParagraphStyle("code", fontName="Mono", fontSize=8.6, leading=11.2),
    "toc1": ParagraphStyle("toc1", fontName="Body-Bold", fontSize=10.5, leading=15, leftIndent=0),
    "toc2": ParagraphStyle("toc2", fontName="Body", fontSize=9.5, leading=13, leftIndent=16),
}


def c(text: str) -> str:
    """Inline code."""
    return f'<font name="Mono" color="#8B1A1A">{text}</font>'


# ----------------------------------------------------------------------------- flowable helpers

class Heading(Paragraph):
    def __init__(self, text: str, level: int):
        super().__init__(text, S["h1"] if level == 0 else S["h2"])
        self.toc_level = level
        self.toc_text = text


def h1(text: str) -> list:
    return [PageBreak(), Heading(text, 0)]


def h2(text: str) -> Heading:
    return Heading(text, 1)


def h3(text: str) -> Paragraph:
    return Paragraph(text, S["h3"])


def p(text: str) -> Paragraph:
    return Paragraph(text, S["body"])


def bullets(items: list[str], style: str = "body") -> ListFlowable:
    return ListFlowable([ListItem(Paragraph(t, S[style]), leftIndent=12, value="•") for t in items],
                        bulletType="bullet", start="•", leftIndent=14, bulletFontName="Body", spaceAfter=4)


def numbered(items: list[str]) -> ListFlowable:
    return ListFlowable([ListItem(Paragraph(t, S["body"]), leftIndent=14) for t in items], bulletType="1",
                        leftIndent=16, bulletFontName="Body-Bold", spaceAfter=4)


def table(rows: list[list[str]], widths: list[float], header: bool = True) -> Table:
    data = [[Paragraph(cell, S["cellb"] if (header and i == 0) else S["cell"]) for cell in row]
            for i, row in enumerate(rows)]
    t = Table(data, colWidths=[w * cm for w in widths], repeatRows=1 if header else 0)
    style = [("GRID", (0, 0), (-1, -1), 0.4, GRID), ("VALIGN", (0, 0), (-1, -1), "TOP"),
             ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
             ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if header:
        style.append(("BACKGROUND", (0, 0), (-1, 0), LIGHT))
    t.setStyle(TableStyle(style))
    return t


CODE_MAX_CHARS = 86   # longest line that fits the box at the code font size


def code_box(lines: list[str]) -> Table:
    too_long = [ln for ln in lines if len(ln) > CODE_MAX_CHARS]
    if too_long:
        raise ValueError(f"code line longer than {CODE_MAX_CHARS} characters: {too_long[0]!r}")
    t = Table([[Preformatted("\n".join(lines), S["code"])]], colWidths=[16.4 * cm])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), CODEBG), ("BOX", (0, 0), (-1, -1), 0.4, GRID),
                           ("LEFTPADDING", (0, 0), (-1, -1), 6), ("TOPPADDING", (0, 0), (-1, -1), 5),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    return t


def in_code(rows: list[tuple[str, str]]) -> KeepTogether:
    """'In the code' box: (file: function, what it does)."""
    data = [[Paragraph("<b>In the code</b>", S["cell"]), ""]]
    data += [[Paragraph(c(ref), S["cell"]), Paragraph(desc, S["cell"])] for ref, desc in rows]
    t = Table(data, colWidths=[6.6 * cm, 9.8 * cm])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), LIGHT), ("SPAN", (0, 0), (-1, 0)),
                           ("BOX", (0, 0), (-1, -1), 0.6, ACCENT), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("LINEBELOW", (0, 0), (-1, 0), 0.4, GRID), ("TOPPADDING", (0, 0), (-1, -1), 3),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    return KeepTogether([Spacer(1, 4), t, Spacer(1, 8)])


def settings(rows: list[tuple[str, str]]) -> Table:
    return table([["Setting (roi/config.py)", "Default and meaning"]] + [[c(k), v] for k, v in rows], [5.6, 10.8])


def figure(name: str, caption: str, width_cm: float = 16.4) -> KeepTogether:
    path = FIG / name
    img = Image(str(path))
    ratio = img.imageHeight / img.imageWidth
    img.drawWidth, img.drawHeight = width_cm * cm, width_cm * cm * ratio
    return KeepTogether([img, Paragraph(caption, S["caption"])])


# ----------------------------------------------------------------------------- pipeline diagram

def pipeline_diagram() -> Drawing:
    stages = [
        ("Input", "reference photo + query photo", "#D9D9D9"),
        ("1  Align", "homography: put the reference into the query's frame", "#CFE2F3"),
        ("2  Comparable area", "drop black fill, grey occluders; glare excluded from evidence", "#CFE2F3"),
        ("3  Colour normalisation", "white-balance reference, match query colours (board check only)", "#CFE2F3"),
        ("4  Parallax model", "which direction and how far tall parts may shift", "#CFE2F3"),
        ("5  Extra references", "3 similar unmodified photos from a pool of 279", "#FCE5CD"),
        ("6  Change score", "per patch: can ANY reference explain it under allowed shifts?", "#FCE5CD"),
        ("7  Blob filters", "compact, stands out, component present in one image only", "#D9EAD3"),
        ("8  Output", "change_mask.png, valid_mask.png, has_change", "#D9D9D9"),
    ]
    box_h, gap, w = 30, 11, 465
    height = len(stages) * (box_h + gap)
    d = Drawing(w, height)
    for i, (name, desc, colour) in enumerate(stages):
        y = height - (i + 1) * (box_h + gap) + gap
        d.add(Rect(0, y, w, box_h, fillColor=colors.HexColor(colour), strokeColor=ACCENT, strokeWidth=0.8, rx=4, ry=4))
        d.add(String(10, y + 11, name, fontName="Body-Bold", fontSize=10.5, fillColor=colors.black))
        d.add(String(165, y + 11, desc, fontName="Body", fontSize=9, fillColor=colors.HexColor("#222222")))
        if i < len(stages) - 1:
            x = w / 2
            d.add(Line(x, y, x, y - gap + 3, strokeColor=ACCENT, strokeWidth=1.2))
            d.add(Polygon([x - 4, y - gap + 5, x + 4, y - gap + 5, x, y - gap], fillColor=ACCENT, strokeColor=ACCENT))
    return d


# ----------------------------------------------------------------------------- document template

class Doc(BaseDocTemplate):
    def __init__(self, filename: str):
        super().__init__(filename, pagesize=A4, leftMargin=2.3 * cm, rightMargin=2.3 * cm, topMargin=2.0 * cm,
                         bottomMargin=2.0 * cm, title=TITLE, author="RealityOrIlusion project")
        frame = Frame(self.leftMargin, self.bottomMargin, self.width, self.height, id="main")
        self.addPageTemplates([PageTemplate(id="page", frames=[frame], onPage=self._footer)])

    def _footer(self, canvas, doc) -> None:
        canvas.saveState()
        canvas.setFont("Body", 8)
        canvas.setFillColor(colors.HexColor("#666666"))
        canvas.drawString(self.leftMargin, 1.2 * cm, TITLE)
        canvas.drawRightString(A4[0] - self.rightMargin, 1.2 * cm, f"page {doc.page}")
        canvas.restoreState()

    def afterFlowable(self, flowable) -> None:
        if isinstance(flowable, Heading):
            key = f"h{id(flowable)}"
            self.canv.bookmarkPage(key)
            self.canv.addOutlineEntry(flowable.toc_text, key, level=flowable.toc_level, closed=False)
            self.notify("TOCEntry", (flowable.toc_level, flowable.toc_text, self.page, key))


# ----------------------------------------------------------------------------- content

def title_page() -> list:
    toc = TableOfContents()
    toc.levelStyles = [S["toc1"], S["toc2"]]
    return [
        Spacer(1, 3.2 * cm), Paragraph("Reality or Illusion", S["title"]),
        Paragraph("How the PCB change detector works: concept, pipeline, code and results", S["subtitle"]),
        Spacer(1, 0.6 * cm),
        Paragraph("A step-by-step explanation of every stage of the program, with references to the exact "
                  "files and functions, for readers who want to understand the main idea and the code.",
                  ParagraphStyle("sub2", parent=S["subtitle"], fontSize=10.5, leading=15)),
        Spacer(1, 1.2 * cm), Paragraph("Contents", S["h2"]), toc,
    ]


def summary() -> list:
    return h1("1. The program in one page") + [
        p("<b>What it does.</b> The program receives pairs of photographs of the same printed circuit board "
          "(PCB): a <b>reference</b> photo of the board as it should be, and a <b>query</b> photo taken later. "
          "For every pair it answers two questions: <i>has the board physically changed?</i> (a yes/no "
          f"{c('has_change')}) and <i>where?</i> (a black-and-white {c('change_mask.png')} in the query's "
          "coordinates, white = changed). Physical changes are components added or removed, or a moved wire."),
        p("<b>What makes it hard.</b> Most of what differs between the two photos is <i>not</i> a real change: "
          "they are two separate photographs, so the camera position, perspective, lighting, shadows, colour, "
          "sharpness and visible sides of tall parts all differ, and the query may also contain grey boxes that "
          "hide part of the board. These are the <b>illusions</b> the program must ignore."),
        p("<b>The main idea.</b> <i>A pixel is reported as a real change only if nothing can explain it.</i> "
          "The program removes every illusion it can explain: it aligns the photos geometrically, cancels "
          "lighting differences, allows small shifts in exactly the direction tall components move between "
          "viewpoints, and compares the query not only with the given reference but also with three similar "
          "photos of the unmodified board taken under similar conditions. Whatever remains unexplained, and "
          "looks like a component that is present in one photo but not in the other, is reported as a change."),
        p("<b>How it is built.</b> Python with OpenCV and NumPy, classical computer vision only (no neural "
          "networks, no training). The code lives in the package " + c("roi/") + "; " + c("predict.py") +
          " runs it, " + c("evaluate.py") + " scores it and " + c("tune.py") + " compares variants. "
          "It takes about 15 to 25 seconds per pair on a laptop CPU."),
        p("<b>How well it works</b> on 32 test pairs the program never saw during development:"),
        table([["Measure", "Value", "Meaning"],
               ["has_change accuracy", "0.906 (29 of 32)", "the yes/no answer is right"],
               ["precision / recall (has_change)", "0.95 / 0.90", "few false alarms, few missed changes"],
               ["pixel IoU (micro)", "0.468", "overlap of predicted and true change areas"],
               ["pixel F1 (micro)", "0.637", "same overlap on a 0 to 1 scale that counts hits twice"]],
              [5.2, 3.6, 7.6]),
        Spacer(1, 6),
        p("The rest of this document explains each step in detail (section 4), how the results were measured "
          "honestly (sections 7 and 8), what was tried and did not work (section 9), and the limitations "
          "(section 10). Appendix A is a map of every file."),
    ]


def task() -> list:
    return h1("2. The task") + [
        h2("2.1 Inputs and outputs"),
        p("The organizers provide a folder with an " + c("inputs.json") + " manifest listing pairs (" + c("id") +
          ", " + c("reference") + ", " + c("query") + ") and, for the 16 labelled development pairs, a " +
          c("ground_truth.json") + " with, per pair: " + c("change_mask") + " (white = real change), " +
          c("valid_mask") + " (white = comparable; evaluation happens only there), " + c("has_change") +
          " and a " + c("category") + ". Images are 2048 x 1408 pixels; all masks are in <b>query</b> "
          "coordinates."),
        p("The program writes, per pair, " + c("&lt;id&gt;/change_mask.png") + " and " + c("&lt;id&gt;/valid_mask.png") +
          ", plus one " + c("predictions.json") + " with " + c("has_change") + ", a confidence " + c("score") +
          " and the names of the extra reference photos it used."),
        h2("2.2 Real changes versus illusions"),
        p("The four categories show the mix the program has to handle:"),
        table([["Category", "What is in the query"],
               ["physical_change", "real modifications, mild viewpoint and lighting differences"],
               ["apparent_change", "no modification; strong perspective, lighting, colour cast or blur"],
               ["limited_visibility", "a flat grey rectangle hides part of the board; may or may not contain changes"],
               ["physical_and_apparent", "real modifications under strong apparent changes"]], [4.4, 12.0]),
        Spacer(1, 6),
        figure("fig_problem.jpg", "Figure 1. Top: a pair with real changes (four small DIP-8 chips and a wire were "
               "added; red outlines show the ground truth). Bottom: a pair with no change at all, although "
               "lighting, colour and shadows differ completely. Images: generated validation pairs built from "
               "the public MPI-PCB dataset."),
        h2("2.3 Why a simple difference of the two images fails"),
        bullets([
            ("<b>Two different photographs.</b> The query is not the reference re-warped; it is another photo "
            "taken from another position. Even after perfect alignment of the board surface, tall parts "
            "(capacitors, connectors, the heatsink) appear shifted, and different sides of them are visible. "
            "This is <b>parallax</b>."),
            ("<b>Hard lighting.</b> Many dataset photos were taken with a point light: deep black shadows next to "
            "tall parts move with the light. A shadow on bare board looks exactly like a dark chip."),
            ("<b>Synthetic perturbations.</b> The organizers added perspective warps, colour casts, contrast and "
            "gamma changes, blur and grey occluders."),
            ("<b>Small targets.</b> The real changes are small: a DIP-8 chip is about 60 x 50 pixels, the wire a "
            "thin line. The first naive pixel-difference version scored a pixel F1 of 0.03."),
        ]),
    ]


def core_idea() -> list:
    return h1("3. The core idea: explain away every illusion") + [
        p("Every stage of the program is an answer to one question: <i>could this difference be explained by "
          "something that is not a physical change?</i> If yes, it is removed. The table lists each kind of "
          "illusion, how the program explains it and where that happens in the code."),
        table([["Illusion", "How it is explained away", "Where"],
               ["camera position, perspective", "a homography maps the board plane of the reference onto the query",
                c("roi/align.py")],
               ["different heights (parallax)", ("patches may shift along the direction tall parts move, by a "
                "measured amount"), c("roi/parallax.py") + ", " + c("roi/diff.py")],
               ["lighting, contrast, colour cast", ("brightness-invariant patch comparison (ZNCC), local "
                "normalisation, colour matching"), c("roi/diff.py") + ", " + c("roi/photometric.py")],
               ["shadows, highlights, view-specific looks", ("compare with several unmodified photos taken under "
                "similar conditions"), c("roi/refpool.py") + ", " + c("roi/pipeline.py")],
               ["blur", "the sharper image is blurred to match the other", c("roi/diff.py")],
               ["occluders, black borders, glare", "excluded from the comparison", c("roi/validity.py")],
               ["anything left that is not component-like", ("only compact blobs that show a component in one image "
                "and bare board in the other are kept"), c("roi/postprocess.py")]], [4.3, 8.2, 3.9]),
        Spacer(1, 8),
        KeepTogether([pipeline_diagram(), Paragraph("Figure 2. The pipeline. Blue stages prepare the comparison, "
                                                    "orange stages compute the evidence, green decides.",
                                                    S["caption"])]),
        h2("3.1 How the code is organised"),
        p("The orchestration lives in " + c("roi/pipeline.py") + ". It is split in three functions so that the "
          "expensive geometric work can be reused when thresholds are tuned:"),
        bullets([
            c("prepare_pair(ref, query, cfg)") + " runs stages 1 to 5 (alignment, comparable area, colour "
            "normalisation, parallax model, extra references) and returns a " + c("Prepared") + " record.",
            c("compute_score(prep, cfg)") + " runs stage 6 and returns the per-pixel change score.",
            c("decide(prep, cfg)") + " runs stages 7 and 8 and returns a " + c("Prediction") + " (masks, "
            "has_change, score, debug information). " + c("process_pair(ref, query, cfg)") + " simply chains "
            "them: " + c("decide(prepare_pair(...))") + ".",
        ]),
        p("All numbers that can be tuned live in one frozen dataclass, " + c("Config") + " in " +
          c("roi/config.py") + ". Variants are created with " + c("dataclasses.replace(cfg, key=value)") +
          ", never by editing globals, so every experiment is a plain, reproducible configuration."),
    ]


def stage_io() -> list:
    return h1("4. The pipeline, stage by stage") + [
        p("Each stage below says <b>what</b> it does and <b>why</b>, <b>how</b> it works, <b>where</b> it is in "
          "the code and which <b>settings</b> control it."),
        h2("4.0 Entry point and data loading"),
        p(c("predict.py") + " is the command-line entry point. " + c("main()") + " loads the manifest with " +
          c("load_manifest()") + " from " + c("roi/io.py") + " (which validates that it is a list of objects "
          "with an " + c("id") + "), then calls " + c("predict_entry()") + " for each pair: it reads both "
          "images with " + c("read_color()") + ", runs " + c("process_pair()") + ", writes the two masks with " +
          c("write_mask()") + " (0/255 PNG) and, with " + c("--debug") + ", a 2 x 2 picture made by " +
          c("make_panel()") + " in " + c("roi/debug.py") + ". Unreadable files raise " + c("DataError") +
          "; the pair is skipped and reported instead of crashing the run."),
        code_box([".venv/bin/python predict.py --data REalityOrIlusion \\",
                  "    --inputs REalityOrIlusion/inputs.json --out predictions \\",
                  "    --debug --gt REalityOrIlusion/ground_truth.json"]),
    ]


def stage_align() -> list:
    return [
        h2("4.1 Stage 1: geometric alignment"),
        p("<b>What and why.</b> The board is flat, so the mapping between the board surface in the two photos is a "
          "<b>homography</b>: a 3 x 3 matrix " + c("H") + " that sends every reference pixel to its position in "
          "the query. Once the reference is warped with " + c("H") + ", both images show the board surface at "
          "the same pixel positions. Only things above the board (tall parts) still differ; that is handled in "
          "stage 4."),
        h3("How"),
        numbered([
            ("Both images are reduced to 1024 pixels wide, contrast-equalised with CLAHE (so lighting changes do "
            "not change which points are detected) and up to 8,000 SIFT keypoints are detected."),
            ("Keypoints are matched between the images; a match is kept only if it is clearly better than the "
            "second-best candidate (Lowe's ratio test, 0.75)."),
            ("RANSAC fits the homography that agrees with the largest set of matches (inliers, within 3 pixels) "
            "and needs at least 15 of them. The result is rescaled to full resolution."),
            ("<b>Robust retry:</b> if fewer than 40 inliers were found (over-exposed or blurred queries), the fit "
            "is repeated with 20,000 lower-contrast features and the better result is kept."),
            ("<b>Plausibility check:</b> a fit that moves an image corner by more than 40% of the diagonal, or "
            "changes the area by more than 5 times, is rejected as a wrong solution."),
            ("<b>Sub-pixel refinement:</b> ECC (an intensity-based optimiser) polishes the homography; the polish "
            "is accepted only if it moves the corners by less than 8 pixels."),
            "If nothing works, the identity is used and a warning is logged (the pair is then effectively lost).",
        ]),
        figure("fig_alignment.jpg", "Figure 3. Alignment. Right: query (magenta) and warped reference (green) "
               "overlaid. Grey means the two agree; coloured fringes remain only along tall components (parallax) "
               "and at real differences."),
        in_code([
            ("roi/align.py: detect_features()", "CLAHE + downscale + SIFT; returns points, descriptors, scale"),
            ("roi/align.py: ratio_matches()", "nearest-neighbour matching with Lowe's ratio test"),
            ("roi/align.py: estimate_homography()", "RANSAC homography, rescaled to full resolution"),
            ("roi/align.py: robust_homography()", "default fit, retry with more features if weak, keep the better"),
            ("roi/align.py: is_plausible()", "rejects absurd corner shifts or scale changes"),
            ("roi/align.py: refine_ecc(), _is_close()", "ECC sub-pixel refinement and its drift guard"),
            ("roi/align.py: align()", "the whole stage; returns an Alignment(homography, inliers, refined)"),
            ("roi/align.py: warp_to_query(), support_mask()", "warp the reference; where it covers the query"),
            ("roi/align.py: view_scale()", "how much smaller or larger the query shows the board (used in stage 7)"),
        ]),
        settings([("match_max_side", "1024: resolution used for feature matching"),
                  ("sift_features, lowe_ratio", "8000, 0.75"),
                  ("min_inliers, align_retry_below", "15 minimum; retry below 40"),
                  ("retry_sift_features, retry_sift_contrast", "20000, 0.02 (OpenCV default contrast is 0.04)"),
                  ("max_corner_shift_frac", "0.4: plausibility limit"),
                  ("ecc_refine", "True: enable sub-pixel refinement")]),
    ]


def stage_valid() -> list:
    return [
        h2("4.2 Stage 2: the comparable area"),
        p("<b>What and why.</b> Some query pixels cannot be compared at all: the black fill that appears where "
          "the query was warped, and the flat grey rectangles the organizers pasted over the board. Comparing "
          "them would create false changes, so they are removed from the <b>valid mask</b> (also written out as "
          + c("valid_mask.png") + "). Large saturated glare spots are additionally excluded from the change "
          "evidence, but still reported as comparable."),
        h3("How"),
        bullets([
            ("<b>Black fill:</b> near-black pixels that are connected to the image border (dark chips inside the "
            "board are not connected to the border, so they are kept)."),
            ("<b>Occluders:</b> regions whose local standard deviation is almost zero (a synthetic grey box is "
            "perfectly flat; real board always has texture), with low colour saturation, larger than 0.5% of "
            "the image, and filling at least 85% of their bounding rectangle. They are then grown back by the "
            "filter window size."),
            "<b>Glare:</b> blobs of at least 400 pixels brighter than 250, slightly dilated.",
            ("The valid mask is the warped reference's support minus fill and occluders, eroded by 6 pixels so "
            "that borders do not produce edge effects."),
        ]),
        figure("fig_validity.jpg", "Figure 4. The comparable area of a limited-visibility pair. Magenta: excluded "
               "(black fill around the warped board and the grey occluder, outlined in yellow).", 14.5),
        in_code([
            ("roi/validity.py: black_fill_mask()", "dark pixels connected to the border"),
            ("roi/validity.py: local_std(), flat_occlusion_mask()", "flat, grey, large, rectangular regions"),
            ("roi/validity.py: glare_mask()", "large saturated blobs"),
            ("roi/validity.py: valid_mask()", "support minus fill minus occluders, eroded"),
            ("roi/validity.py: dilate(), erode()", "small morphology helpers with a disk-shaped kernel"),
        ]),
        settings([("black_level", "12: darker pixels (all channels) count as fill"),
                  ("flat_std_thresh, flat_std_window", "2.0 grey levels over a 15-pixel window"),
                  ("flat_min_area_frac, flat_min_rectangularity", "0.005 of the image, 0.85 fill of the bounding box"),
                  ("glare_level, glare_min_area", "250, 400 pixels"),
                  ("border_erode_px", "6")]),
    ]


def stage_colour() -> list:
    return [
        h2("4.3 Stage 3: colour normalisation"),
        p("<b>What and why.</b> One of the final checks (stage 7) asks whether a blob shows <i>bare green board</i> "
          "in one photo and a component in the other. Bare board is recognised by its colour (green to teal). "
          "Lighting differences would break that test: a colour cast can turn green into yellow, and some "
          "reference photos themselves were taken under warm light. So, before the colour test, both photos are "
          "brought to comparable colours. This stage feeds <b>only</b> the board test; the change score of "
          "stage 6 deliberately uses the original images (feeding it the colour-matched query was tested and "
          "was worse)."),
        h3("How"),
        numbered([
            ("<b>White-balance the reference:</b> the brightest pixels among the less saturated half (white "
            "labels, solder) are assumed to be neutral grey; each colour channel is scaled so that they become "
            "grey. Only the less saturated half competes, so bright yellow resistors do not distort the estimate."),
            ("<b>Histogram-match the query to the balanced reference:</b> for each colour channel, the query's "
            "brightness distribution inside the comparable area is mapped onto the reference's. This undoes any "
            "colour cast, contrast change and gamma change, because they are all monotonic per channel."),
            ("<b>Remove brightness gradients:</b> a smooth gain map (blurred reference divided by blurred query, "
            "blur radius 120 pixels, much larger than a component) corrects lighting that varies across the board."),
            ("<b>Bare-board masks:</b> pixels with hue 25 to 100 (OpenCV scale) and saturation of at least 40 count "
            "as bare board, in the colour-matched query and in the balanced reference."),
        ]),
        figure("fig_colour.jpg", "Figure 5. Colour normalisation on a pair whose reference has a natural warm cast "
               "and whose query has a synthetic one. After balancing and matching, the same bare-board colour "
               "rule works on both (bottom row, white = bare board).", 13.5),
        in_code([
            ("roi/photometric.py: white_balance()", "white-patch balance using bright, low-saturation pixels"),
            ("roi/photometric.py: match_histograms()", "per-channel CDF matching inside a region"),
            ("roi/photometric.py: correct_gradient()", "smooth per-channel gain map"),
            ("roi/photometric.py: colour_match()", "histogram matching, optionally plus gradient correction"),
            ("roi/validity.py: board_mask()", "hue/saturation rule for bare PCB substrate"),
            ("roi/pipeline.py: prepare_pair()", "applies these and stores board_q / board_r in Prepared"),
        ]),
        settings([("white_balance_ref", "True"),
                  ("colour_match", '"histogram+gradient"'),
                  ("colour_match_sigma", "120 pixels"),
                  ("colour_match_score", "False: the change score uses the original images"),
                  ("board_hue_min/max, board_sat_min", "25 to 100, at least 40")]),
    ]


def stage_parallax() -> list:
    return [
        h2("4.4 Stage 4: the parallax model"),
        p("<b>What and why.</b> After the homography aligns the board surface, anything <i>above</i> it (a "
          "capacitor top, a connector, the heatsink) still appears shifted, because the two photos were taken "
          "from different positions. If the comparison allowed every small shift in every direction, it would "
          "also let real changes find accidental matches nearby. Geometry says something much stronger: in "
          "this situation all such shifts point along lines through a single point, the <b>epipole</b>, and "
          "their size depends only on the height of the object and its distance from the epipole:"),
        code_box(["displacement(x) = gamma(x) * v(x),    v(x) = x * e_w - (e_x, e_y)",
                  "",
                  "x      pixel position in the query",
                  "e      the epipole, in homogeneous coordinates (e_x, e_y, e_w)",
                  "gamma  depends only on the object's height above the board"]),
        p("The program measures the epipole and the range of " + c("gamma") + " for each pair, and then allows "
          "each pixel to search only a thin band along its own line, over the distance actually observed."),
        h3("How"),
        numbered([
            ("<b>Collect off-plane matches:</b> features are matched between the query and the warped reference "
            "(mutual nearest neighbours that pass the ratio test). Matches that the homography already explains "
            "(shift under 4 pixels) lie on the board; matches shifted by 4 to 120 pixels belong to tall parts."),
            ("<b>Fit the epipole:</b> each off-plane match defines a line (from its query position along its shift). "
            "RANSAC picks pairs of lines, intersects them and counts how many shifts point along the resulting "
            "lines (within 6 degrees). The best candidate is refined by least squares. Coordinates are normalised "
            "first for numerical stability."),
            ("<b>Accept or fall back:</b> the model is used only with at least 20 consistent matches that are also at "
            "least 40% of all off-plane matches. Otherwise the pair uses a plain square search of plus or minus 8 "
            "pixels (at half resolution)."),
            ("<b>Shift range:</b> the 3rd to 97th percentiles of gamma give the allowed range. Each pixel's range is "
            "additionally bounded by 1.25 times the largest shift actually observed, plus a 6-pixel margin and an "
            "absolute cap of 80 pixels, so a poorly constrained epipole cannot invent huge shifts."),
            ("<b>Per-pixel band:</b> each pixel may use shifts along its direction within its range, with a "
            "perpendicular tolerance of 1.5 pixels that widens by 7% along the band, plus any shift within 3 pixels "
            "in any direction (residual alignment error)."),
        ]),
        figure("fig_parallax.jpg", "Figure 6. The fitted parallax model. Green arrows: measured shifts of features "
               "on tall parts. Cyan: the search line each pixel is allowed to use. The arrows run along the lines, "
               "as the geometry predicts.", 15.0),
        in_code([
            ("roi/parallax.py: off_plane_matches()", "mutual matches the homography does not explain"),
            ("roi/parallax.py: fit_epipole()", "RANSAC + least squares on the residual lines"),
            ("roi/parallax.py: model_from_matches()", "accept/reject; gamma range and observed shift range"),
            ("roi/parallax.py: ParallaxModel", "epipole, gamma_min/max, t_obs_min/max, match counts"),
            ("roi/parallax.py: band_field()", "per-pixel direction and allowed shift range (a BandField)"),
            ("roi/parallax.py: BandField.allowed()", "is a given shift allowed at each pixel?"),
            ("roi/parallax.py: BandField.candidate_shifts()", "shifts worth evaluating in a tile (fast superset)"),
            ("roi/parallax.py: estimate_parallax(), describe_parallax()", "the whole stage; one-line log summary"),
        ]),
        settings([("use_parallax", "True"),
                  ("parallax_min_residual_px / max", "4 / 120 pixels: what counts as an off-plane match"),
                  ("parallax_angle_tol_deg", "6 degrees"),
                  ("parallax_min_inliers, parallax_min_inlier_ratio", "20, 0.4"),
                  ("parallax_range_percentile, parallax_extrapolation", "3 (i.e. 3rd to 97th), 1.25"),
                  ("parallax_margin_px, parallax_max_px", "6, 80 pixels"),
                  ("parallax_perp_tol, parallax_angle_slack, parallax_iso_radius", "1.5 px, 0.07, 3 px"),
                  ("search_radius", "8: fallback square search at half resolution")]),
    ]


def stage_refs() -> list:
    return [
        h2("4.5 Stage 5: extra references from a pool of unmodified photos"),
        p("<b>What and why.</b> This stage made the largest single improvement. The MPI-PCB dataset contains "
          "hundreds of photos of the <i>unmodified</i> board, taken from many positions and under many lights. A "
          "shadow, highlight or tall-part view that the given reference cannot explain is very often normal in "
          "another photo taken under similar conditions. A real modification, however, is explained by none of "
          "them, because none of those photos contains it. So the query is compared with the given reference "
          "<b>and</b> with the three most similar unmodified photos, and a patch counts as changed only if "
          "<b>no</b> reference explains it."),
        h3("How"),
        numbered([
            "<b>The pool</b> (built once by " + c("tools/build_ref_pool.py") + "): 279 unmodified " +
            c("train/good") + " photos from the public dataset, excluding every photo used in the validation or "
            "test sets and one corrupt file. For each, a small 192 x 132 grey thumbnail in the dataset's common "
            "frame is stored in " + c("data_cache/ref_pool.npz") + ".",
            ("<b>Query thumbnail:</b> the query is warped into the common frame using the inverse of the stage-1 "
            "homography (the provided references are in that frame) and turned into a thumbnail with a rank-based "
            "histogram equalisation, which makes it insensitive to colour, contrast and gamma changes."),
            ("<b>Retrieval:</b> the thumbnail is correlated with every pool thumbnail inside the comparable area; the "
            "three most similar photos are taken. Photos with a similarity above 0.9 are skipped as likely "
            "duplicates of the query's own source photo."),
            ("<b>Alignment:</b> each retrieved photo is aligned to the query exactly like the provided reference "
            "(stage 1) and gets its own comparable area and parallax model (stage 4)."),
            ("<b>Combination</b> (in stage 6): the change score is computed against every reference and the "
            "<b>minimum</b> is kept at each pixel."),
        ]),
        figure("fig_extra_refs.jpg", "Figure 7. A query without any real change, its provided reference (with hard "
               "shadows) and the three retrieved pool photos, which were taken under lighting more similar to the "
               "query's.", 16.4),
        figure("fig_score_multi.jpg", "Figure 8. The change score for the same query. Left: against the provided "
               "reference only; shadows and tall parts produce many bright (suspicious) areas. Right: the minimum "
               "over all four references; almost everything is explained.", 16.4),
        in_code([
            ("roi/refpool.py: ReferencePool", "pool root, photo names, thumbnails"),
            ("roi/refpool.py: thumbnail(), build_pool(), save_pool()", "make thumbnails, build and save the index"),
            ("roi/refpool.py: load_pool()", "load the index (cached per process)"),
            ("roi/refpool.py: query_thumbnail()", "query warped into the common frame, as a thumbnail"),
            ("roi/refpool.py: similarities(), retrieve()", "correlation with all pool photos; top-k with exclusions"),
            ("roi/refpool.py: load_full()", "load a pool photo at full resolution"),
            ("roi/pipeline.py: prepare_extra_refs()", "retrieve, align, build an ExtraRef per photo"),
            ("roi/pipeline.py: compute_score()", "score against each reference, keep the per-pixel minimum"),
        ]),
        settings([("ref_pool_index", '"data_cache/ref_pool.npz"; if missing, the program warns and uses one reference'),
                  ("ref_pool_k", "3 extra references (0 disables the stage)"),
                  ("ref_pool_max_similarity", "0.90: skip near-duplicates"),
                  ("ref_pool_exclude", "optional file of photo names that must never be used")]),
        p("<b>Keeping the measurements honest.</b> Because the pool comes from the same public dataset, the "
          "program could in principle retrieve the very photo a query was made from, which would make that pair "
          "trivially easy. For the validation and test sets this is impossible by construction (their photos are "
          "excluded from the pool by file name), and a per-pair check of the logged " + c("extra_refs") +
          " confirmed that no validation or test photo and no pair's own source photo was ever retrieved."),
    ]


def stage_score() -> list:
    return [
        h2("4.6 Stage 6: the change score"),
        p("<b>What and why.</b> This is the heart of the program. For every small patch of the query it asks: "
          "<i>is there a patch in a reference, at a position allowed by the parallax model, that looks the "
          "same?</i> The answer is a number per pixel: about 0 means explained, values around 1 and above mean "
          "unexplained."),
        h3("How"),
        numbered([
            ("Work at half resolution (1024 x 704) for speed. Blur the sharper of the two images until both have "
            "similar fine detail (a blurred query must not be compared with a sharp reference)."),
            ("Normalise lighting: brightness is divided by its local average (radius 60 pixels), which removes "
            "brightness gradients; colour (Lab a and b channels) has its local average subtracted, which removes "
            "colour casts."),
            ("For every allowed shift, compare 15 x 15 patches with the joint dissimilarity below. It combines a "
            "<b>texture</b> term (ZNCC, which ignores brightness and contrast) with <b>appearance</b> terms (the "
            "difference of average brightness and colour). The appearance terms are essential: a black chip and "
            "green board are both flat, so their textures look alike, but their colours do not."),
            ("Keep, per pixel, the best (lowest) value over all allowed shifts. Do this in both directions: "
            "<i>forward</i> (is the query patch explained by some reference patch?) and <i>reverse</i> (is the "
            "reference patch explained by some query patch?)."),
            ("Combine the two directions with the <b>maximum</b>: a patch is a change if <i>either</i> image contains "
            "something the other cannot explain (an added chip fails forward, a removed chip fails reverse)."),
            ("With extra references, repeat against each one and keep the per-pixel minimum. Smooth the result "
            "slightly and scale it back to full resolution; pixels outside the comparable area get 0."),
        ]),
        code_box(["d(x, s)  = (1 - ZNCC_s(x)) / 2  +  0.25 * |dL|  +  1.0 * |d(a,b)|",
                  "           dL, d(a,b): difference of patch-mean brightness and colour",
                  "",
                  "fwd(x)   = min over allowed s of d(x, s)      query patch vs shifted ref patch",
                  "rev(x)   = min over allowed s of d(x - s, s)  ref patch vs shifted query patch",
                  "",
                  "score(x) = min over references of  max(fwd(x), rev(x))"]),
        p("ZNCC is <i>regularised</i> (a constant 0.5 is added to the covariance and variances) so that two flat "
          "patches count as similar instead of producing a meaningless value."),
        p("<b>Why maximum, not minimum, of the two directions?</b> An earlier version required <i>both</i> "
          "directions to fail. With long parallax searches that rule breaks: the bare board around an added chip "
          "always finds bare board nearby in the reference, so the reverse direction succeeds and the change "
          "disappears. The test " + c("tests/test_diff.py") + " demonstrates this effect."),
        in_code([
            ("roi/diff.py: match_sharpness()", "blur the sharper image to match the other's detail level"),
            ("roi/diff.py: normalized_channels(), masked_blur()", "lighting-normalised brightness and colour"),
            ("roi/diff.py: patch_stats(), PatchStats", "box-filtered patch means and variances (computed once)"),
            ("roi/diff.py: _joint_dissimilarity()", "the formula d(x, s) above"),
            ("roi/diff.py: constrained_dissimilarity()", "parallax-band search, tile by tile, both directions"),
            ("roi/diff.py: best_match_dissimilarity()", "square search when no parallax model is available"),
            ("roi/diff.py: combine_directions()", "maximum (default) or minimum of forward and reverse"),
            ("roi/diff.py: change_score()", "the whole stage for one reference"),
        ]),
        settings([("diff_scale", "0.5: half resolution"),
                  ("ncc_window, ncc_reg", "15-pixel patches, regularisation 0.5"),
                  ("illum_sigma", "60 pixels: scale of lighting normalisation"),
                  ("weight_lum, weight_chroma", "0.25, 1.0"),
                  ("direction_combine", '"max"'),
                  ("parallax_tile", "128: tile size of the constrained search")]),
    ]


def stage_blobs() -> list:
    return [
        h2("4.7 Stage 7: from score to change regions (blob filters)"),
        p("<b>What and why.</b> Even after stage 6, some areas stay suspicious without being real changes: thin "
          "strips along component edges, large irregular regions around very tall parts, faint noise. Real "
          "changes have a typical signature: a <i>compact</i> blob that <i>stands out</i> from its surroundings "
          "and shows a <i>component in one image and bare board in the other</i>. Stage 7 keeps only such blobs."),
        h3("How"),
        numbered([
            "Threshold the score at 0.8.",
            ("Morphological <b>closing</b> (radius 5) fills small holes; <b>opening</b> (radius 15) erases every "
            "structure thinner than about 30 pixels, which removes the edge strips caused by parallax."),
            "Split the result into connected components (blobs) and test each one:",
        ]),
        bullets([
            ("<b>Compact:</b> area 2,000 to 30,000 pixels, the longer side of its rotated bounding rectangle at most "
            "2.5 times the shorter, and filling at least half of that rectangle."),
            ("<b>Bare board in one image only:</b> the fraction of bare-board pixels (stage 3) inside the blob must "
            "differ by at least 0.5 between query and reference. Parallax shows the same component and board in "
            "both images; a real change shows a component in one and board in the other."),
            ("<b>Stands out:</b> the blob's mean score minus the mean score of a ring 10 to 40 pixels around it "
            "must be at least 0.45. Real changes are isolated; viewpoint artefacts are high everywhere."),
        ]),
        p("Surviving blobs are dilated by 8 pixels and form the change mask. If the query shows the board noticeably "
          "smaller or larger than the reference (view scale more than 5% away from 1), all these sizes are scaled "
          "accordingly so that zoomed-out views keep their chips."),
        figure("fig_blobs.jpg", "Figure 9. The blob filters on a pair with real changes. 1: the change score. 2: "
               "thresholded. 3: after closing and opening, thin strips are gone. 4: blobs that passed all tests "
               "(green) against the ground truth (red). Three of the four chips are found; the chip next to the "
               "heatsink is missed, and the thin wire is removed on purpose by the opening.", 16.4),
        in_code([
            ("roi/postprocess.py: binarize()", "the whole stage; returns a Decision (mask, has_change, score)"),
            ("roi/postprocess.py: _morph()", "closing and opening with a disk kernel"),
            ("roi/postprocess.py: _is_compact()", "area, aspect ratio and fill tests"),
            ("roi/postprocess.py: _board_diff()", "bare-board fraction difference inside a blob"),
            ("roi/postprocess.py: _ring_contrast()", "blob score minus surrounding ring score"),
            ("roi/pipeline.py: scaled_sizes()", "scale all sizes for zoomed views"),
        ]),
        settings([("score_thresh", "0.8"),
                  ("close_px, open_px", "5, 15 pixels"),
                  ("min_component_area, max_component_area", "2,000 to 30,000 pixels"),
                  ("max_aspect, min_fill", "2.5, 0.5"),
                  ("min_board_diff", "0.5"),
                  ("ring_gap_px, ring_px, min_ring_contrast", "10, 40 pixels; 0.45"),
                  ("final_dilate_px", "8"),
                  ("scale_aware_sizes, scale_aware_min_change", "True, 0.05")]),
        h2("4.8 Stage 8: the yes/no decision and the outputs"),
        p("Each kept blob gets an importance value: its area times its ring contrast. The image score is the "
          "largest of these, and " + c("has_change") + " is true if it reaches 2,000 (scaled with the view scale). "
          "A pair with no kept blob therefore has score 0 and " + c("has_change = false") + ". " + c("decide()") +
          " in " + c("roi/pipeline.py") + " packages everything into a " + c("Prediction") + ", and " +
          c("predict_entry()") + " in " + c("predict.py") + " writes the files."),
        settings([("has_change_min_score", "2000"),
                  ("has_change_rule", '"max" (strongest blob); "sum" was tested and was not better')]),
    ]


def running() -> list:
    return h1("5. Running the program and reading its output") + [
        h2("5.1 Commands"),
        code_box(["uv venv && uv pip install -r requirements.txt",
                  "",
                  "# one-time: download unmodified photos and build the extra-reference pool",
                  "python3 -I tools/fetch.py --cache data_cache/mpi_pcb --sample 300 \\",
                  '    --sample-pattern "original_aligned/train/good/*" --seed 2028',
                  ".venv/bin/python -I tools/build_ref_pool.py --cache data_cache/mpi_pcb \\",
                  "    --out data_cache/ref_pool.npz \\",
                  "    --exclude-pool tools/pools/test_good.txt \\",
                  "    --exclude-pool tools/pools/val_good.txt \\",
                  "    --exclude-pool tools/pools/corrupt.txt",
                  "",
                  "# predict, then score against the labels",
                  ".venv/bin/python predict.py --data REalityOrIlusion \\",
                  "    --inputs REalityOrIlusion/inputs.json --out predictions",
                  ".venv/bin/python evaluate.py --data REalityOrIlusion --pred predictions",
                  "",
                  "# compare variants on development + validation (never on the test set)",
                  ".venv/bin/python tune.py --data REalityOrIlusion --data validation \\",
                  '    --variant "" --variant "ref_pool_k=6"',
                  "",
                  ".venv/bin/pytest --cov=roi      # 49 tests"]),
        h2("5.2 The output files"),
        table([["File", "Content"],
               [c("predictions/predictions.json"), ("one entry per pair: id, paths of the two masks, has_change, score, "
                "extra_refs (names of the pool photos used)")],
               [c("predictions/&lt;id&gt;/change_mask.png"), "2048 x 1408, white = predicted real change (query coordinates)"],
               [c("predictions/&lt;id&gt;/valid_mask.png"), "white = comparable area (stage 2)"],
               [c("predictions/&lt;id&gt;/debug.jpg"), "with --debug: the 2 x 2 panel below"]], [6.2, 10.2]),
        Spacer(1, 6),
        figure("fig_debug_panel.jpg", "Figure 10. The debug panel. Top left: the query. Top right: the reference "
               "warped into the query's frame, with the parallax model used. Bottom left: the change score "
               "(bright = unexplained). Bottom right: the prediction against the ground truth: green = correct, "
               "red = false alarm, blue = missed; grey = not comparable."),
    ]


def config_ref() -> list:
    return h1("6. Configuration at a glance") + [
        p("All settings are fields of " + c("Config") + " in " + c("roi/config.py") + " (about 80 in total). The "
          "table lists the ones that matter most; the stage sections above give the rest. To try a variant without "
          "editing code, pass overrides to " + c("tune.py") + ", for example " + c('--variant "ref_pool_k=6 '
          'score_thresh=0.9"') + "."),
        table([["Group", "Most important settings (default)"],
               ["alignment", "match_max_side 1024, sift_features 8000, lowe_ratio 0.75, align_retry_below 40"],
               ["comparable area", "flat_std_thresh 2.0, flat_min_rectangularity 0.85, glare_level 250"],
               ["colour", "white_balance_ref True, colour_match histogram+gradient, board hue 25 to 100, saturation 40"],
               ["extra references", "ref_pool_k 3, ref_pool_max_similarity 0.90"],
               ["parallax", "use_parallax True, parallax_min_inliers 20, parallax_extrapolation 1.25, parallax_max_px 80"],
               ["change score", ("diff_scale 0.5, ncc_window 15, ncc_reg 0.5, weight_lum 0.25, weight_chroma 1.0, "
                "direction_combine max")],
               ["blobs", ("score_thresh 0.8, open_px 15, area 2,000 to 30,000, max_aspect 2.5, min_board_diff 0.5, "
                "min_ring_contrast 0.45, scale_aware_sizes True")],
               ["decision", "has_change_min_score 2000, has_change_rule max"]], [3.4, 13.0]),
    ]


def metrics() -> list:
    return h1("7. Measuring quality") + [
        h2("7.1 The metrics"),
        p("Only pixels inside the ground-truth valid mask are scored. Each scored pixel is a <b>true positive</b> "
          "(predicted change, really changed), a <b>false positive</b> (predicted change, not changed) or a "
          "<b>false negative</b> (missed change). From these counts:"),
        code_box(["IoU = TP / (TP + FP + FN)       overlap / union of predicted and true change areas",
                  "F1  = 2 TP / (2 TP + FP + FN)   same ingredients, hits counted twice",
                  "",
                  "F1 = 2 IoU / (1 + IoU)          e.g. IoU 0.468  <->  F1 0.637"]),
        bullets([
            ("<b>Micro</b> values add the counts over all pairs first, so large change areas weigh more and false "
            "positives on pairs without changes count against the score."),
            "<b>Macro</b> values compute IoU/F1 per pair and average over the pairs that really contain changes.",
            ("<b>has_change accuracy</b> is the fraction of pairs whose yes/no answer is right, with precision "
            "(how many yes answers were right) and recall (how many real changes were caught)."),
            "<b>valid-mask IoU</b> measures how well stage 2 reproduces the official comparable area (0.97).",
        ]),
        in_code([
            ("roi/metrics.py: pixel_counts(), PixelCounts", "TP/FP/FN inside the valid mask; .f1, .iou, .fp_rate"),
            ("roi/metrics.py: mask_iou(), image_level()", "valid-mask IoU; has_change accuracy/precision/recall"),
            ("roi/evaluation.py: score_pair(), summarize()", "per-pair results and micro/macro aggregation"),
            ("roi/evaluation.py: format_report()", "the per-pair and per-category table"),
            ("evaluate.py: main()", "command line: compare a predictions folder with ground truth"),
        ]),
        h2("7.2 Comparing variants and tuning thresholds"),
        p(c("tune.py") + " compares pipeline variants on one or more labelled sets. For each variant it prepares and "
          "scores all pairs once, in four parallel worker processes, then runs a grid over the blob thresholds on "
          "the cached score maps. Because the has_change threshold does not change the mask, all of its values are "
          "evaluated from a single blob pass. Variants are ranked by the objective <i>micro F1 + 0.5 x macro F1 + "
          "0.5 x has_change accuracy</i>. As a safety measure it refuses to run on the hold-out test set."),
        in_code([
            ("tune.py: score_all(), _score_one()", "parallel preparation and scoring of all pairs"),
            ("tune.py: evaluate_grid()", "threshold grid; has_change values from one blob pass"),
            ("tune.py: objective(), parse_overrides()", "ranking rule; 'key=value' overrides with type conversion"),
        ]),
    ]


def evaluation() -> list:
    return h1("8. Honest evaluation and results") + [
        h2("8.1 Three data sets"),
        p("A program designed by repeatedly looking at its failures on 16 pairs will look better on those pairs than "
          "on new ones. To measure real performance, the project uses three separate sets:"),
        table([["Set", "Size", "Used for"],
               ["development", "16 pairs", "the organizers' labelled pairs; designing the method"],
               ["validation", "48 pairs", "generated; choosing between variants and tuning thresholds"],
               ["test", "32 pairs", "generated from photos never used elsewhere; measuring the frozen pipeline only"]],
              [3.0, 2.2, 11.2]),
        Spacer(1, 6),
        p("The validation and test pairs are generated from the public MPI-PCB dataset (Zenodo record 8213098, "
          "CC BY 4.0) the way the organizers built theirs. The perturbation ranges (warp size, colour, blur, "
          "occluders) were <b>measured on the 16 organizer pairs</b>, so the generated pairs look like the real ones."),
        in_code([
            ("tools/remote_zip.py", "reads single files from the 5.4 GB dataset zip with HTTP range requests"),
            ("tools/fetch.py", "downloads selected files into data_cache/ (only about 1.3 GB in total)"),
            ("tools/identify_sources.py", "finds which modified photos the organizer pairs could come from (28 excluded)"),
            ("tools/make_holdout.py: make_query()", "warp, colour, blur and occluder for one generated query"),
            ("tools/make_holdout.py: sample_geometry() / sample_photometric() / sample_occluder()", "random perturbations"),
            ("tools/pools/*.txt", "pinned photo lists of each set, so sets never change when more photos are cached"),
            ("tools/build_ref_pool.py", "extra-reference pool excluding all validation/test photos"),
        ]),
        h2("8.2 Results of the final program"),
        table([["Measure", "development (16)", "validation (48)", "test (32)"],
               ["has_change accuracy", "0.938", "0.938", "0.906"],
               ["has_change precision / recall", "1.00 / 0.90", "0.97 / 0.93", "0.95 / 0.90"],
               ["pixel micro F1 / IoU", "0.660 / 0.492", "0.609 / 0.437", "0.637 / 0.468"],
               ["pixel macro F1 / IoU", "0.612 / 0.485", "0.601 / 0.453", "0.590 / 0.461"]], [5.2, 3.7, 3.7, 3.8]),
        Spacer(1, 6),
        p("The three sets agree closely, which means the program generalises to unseen pictures of this board."),
        h2("8.3 How the results improved"),
        p("The test set was scored once after each of three rounds of development; no round was tuned on it."),
        table([["Test set (32 unseen pairs)", "round 1", "round 2", "round 3 (final)"],
               ["has_change accuracy", "0.750", "0.750", "0.906"],
               ["pixel micro F1 / IoU", "0.269 / 0.155", "0.355 / 0.215", "0.637 / 0.468"],
               ["pixel macro F1 / IoU", "0.296 / 0.215", "0.414 / 0.295", "0.590 / 0.461"]], [5.2, 3.7, 3.7, 3.8]),
        Spacer(1, 6),
        bullets([
            ("<b>Round 1</b> (designed on the 16 organizer pairs): alignment, patch matching with appearance terms, "
            "parallax-constrained search, blob filters. The first test run revealed design overfitting (0.375 F1 on "
            "development, only 0.269 on test)."),
            ("<b>Round 2</b> (designed on development + validation): colour normalisation, robust alignment, "
            "scale-aware sizes, reference white balance. Better localisation, same yes/no accuracy."),
            ("<b>Round 3:</b> extra references from the pool of unmodified photos. False-positive pixels fell by 84% "
            "on validation, which removed most false alarms and also allowed a lower threshold that finds more of "
            "each real change."),
        ]),
        h2("8.4 Comparison with the dataset's paper"),
        p("The MPI-PCB authors (de Oliveira, Nassu and Wehrmeister, Sensors 2023) report IoU 0.677 and segmentation "
          "F-score 0.811 with deep convolutional autoencoders trained on 1,518 photos. Their protocol is much more "
          "favourable: 6 crop regions that each contain a modification, registered photos without synthetic "
          "perturbations, and the <b>best threshold chosen on the test set itself</b>. This program is scored on full "
          "images including pairs without changes, with synthetic warps, colour casts, blur and occluders, and with "
          "thresholds fixed in advance on separate data. Their simpler PaDiM baseline reached IoU 0.507 under their "
          "protocol."),
    ]


def lessons() -> list:
    return h1("9. Design decisions and lessons") + [
        h2("9.1 What mattered, in order of discovery"),
        numbered([
            ("<b>Two photographs, not one.</b> Pixel differences are useless; patch matching with a shift search is "
            "needed."),
            ("<b>Flat patches fool texture comparison.</b> A missing black chip on green board is flat in both "
            "images; average brightness and colour had to join the comparison."),
            "<b>Parallax creates thin strips.</b> A large morphological opening and the compactness test remove them.",
            ("<b>Component versus board.</b> Testing for bare board in one image only was the strongest filter against "
            "false alarms in round 1."),
            ("<b>Search where physics allows.</b> Restricting shifts to the parallax direction keeps tolerance where "
            "tall parts move without letting real changes find accidental matches; the shift size must grow with "
            "distance from the epipole, and extrapolation must be bounded by what was measured."),
            "<b>Maximum, not minimum, of the two directions</b>, otherwise long searches erase real changes.",
            ("<b>Measure on unseen data.</b> The generated test set exposed design overfitting that a leave-one-out "
            "check on the 16 pairs could not."),
            ("<b>Use the dataset's diversity.</b> Comparing with several unmodified photos solved the shadow and "
            "tall-part problem that no single-reference check could."),
        ]),
        h2("9.2 Tried and not adopted"),
        table([["Idea", "Why it was dropped"],
               ["per-image adaptive board-colour model (clustering)", ("absorbed desaturated chip tops into the board; "
                "halved pixel F1")],
               ["splitting merged blobs", ("recovered 2 chips but added 6 false blobs: fragments of large false regions "
                "look like chips")],
               ["blob-level texture verification", ("real and false blobs had the same texture similarity (median 0.20 "
                "versus 0.23)")],
               ["colour-matched query inside the change score", "worse than using the original images"],
               ["sum of blob scores for has_change", "helped development, hurt validation"],
               ["6 instead of 3 extra references", "slightly worse: less similar photos add noise"],
               ["minimum rule for the two directions", "erased changes smaller than the search range"]], [6.2, 10.2]),
    ]


def limitations() -> list:
    return h1("10. Limitations and next steps") + [
        bullets([
            ("<b>Same-dataset pool.</b> The extra references come from the same public dataset as the hidden jury pairs "
            "(allowed by the rules for unmodified photos). If a jury pair's own source photo is in the pool, that pair "
            "is easier; the validation and test results are not affected because their sources are excluded."),
            "<b>Speed.</b> About 15 to 25 seconds per pair. Setting " + c("ref_pool_k=0") + " gives the "
            "single-reference program at 5 to 7 seconds per pair, with the round-2 accuracy.",
            ("<b>Hard cases.</b> Extreme zoomed-out views, self-occlusion of very tall parts (one camera sees a "
            "capacitor's side, the other only its top) and changes mostly hidden by an occluder can still be missed."),
            "<b>Thin changes.</b> The moved wire is removed on purpose by the opening that suppresses parallax strips.",
            ("<b>Approximate test data.</b> The generated sets imitate the organizers' perturbations; the jury set may be "
            "easier or harder. A further round of development should be measured on a freshly generated test set."),
            ("<b>One board.</b> The bare-board colour rule and the component sizes assume this green PCB at about this "
            "resolution."),
        ]),
        p("Possible next steps: a like-for-like measurement using the paper's protocol, a larger or more diverse "
          "pool, and a dedicated detector for thin changes such as wires."),
    ]


def appendix() -> list:
    files = [
        ("predict.py", "command line: run the pipeline on a manifest, write masks, JSON and debug panels"),
        ("evaluate.py", "command line: score predictions against ground truth"),
        ("tune.py", "command line: compare variants and tune thresholds on development + validation"),
        ("roi/config.py", "Config: every tunable setting, as one frozen dataclass"),
        ("roi/io.py", "manifest, image and mask reading and writing; DataError"),
        ("roi/pipeline.py", "orchestration: prepare_pair, prepare_extra_refs, compute_score, decide, process_pair"),
        ("roi/align.py", "stage 1: SIFT/RANSAC homography, retry, plausibility, ECC, warping, view scale"),
        ("roi/validity.py", "stage 2: black fill, occluders, glare, valid mask; bare-board colour rule"),
        ("roi/photometric.py", "stage 3: white balance, histogram matching, gradient correction"),
        ("roi/parallax.py", "stage 4: off-plane matches, epipole fit, parallax model, per-pixel search band"),
        ("roi/refpool.py", "stage 5: reference pool, thumbnails, retrieval"),
        ("roi/diff.py", "stage 6: lighting normalisation, patch statistics, constrained search, change score"),
        ("roi/postprocess.py", "stages 7 and 8: threshold, morphology, blob tests, has_change"),
        ("roi/metrics.py", "pixel and image-level metrics"),
        ("roi/evaluation.py", "per-pair scoring, aggregation, report formatting"),
        ("roi/debug.py", "the 2 x 2 debug panel"),
        ("tools/remote_zip.py, tools/fetch.py", "partial download of the public dataset via HTTP range requests"),
        ("tools/identify_sources.py", "find source photos of the organizer pairs, to exclude them"),
        ("tools/make_holdout.py", "generate validation/test pairs with measured perturbations"),
        ("tools/build_ref_pool.py", "build the extra-reference pool index"),
        ("tools/pools/", "pinned photo lists: test, validation, pool, corrupt"),
        ("tests/", ("49 tests: alignment, occlusion, colour matching, parallax geometry, search equivalence, blob "
                   "filters, retrieval, generator consistency, metrics, I/O")),
        ("docs/", "this document: make_figures.py (figures from the real pipeline) and build_explainer.py"),
    ]
    glossary = [
        ("homography", "3 x 3 matrix mapping points of one view of a plane to another view"),
        ("SIFT, RANSAC", "keypoint detector/descriptor; robust fitting that ignores wrong matches"),
        ("ECC", "enhanced correlation coefficient: intensity-based alignment refinement"),
        ("parallax", "apparent shift of objects at different heights between two viewpoints"),
        ("epipole", "the point that all parallax shifts point towards or away from"),
        ("ZNCC", "zero-mean normalised cross-correlation: patch similarity that ignores brightness and contrast"),
        ("morphological opening", "erosion then dilation: removes structures thinner than the kernel"),
        ("histogram matching", "remapping intensities so that one image's distribution matches another's"),
        ("IoU, F1", "overlap measures between predicted and true change areas (section 7)"),
    ]
    return h1("Appendix A: file map") + [
        table([["File", "Purpose"]] + [[c(f), d] for f, d in files], [5.4, 11.0]),
        Spacer(1, 10), Heading("Appendix B: glossary", 1),
        table([["Term", "Meaning"]] + [[t, d] for t, d in glossary], [4.4, 12.0]),
        Spacer(1, 10),
        Paragraph("Data credit: MPI-PCB Dataset, D. C. de Oliveira, B. T. Nassu, M. A. Wehrmeister (2023), CC BY 4.0, "
                  "https://doi.org/10.5281/zenodo.8213098. Figures show generated validation pairs derived from it.",
                  S["small"]),
    ]


def build() -> None:
    story = (title_page() + summary() + task() + core_idea() + stage_io() + stage_align() + stage_valid()
             + stage_colour() + stage_parallax() + stage_refs() + stage_score() + stage_blobs() + running()
             + config_ref() + metrics() + evaluation() + lessons() + limitations() + appendix())
    doc = Doc(str(OUT))
    doc.multiBuild(story)
    print("wrote", OUT)


if __name__ == "__main__":
    build()
