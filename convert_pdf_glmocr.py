from __future__ import annotations

import argparse
import base64
from dataclasses import dataclass
from difflib import SequenceMatcher
import math
import os
import re
import shutil
from pathlib import Path

import fitz
import requests


DEFAULT_MODEL = "glm-ocr:latest"
DEFAULT_FIGURE_MODEL = "gemma4:e4b"
DEFAULT_OLLAMA_HOST = "http://localhost:11434"
DEFAULT_DPI = 150
DEFAULT_MAX_EDGE = 1600
DEFAULT_TIMEOUT = 240
DEFAULT_FIGURE_TIMEOUT = 180
DEFAULT_VISUAL_POLICY = "auto"

OCR_PROMPT = """Text Recognition + Table Recognition:
convert this document page to clean Markdown only.

Rules:
- Preserve the original language of the page.
- Preserve reading order as much as possible.
- Convert tables to Markdown tables.
- Convert formulas to LaTeX when possible.
- Put code or pseudocode in fenced code blocks.
- Ignore images and drawings in this pass. Technical figures are handled separately.
- Ignore decorative or illustrative images, stock photos, generic icons, logos,
  visual metaphors, and non-essential memes.
- Do not output Markdown image syntax, placeholders, file names, or image references.
- Do not add introductions, comments, or summaries.
- If the page has no useful text, return an empty response."""

FIGURE_PROMPT = """Figure Recognition:
convert the useful visual figure in this image to Markdown text.

Rules:
- Focus on non-text structure first: diagrams, graphs, charts, Petri nets,
  automata, architecture drawings, process flows, UI screenshots, maps.
- Always describe arrows, directed edges, nodes, labels, colors, line styles,
  crossed-out or faded items, connectivity, states, tokens, and relationships.
- For each node, list its label. For each directed edge, write
  `<source> -> <target>` and add any timestamp, color, or "crossed out"
  annotation visible on the edge.
- For every arrow, identify the arrowhead (the filled triangle or wedge at
  one end of the line): that end is the TARGET, and the opposite end (no
  triangle) is the SOURCE. Inspect both ends of the line before writing the
  edge. For vertical arrows, look carefully at the top and the bottom: the
  arrowhead position determines direction (e.g. arrowhead on top means the
  bottom node points to the top node).
- Note when items appear faded, grayed-out, or visually de-emphasized — this
  often marks a removed or revoked element.
- Transcribe useful visible text labels that belong to the figure.
- Do not omit visible text, tables, or labels just because similar text may also
  appear elsewhere on the page.
- If some selectable PDF text is masked out, do not invent content hidden by masks.
- Ignore decorative backgrounds, stock photos, logos, generic icons, visual
  metaphors, and non-essential memes.
- Return Markdown text only.
- Do not output Markdown image syntax, placeholders, file names, or image references.
- If there is no useful visual information, return an empty response."""

FIGURE_CONTEXT_PROMPT = """Figure Recognition:
convert only the useful visual information in this image that is missing from
the existing OCR text below.

Existing OCR text for this PDF page:
---
{page_markdown}
---

Rules:
- Do not repeat bullet text, paragraphs, or labels already present in the
  existing OCR text above. Skip them entirely.
- Focus on the diagram, graph, chart, or schema in the image: describe nodes,
  arrows, directed edges, labels, colors, line styles, crossed-out or faded
  items, connectivity, states, tokens, and relationships.
- For each node, list its label. For each directed edge, write
  `<source> -> <target>` and add any timestamp, color, or "crossed out"
  annotation visible on the edge.
- For every arrow, identify the arrowhead (the filled triangle or wedge at
  one end of the line): that end is the TARGET, and the opposite end (no
  triangle) is the SOURCE. Inspect both ends of the line before writing the
  edge. For vertical arrows, look carefully at the top and the bottom: the
  arrowhead position determines direction (e.g. arrowhead on top means the
  bottom node points to the top node).
- For grant/revoke authorization graphs, describe each visible user node and
  each directed grant edge separately.
- Note when items appear faded, grayed-out, or visually de-emphasized — this
  often marks a removed or revoked element. Mark such items explicitly
  (for example "(faded)" or "(grayed out)").
- If two side-by-side diagrams show a before/after state, describe both states
  separately and explain what changed between them.
- Return Markdown text only.
- Do not output Markdown image syntax, placeholders, file names, or image references.
- If there is no useful missing visual information, return an empty response."""


@dataclass(frozen=True)
class VisualCandidate:
    rect: fitz.Rect
    source: str


@dataclass(frozen=True)
class RenderedFigure:
    png_bytes: bytes
    page_number: int
    index: int
    source: str


@dataclass(frozen=True)
class GraphNode:
    label: str
    rect: fitz.Rect


@dataclass(frozen=True)
class GraphEdge:
    source: str
    target: str
    timestamp: str
    crossed: bool
    center_y: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert PDF files to Markdown with GLM-OCR through Ollama."
    )
    parser.add_argument("pdfs", nargs="+", help="PDF files to convert")
    parser.add_argument(
        "-o",
        "--output",
        default="Output",
        help="Output directory. Default: Output",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("GLMOCR_MODEL", DEFAULT_MODEL),
        help=f"Ollama model name for the OCR text pass. Default: {DEFAULT_MODEL}",
    )
    parser.add_argument(
        "--figure-model",
        default=os.environ.get("GLMOCR_FIGURE_MODEL", DEFAULT_FIGURE_MODEL),
        help=(
            "Ollama model name for the figure recognition pass. A general-purpose "
            "vision model works best here because OCR-only models cannot describe "
            f"graph structure. Default: {DEFAULT_FIGURE_MODEL}"
        ),
    )
    parser.add_argument(
        "--ollama-host",
        default=os.environ.get("OLLAMA_HOST", DEFAULT_OLLAMA_HOST),
        help=f"Ollama host or /api/generate URL. Default: {DEFAULT_OLLAMA_HOST}",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=int(os.environ.get("GLMOCR_DPI", DEFAULT_DPI)),
        help=f"Rendering DPI for PDF pages. Default: {DEFAULT_DPI}",
    )
    parser.add_argument(
        "--max-edge",
        type=int,
        default=int(os.environ.get("GLMOCR_MAX_EDGE", DEFAULT_MAX_EDGE)),
        help=f"Maximum rendered page width/height in pixels. Default: {DEFAULT_MAX_EDGE}",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=int(os.environ.get("GLMOCR_TIMEOUT", DEFAULT_TIMEOUT)),
        help=f"Request timeout in seconds per page. Default: {DEFAULT_TIMEOUT}",
    )
    parser.add_argument(
        "--figure-timeout",
        type=int,
        default=int(os.environ.get("GLMOCR_FIGURE_TIMEOUT", DEFAULT_FIGURE_TIMEOUT)),
        help=(
            "Request timeout in seconds for the extra Figure Recognition pass. "
            f"Default: {DEFAULT_FIGURE_TIMEOUT}"
        ),
    )
    parser.add_argument(
        "--keep-page-images",
        action="store_true",
        help="Keep rendered page PNG files for debugging. They are not linked in Markdown.",
    )
    parser.add_argument(
        "--no-figure-recognition",
        action="store_true",
        help="Skip the extra Figure Recognition pass for technical diagrams.",
    )
    parser.add_argument(
        "--force-figure-recognition",
        action="store_true",
        help="Run the extra Figure Recognition pass on every page.",
    )
    parser.add_argument(
        "--visual-policy",
        choices=("auto", "always", "never"),
        default=os.environ.get("GLMOCR_VISUAL_POLICY", DEFAULT_VISUAL_POLICY),
        help=(
            "Transcribe useful non-decorative visual assets as Markdown text. "
            "Use auto, always, or never. Default: auto"
        ),
    )
    parser.add_argument(
        "--no-visual-text",
        dest="visual_policy",
        action="store_const",
        const="never",
        help="Do not transcribe detected visual figures as Markdown text.",
    )
    parser.add_argument(
        "--no-save-figures",
        dest="visual_policy",
        action="store_const",
        const="never",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--embed-page-images",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--no-embed-page-images",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    return parser.parse_args()


def ollama_generate_url(host_or_url: str) -> str:
    value = (host_or_url or DEFAULT_OLLAMA_HOST).strip()
    if not value.startswith(("http://", "https://")):
        value = f"http://{value}"

    value = value.rstrip("/")
    if value.endswith("/api/generate"):
        return value
    return f"{value}/api/generate"


def safe_output_name(pdf_path: Path) -> str:
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", pdf_path.stem)
    return name.strip(" .") or "document"


def page_render_matrix(page: fitz.Page, dpi: int, max_edge: int) -> fitz.Matrix:
    rect = page.rect
    zoom = dpi / 72.0
    if max_edge > 0:
        max_dimension = max(rect.width * zoom, rect.height * zoom)
        if max_dimension > max_edge:
            zoom *= max_edge / max_dimension

    return fitz.Matrix(zoom, zoom)


def mask_selectable_text(page: fitz.Page, pixmap: fitz.Pixmap, matrix: fitz.Matrix) -> None:
    rendered_rect = page.rect * matrix
    for block in page.get_text("blocks"):
        if len(block) >= 7 and block[6] != 0:
            continue
        if len(block) < 5 or not str(block[4]).strip():
            continue

        rect = fitz.Rect(block[:4]) * matrix
        rect.x0 -= rendered_rect.x0
        rect.x1 -= rendered_rect.x0
        rect.y0 -= rendered_rect.y0
        rect.y1 -= rendered_rect.y0
        rect.x0 -= 3
        rect.y0 -= 3
        rect.x1 += 3
        rect.y1 += 3

        irect = fitz.IRect(
            max(0, math.floor(rect.x0)),
            max(0, math.floor(rect.y0)),
            min(pixmap.width, math.ceil(rect.x1)),
            min(pixmap.height, math.ceil(rect.y1)),
        )
        if not irect.is_empty:
            pixmap.set_rect(irect, (255, 255, 255))


def render_page_png(
    page: fitz.Page,
    dpi: int,
    max_edge: int,
    mask_text: bool = False,
) -> tuple[bytes, int, int]:
    matrix = page_render_matrix(page, dpi, max_edge)
    pixmap = page.get_pixmap(matrix=matrix, alpha=False)
    if mask_text:
        mask_selectable_text(page, pixmap, matrix)
    return pixmap.tobytes("png"), pixmap.width, pixmap.height


def clean_ocr_markdown(markdown: str) -> str:
    markdown = remove_markdown_fence_wrappers(markdown)
    markdown = re.sub(r"(?is)```\s*(?:markdown|md)?\s*```", "", markdown)
    cleaned = re.sub(r"(?m)^\s*!\[[^\]]*\]\([^)]+\)\s*\r?\n?", "", markdown)
    cleaned = re.sub(
        r"(?im)^\s*(?:<image>|</image>|<figure>|</figure>|\[image\]|\[figure\]|"
        r"image placeholder|figure placeholder|placeholder)\s*\r?\n?",
        "",
        cleaned,
    )
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def remove_markdown_fence_wrappers(markdown: str) -> str:
    lines: list[str] = []
    inside_markdown_wrapper = False
    for line in markdown.splitlines():
        stripped = line.strip().lower()
        if stripped in {"```markdown", "```md"}:
            inside_markdown_wrapper = True
            continue
        if inside_markdown_wrapper and stripped == "```":
            inside_markdown_wrapper = False
            continue
        lines.append(line)
    return "\n".join(lines)


def color_is_dark(color: tuple[float, ...] | None) -> bool:
    if not color:
        return False
    return sum(color[:3]) / min(3, len(color)) < 0.35


def color_is_red(color: tuple[float, ...] | None) -> bool:
    if not color or len(color) < 3:
        return False
    return color[0] > 0.75 and color[1] < 0.25 and color[2] < 0.25


def is_decorative_edge_shape(rect: fitz.Rect, page_rect: fitz.Rect) -> bool:
    page_area = page_rect.width * page_rect.height
    area = rect.width * rect.height
    if page_area <= 0:
        return True
    touches_edge = (
        rect.x0 <= page_rect.x0 + page_rect.width * 0.03
        or rect.x1 >= page_rect.x1 - page_rect.width * 0.03
        or rect.y0 <= page_rect.y0 + page_rect.height * 0.03
        or rect.y1 >= page_rect.y1 - page_rect.height * 0.03
    )
    return touches_edge and area / page_area > 0.04


def rect_area_ratio(rect: fitz.Rect, page_rect: fitz.Rect) -> float:
    page_area = page_rect.width * page_rect.height
    if page_area <= 0:
        return 0
    return max(0, rect.width) * max(0, rect.height) / page_area


def expand_rect(rect: fitz.Rect, page_rect: fitz.Rect, padding: float) -> fitz.Rect:
    return fitz.Rect(
        max(page_rect.x0, rect.x0 - padding),
        max(page_rect.y0, rect.y0 - padding),
        min(page_rect.x1, rect.x1 + padding),
        min(page_rect.y1, rect.y1 + padding),
    )


def intersection_area(rect_a: fitz.Rect, rect_b: fitz.Rect) -> float:
    overlap = fitz.Rect(rect_a)
    overlap.intersect(rect_b)
    if overlap.is_empty:
        return 0
    return max(0, overlap.width) * max(0, overlap.height)


def overlap_ratio(rect_a: fitz.Rect, rect_b: fitz.Rect) -> float:
    overlap_area = intersection_area(rect_a, rect_b)
    if overlap_area <= 0:
        return 0

    area_a = max(0, rect_a.width) * max(0, rect_a.height)
    area_b = max(0, rect_b.width) * max(0, rect_b.height)
    smaller_area = min(area_a, area_b)
    if smaller_area <= 0:
        return 0
    return overlap_area / smaller_area


def is_useful_image_rect(rect: fitz.Rect, page_rect: fitz.Rect, policy: str) -> bool:
    if rect.is_empty:
        return False

    area_ratio = rect_area_ratio(rect, page_rect)
    min_area = 0.005 if policy == "always" else 0.012
    max_area = 0.9 if policy == "always" else 0.75
    if not (min_area <= area_ratio <= max_area):
        return False

    min_width = page_rect.width * (0.04 if policy == "always" else 0.08)
    min_height = page_rect.height * (0.04 if policy == "always" else 0.08)
    if rect.width < min_width or rect.height < min_height:
        return False

    return not is_decorative_edge_shape(rect, page_rect)


def is_useful_drawing_rect(rect: fitz.Rect, page_rect: fitz.Rect, drawing: dict) -> bool:
    if rect.is_empty or rect.width < 1 or rect.height < 1:
        return False

    area_ratio = rect_area_ratio(rect, page_rect)
    if not (0.00005 <= area_ratio <= 0.45):
        return False
    if is_decorative_edge_shape(rect, page_rect):
        return False

    stroke_dark = color_is_dark(drawing.get("color"))
    fill_dark = color_is_dark(drawing.get("fill"))
    has_stroke = drawing.get("color") is not None
    stroke_width = float(drawing.get("width") or 0)
    return stroke_dark or fill_dark or (has_stroke and stroke_width <= 2.5)


def collect_visual_candidates(page: fitz.Page, policy: str) -> list[VisualCandidate]:
    if policy == "never":
        return []

    page_rect = page.rect
    page_area = page_rect.width * page_rect.height
    if page_area <= 0:
        return []

    candidates: list[VisualCandidate] = []
    for image in page.get_images(full=True):
        try:
            for rect in page.get_image_rects(image[0]):
                rect = fitz.Rect(rect)
                if is_useful_image_rect(rect, page_rect, policy):
                    candidates.append(VisualCandidate(rect=rect, source="image"))
        except Exception:
            continue

    drawing_rects: list[fitz.Rect] = []
    for drawing in page.get_drawings():
        rect = fitz.Rect(drawing.get("rect"))
        if is_useful_drawing_rect(rect, page_rect, drawing):
            drawing_rects.append(rect)

    if len(drawing_rects) >= 3:
        union = fitz.Rect(drawing_rects[0])
        for rect in drawing_rects[1:]:
            union |= rect

        union_ratio = rect_area_ratio(union, page_rect)
        overlaps_image = any(
            candidate.source == "image" and overlap_ratio(union, candidate.rect) > 0.6
            for candidate in candidates
        )
        if 0.02 <= union_ratio <= 0.75 and not overlaps_image:
            candidates.append(VisualCandidate(rect=union, source="drawing"))

    unique: list[VisualCandidate] = []
    for candidate in sorted(candidates, key=lambda item: (item.rect.y0, item.rect.x0)):
        if any(overlap_ratio(candidate.rect, existing.rect) > 0.9 for existing in unique):
            continue
        unique.append(candidate)
    return unique


def render_visual_candidates(
    page: fitz.Page,
    page_number: int,
    dpi: int,
    candidates: list[VisualCandidate],
    debug_dir: Path | None = None,
) -> list[RenderedFigure]:
    rendered: list[RenderedFigure] = []
    if not candidates:
        return rendered

    figure_dpi = max(dpi, 200)
    matrix = fitz.Matrix(figure_dpi / 72.0, figure_dpi / 72.0)
    for index, candidate in enumerate(candidates, start=1):
        clip = expand_rect(candidate.rect, page.rect, padding=6)
        if clip.is_empty:
            continue

        pixmap = page.get_pixmap(matrix=matrix, clip=clip, alpha=False)
        if debug_dir is not None:
            debug_dir.mkdir(parents=True, exist_ok=True)
            pixmap.save(
                str(debug_dir / f"figure_crop_{page_number:04d}_{index:02d}.png")
            )
        rendered.append(
            RenderedFigure(
                png_bytes=pixmap.tobytes("png"),
                page_number=page_number,
                index=len(rendered) + 1,
                source=candidate.source,
            )
        )
    return rendered


def join_markdown_blocks(*blocks: str) -> str:
    return "\n\n".join(block.strip() for block in blocks if block and block.strip())


def point_rect_distance(point: fitz.Point, rect: fitz.Rect) -> float:
    dx = max(rect.x0 - point.x, 0, point.x - rect.x1)
    dy = max(rect.y0 - point.y, 0, point.y - rect.y1)
    return math.hypot(dx, dy)


def point_segment_distance(point: fitz.Point, start: fitz.Point, end: fitz.Point) -> float:
    vx = end.x - start.x
    vy = end.y - start.y
    length_sq = vx * vx + vy * vy
    if length_sq <= 0:
        return math.hypot(point.x - start.x, point.y - start.y)

    t = ((point.x - start.x) * vx + (point.y - start.y) * vy) / length_sq
    t = max(0, min(1, t))
    projected = fitz.Point(start.x + t * vx, start.y + t * vy)
    return math.hypot(point.x - projected.x, point.y - projected.y)


def point_segment_projection(
    point: fitz.Point,
    start: fitz.Point,
    end: fitz.Point,
) -> float:
    vx = end.x - start.x
    vy = end.y - start.y
    length_sq = vx * vx + vy * vy
    if length_sq <= 0:
        return 0
    return ((point.x - start.x) * vx + (point.y - start.y) * vy) / length_sq


def drawing_points(drawing: dict) -> list[fitz.Point]:
    points: list[fitz.Point] = []
    for item in drawing.get("items") or []:
        if item[0] == "l":
            points.extend([fitz.Point(item[1]), fitz.Point(item[2])])
        elif item[0] == "re":
            rect = fitz.Rect(item[1])
            points.extend(
                [
                    fitz.Point(rect.x0, rect.y0),
                    fitz.Point(rect.x1, rect.y0),
                    fitz.Point(rect.x1, rect.y1),
                    fitz.Point(rect.x0, rect.y1),
                ]
            )
        elif item[0] == "c":
            points.extend(fitz.Point(point) for point in item[1:5])
    return points


def arrow_axis(drawing: dict) -> tuple[fitz.Point, fitz.Point] | None:
    items = drawing.get("items") or []
    if not items:
        return None

    first = items[0]
    if first[0] == "l":
        start = fitz.Point(first[1])
        rough_end = fitz.Point(first[2])
    elif first[0] == "re":
        rect = fitz.Rect(first[1])
        if rect.width >= rect.height:
            start = fitz.Point(rect.x0, (rect.y0 + rect.y1) / 2)
            rough_end = fitz.Point(rect.x1, (rect.y0 + rect.y1) / 2)
        else:
            start = fitz.Point((rect.x0 + rect.x1) / 2, rect.y0)
            rough_end = fitz.Point((rect.x0 + rect.x1) / 2, rect.y1)
    else:
        line_item = next((item for item in items if item[0] == "l"), None)
        if not line_item:
            return None
        start = fitz.Point(line_item[1])
        rough_end = fitz.Point(line_item[2])

    vx = rough_end.x - start.x
    vy = rough_end.y - start.y
    length = math.hypot(vx, vy)
    if length <= 0:
        return None

    ux = vx / length
    uy = vy / length
    points = drawing_points(drawing)
    if not points:
        return None

    tail = min(points, key=lambda point: point.x * ux + point.y * uy)
    tip = max(points, key=lambda point: point.x * ux + point.y * uy)
    return tail, tip


def words_for_rect(words: list[tuple], rect: fitz.Rect) -> str:
    expanded = fitz.Rect(rect)
    expanded.x0 -= 2
    expanded.y0 -= 2
    expanded.x1 += 2
    expanded.y1 += 2

    selected: list[tuple[float, float, str]] = []
    for word in words:
        x0, y0, x1, y1, text, *_ = word
        center = fitz.Point((x0 + x1) / 2, (y0 + y1) / 2)
        if center in expanded:
            selected.append((y0, x0, str(text)))

    selected.sort()
    return " ".join(text for _, _, text in selected).strip()


def collect_graph_nodes(page: fitz.Page, visual_rect: fitz.Rect) -> list[GraphNode]:
    words = page.get_text("words")
    nodes: list[GraphNode] = []
    for drawing in page.get_drawings():
        rect = fitz.Rect(drawing.get("rect"))
        if rect.is_empty or not rect.intersects(visual_rect):
            continue
        if drawing.get("type") != "s" or not color_is_dark(drawing.get("color")):
            continue
        if not (24 <= rect.width <= 130 and 18 <= rect.height <= 85):
            continue
        if not any(item[0] == "c" for item in drawing.get("items") or []):
            continue

        label = words_for_rect(words, rect)
        if not label or label.isdigit():
            continue
        nodes.append(GraphNode(label=label, rect=rect))
    return nodes


def nearest_node_label(point: fitz.Point, nodes: list[GraphNode]) -> str:
    if not nodes:
        return ""
    node = min(nodes, key=lambda item: point_rect_distance(point, item.rect))
    if point_rect_distance(point, node.rect) > 45:
        return ""
    return node.label


def edge_timestamp(
    page: fitz.Page,
    start: fitz.Point,
    end: fitz.Point,
    nodes: list[GraphNode],
) -> str:
    best_text = ""
    best_distance = 9999.0
    for word in page.get_text("words"):
        x0, y0, x1, y1, text, *_ = word
        text = str(text).strip()
        if not text.isdigit():
            continue

        center = fitz.Point((x0 + x1) / 2, (y0 + y1) / 2)
        if any(center in node.rect for node in nodes):
            continue

        distance = point_segment_distance(center, start, end)
        if distance < best_distance:
            best_distance = distance
            best_text = text

    return best_text if best_distance <= 34 else ""


def segments_distance(
    start_a: fitz.Point,
    end_a: fitz.Point,
    start_b: fitz.Point,
    end_b: fitz.Point,
) -> float:
    return min(
        point_segment_distance(start_a, start_b, end_b),
        point_segment_distance(end_a, start_b, end_b),
        point_segment_distance(start_b, start_a, end_a),
        point_segment_distance(end_b, start_a, end_a),
    )


def arrow_is_crossed(start: fitz.Point, end: fitz.Point, drawings: list[dict]) -> bool:
    for drawing in drawings:
        if not color_is_red(drawing.get("color")):
            continue
        for item in drawing.get("items") or []:
            if item[0] != "l":
                continue
            red_start = fitz.Point(item[1])
            red_end = fitz.Point(item[2])
            red_midpoint = fitz.Point(
                (red_start.x + red_end.x) / 2,
                (red_start.y + red_end.y) / 2,
            )
            projection = point_segment_projection(red_midpoint, start, end)
            if (
                0.15 <= projection <= 0.85
                and point_segment_distance(red_midpoint, start, end) <= 12
                and segments_distance(start, end, red_start, red_end) <= 16
            ):
                return True
    return False


def collect_graph_edges(page: fitz.Page, visual_rect: fitz.Rect, nodes: list[GraphNode]) -> list[GraphEdge]:
    drawings = page.get_drawings()
    edges: list[GraphEdge] = []
    seen: set[tuple[str, str, str, bool, int]] = set()
    for drawing in drawings:
        rect = fitz.Rect(drawing.get("rect"))
        if rect.is_empty or not rect.intersects(visual_rect):
            continue
        if drawing.get("type") != "f" or not color_is_dark(drawing.get("fill")):
            continue
        if rect_area_ratio(rect, page.rect) > 0.06:
            continue

        axis = arrow_axis(drawing)
        if not axis:
            continue

        start, end = axis
        source = nearest_node_label(start, nodes)
        target = nearest_node_label(end, nodes)
        if not source or not target or source == target:
            continue

        timestamp = edge_timestamp(page, start, end, nodes)
        crossed = arrow_is_crossed(start, end, drawings)
        center_y = (start.y + end.y) / 2
        key = (source, target, timestamp, crossed, round(center_y / 10))
        if key in seen:
            continue
        seen.add(key)
        edges.append(
            GraphEdge(
                source=source,
                target=target,
                timestamp=timestamp,
                crossed=crossed,
                center_y=center_y,
            )
        )
    return edges


def format_graph_edges(edges: list[GraphEdge]) -> str:
    if not edges:
        return ""

    edges = sorted(edges, key=lambda edge: (edge.center_y, edge.source, edge.target))
    centers = sorted(edge.center_y for edge in edges)
    split_at: float | None = None
    if len(centers) >= 4:
        gaps = [(centers[index + 1] - centers[index], index) for index in range(len(centers) - 1)]
        largest_gap, gap_index = max(gaps, default=(0, 0))
        if largest_gap >= 55:
            split_at = (centers[gap_index] + centers[gap_index + 1]) / 2

    groups: list[tuple[str, list[GraphEdge]]]
    if split_at is None:
        groups = [("Grafo", edges)]
    else:
        groups = [
            ("Grafo superiore", [edge for edge in edges if edge.center_y <= split_at]),
            ("Grafo inferiore", [edge for edge in edges if edge.center_y > split_at]),
        ]

    parts: list[str] = []
    for title, group_edges in groups:
        if not group_edges:
            continue
        parts.append(f"{title}:")
        for edge in group_edges:
            details: list[str] = []
            if edge.timestamp:
                details.append(f"timestamp {edge.timestamp}")
            if edge.crossed:
                details.append("arco barrato in rosso")
            suffix = f" ({', '.join(details)})" if details else ""
            parts.append(f"- {edge.source} -> {edge.target}{suffix}")
        parts.append("")
    return "\n".join(parts).strip()


def describe_vector_graph(page: fitz.Page) -> str:
    visual_candidates = collect_visual_candidates(page, "auto")
    if not visual_candidates:
        return ""

    descriptions: list[str] = []
    for candidate in visual_candidates:
        if candidate.source != "drawing":
            continue
        nodes = collect_graph_nodes(page, candidate.rect)
        if len(nodes) < 2:
            continue
        edges = collect_graph_edges(page, candidate.rect, nodes)
        if not edges:
            continue
        graph_text = format_graph_edges(edges)
        if graph_text:
            descriptions.append(graph_text)
    return "\n\n".join(descriptions).strip()


def has_substantial_nontext_visual(page: fitz.Page) -> bool:
    page_rect = page.rect
    page_area = page_rect.width * page_rect.height
    if page_area <= 0:
        return False

    detected_candidates = collect_visual_candidates(page, "auto")
    if detected_candidates:
        return True

    candidate_rects: list[fitz.Rect] = []
    for drawing in page.get_drawings():
        rect = fitz.Rect(drawing.get("rect"))
        if rect.is_empty:
            continue

        area_ratio = (rect.width * rect.height) / page_area
        if area_ratio < 0.00008:
            continue
        if area_ratio > 0.35:
            continue
        if is_decorative_edge_shape(rect, page_rect):
            continue

        stroke_dark = color_is_dark(drawing.get("color"))
        fill_dark = color_is_dark(drawing.get("fill"))
        has_stroke = drawing.get("color") is not None
        stroke_width = float(drawing.get("width") or 0)

        if not (stroke_dark or fill_dark or (has_stroke and stroke_width <= 2.5)):
            continue
        candidate_rects.append(rect)

    for image in page.get_images(full=True):
        try:
            for rect in page.get_image_rects(image[0]):
                area_ratio = (rect.width * rect.height) / page_area
                if 0.01 <= area_ratio <= 0.5 and not is_decorative_edge_shape(rect, page_rect):
                    candidate_rects.append(rect)
        except Exception:
            continue

    if len(candidate_rects) < 3:
        return False

    union = fitz.Rect(candidate_rects[0])
    for rect in candidate_rects[1:]:
        union |= rect

    union_ratio = (union.width * union.height) / page_area
    return len(candidate_rects) >= 8 or union_ratio >= 0.05


def normalize_for_compare(markdown: str) -> str:
    normalized = re.sub(r"[\W_]+", " ", markdown.lower(), flags=re.UNICODE)
    return re.sub(r"\s+", " ", normalized).strip()


def is_unhelpful_figure_response(markdown: str) -> bool:
    normalized = normalize_for_compare(markdown)
    if not normalized:
        return True

    empty_responses = {
        "none",
        "empty",
        "no useful figure",
        "no useful figures",
        "no useful visual information",
        "no missing figure information",
        "no additional figure information",
        "not applicable",
        "n a",
    }
    return normalized in empty_responses


def is_duplicate_response(candidate: str, existing: str) -> bool:
    candidate_norm = normalize_for_compare(candidate)
    existing_norm = normalize_for_compare(existing)
    if not candidate_norm or not existing_norm:
        return False
    if candidate_norm in existing_norm:
        return True
    return SequenceMatcher(None, candidate_norm, existing_norm).ratio() >= 0.85


def remove_duplicate_lines(candidate: str, existing: str) -> str:
    existing_norm = normalize_for_compare(existing)
    if not existing_norm:
        return candidate.strip()

    kept_lines: list[str] = []
    previous_blank = False
    for line in candidate.splitlines():
        normalized_line = normalize_for_compare(line)
        is_blank = not normalized_line
        is_existing_line = (
            len(normalized_line) >= 8
            and normalized_line in existing_norm
        )

        if is_existing_line:
            continue
        if is_blank:
            if kept_lines and not previous_blank:
                kept_lines.append("")
            previous_blank = True
            continue

        kept_lines.append(line)
        previous_blank = False

    cleaned = "\n".join(kept_lines).strip()
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned


def dedupe_figure_text(text: str) -> str:
    seen_edges: set[tuple[str, str]] = set()
    seen_line_norms: list[str] = []
    output: list[str] = []
    prev_blank = False

    for line in text.splitlines():
        bare = re.sub(r"^[\s*\-#>]+", "", line).strip()
        bare = re.sub(r"\*+", "", bare).strip()

        edge_match = re.match(r"^(.+?)\s*->\s*(.+?)(?:\s*[\(\[].*)?$", bare)
        if edge_match:
            src = normalize_for_compare(edge_match.group(1))
            tgt = normalize_for_compare(edge_match.group(2))
            if not src or not tgt:
                output.append(line)
                prev_blank = False
                continue
            key = (src, tgt)
            if key in seen_edges:
                continue
            seen_edges.add(key)
            output.append(line)
            prev_blank = False
            continue

        norm = normalize_for_compare(bare)
        if not norm:
            if output and not prev_blank:
                output.append("")
            prev_blank = True
            continue

        is_dup = any(
            norm == prev
            or (len(norm) >= 6 and (norm in prev or prev in norm))
            or SequenceMatcher(None, norm, prev).ratio() >= 0.92
            for prev in seen_line_norms
        )
        if is_dup:
            continue

        seen_line_norms.append(norm)
        output.append(line)
        prev_blank = False

    result = "\n".join(output)
    result = re.sub(r"\n{3,}", "\n\n", result)
    return result.strip()


def build_figure_prompt(page_markdown: str) -> str:
    context = page_markdown.strip()
    if not context:
        return FIGURE_PROMPT
    if len(context) > 3500:
        context = context[:3500].rsplit("\n", 1)[0].strip()
    return FIGURE_CONTEXT_PROMPT.format(page_markdown=context)


def ollama_image_prompt(
    session: requests.Session,
    api_url: str,
    model: str,
    prompt: str,
    png_bytes: bytes,
    timeout: int,
) -> str:
    image_base64 = base64.b64encode(png_bytes).decode("ascii")
    payload = {
        "model": model,
        "prompt": prompt,
        "images": [image_base64],
        "stream": False,
        "options": {"temperature": 0},
    }

    response = session.post(api_url, json=payload, timeout=timeout)
    response.raise_for_status()
    data = response.json()
    return clean_ocr_markdown(str(data.get("response", "")))


def ocr_page(
    session: requests.Session,
    api_url: str,
    model: str,
    png_bytes: bytes,
    timeout: int,
) -> str:
    return ollama_image_prompt(session, api_url, model, OCR_PROMPT, png_bytes, timeout)


def recognize_missing_figures(
    session: requests.Session,
    api_url: str,
    model: str,
    png_bytes: bytes,
    page_markdown: str,
    timeout: int,
) -> str:
    figure_markdown = ollama_image_prompt(
        session, api_url, model, build_figure_prompt(page_markdown), png_bytes, timeout
    )
    if is_unhelpful_figure_response(figure_markdown):
        return ""
    figure_markdown = remove_duplicate_lines(figure_markdown, page_markdown)
    if is_unhelpful_figure_response(figure_markdown):
        return ""
    if is_duplicate_response(figure_markdown, page_markdown):
        return ""
    return figure_markdown


def recognize_rendered_figure(
    session: requests.Session,
    api_url: str,
    model: str,
    png_bytes: bytes,
    timeout: int,
    page_markdown: str = "",
) -> str:
    prompt = build_figure_prompt(page_markdown) if page_markdown.strip() else FIGURE_PROMPT
    figure_markdown = ollama_image_prompt(
        session, api_url, model, prompt, png_bytes, timeout
    )
    if is_unhelpful_figure_response(figure_markdown):
        return ""
    if page_markdown.strip():
        figure_markdown = remove_duplicate_lines(figure_markdown, page_markdown)
        if is_unhelpful_figure_response(figure_markdown):
            return ""
        if is_duplicate_response(figure_markdown, page_markdown):
            return ""
    return figure_markdown


def recognize_rendered_figures(
    session: requests.Session,
    api_url: str,
    model: str,
    figures: list[RenderedFigure],
    timeout: int,
    page_markdown: str = "",
) -> str:
    figure_texts: list[str] = []
    for figure in figures:
        figure_markdown = recognize_rendered_figure(
            session=session,
            api_url=api_url,
            model=model,
            png_bytes=figure.png_bytes,
            timeout=timeout,
            page_markdown=page_markdown,
        )
        if not figure_markdown:
            continue
        existing_figures = "\n\n".join(figure_texts)
        if existing_figures:
            figure_markdown = remove_duplicate_lines(figure_markdown, existing_figures)
            if not figure_markdown.strip():
                continue
            if is_duplicate_response(figure_markdown, existing_figures):
                continue
        figure_texts.append(figure_markdown)
    return "\n\n".join(figure_texts).strip()


def write_markdown(
    output_path: Path,
    pdf_path: Path,
    model: str,
    page_results: list[str],
    figure_model: str = "",
) -> None:
    title = pdf_path.stem.strip() or "Documento"
    parts = [
        f"# {title}",
        "",
        f"_Source: `{pdf_path.name}`_",
        f"_OCR model: `{model}`_",
    ]
    if figure_model and figure_model != model:
        parts.append(f"_Figure model: `{figure_model}`_")
    parts.append("")

    for index, page_text in enumerate(page_results, start=1):
        if index > 1:
            parts.extend(["", "---", ""])
        parts.append(f"<!-- Page {index} -->")
        parts.append("")
        parts.append(page_text.strip() if page_text.strip() else "_Pagina senza testo OCR._")

    output_path.write_text("\n".join(parts).rstrip() + "\n", encoding="utf-8")


def convert_pdf(
    session: requests.Session,
    pdf_path: Path,
    output_root: Path,
    api_url: str,
    model: str,
    figure_model: str,
    dpi: int,
    max_edge: int,
    timeout: int,
    figure_timeout: int,
    keep_page_images: bool,
    figure_recognition: bool,
    force_figure_recognition: bool,
    visual_policy: str,
) -> bool:
    if not pdf_path.exists():
        print(f"[ERRORE] File non trovato: {pdf_path}")
        return False

    document_name = safe_output_name(pdf_path)
    document_dir = output_root / document_name
    document_dir.mkdir(parents=True, exist_ok=True)

    legacy_page_image_dir = document_dir / "pages"
    if legacy_page_image_dir.exists():
        shutil.rmtree(legacy_page_image_dir)

    page_image_dir = document_dir / "page_renders"
    if page_image_dir.exists():
        shutil.rmtree(page_image_dir)
    if keep_page_images:
        page_image_dir.mkdir(parents=True, exist_ok=True)

    legacy_image_dir = document_dir / "images"
    if legacy_image_dir.exists():
        shutil.rmtree(legacy_image_dir)

    print(f"[INFO] Apertura PDF: {pdf_path}")
    try:
        document = fitz.open(pdf_path)
    except Exception as exc:
        print(f"[ERRORE] Impossibile aprire il PDF: {exc}")
        return False

    if document.page_count == 0:
        print("[ERRORE] Il PDF non contiene pagine.")
        document.close()
        return False

    page_results: list[str] = []
    ok = True

    try:
        for page_index in range(document.page_count):
            page_number = page_index + 1
            print(f"[OCR] Pagina {page_number}/{document.page_count}: rendering...", end=" ")
            page = document.load_page(page_index)
            png_bytes, image_width, image_height = render_page_png(page, dpi, max_edge)
            image_mb = len(png_bytes) / (1024 * 1024)
            print(
                f"{image_width}x{image_height}, {image_mb:.2f} MB. "
                f"Invio a GLM-OCR (timeout {timeout}s)...",
                end=" ",
                flush=True,
            )

            if keep_page_images:
                image_path = page_image_dir / f"page_{page_number:04d}.png"
                image_path.write_bytes(png_bytes)

            rendered_figures: list[RenderedFigure] = []
            visual_status = ""
            if visual_policy != "never":
                try:
                    visual_candidates = collect_visual_candidates(page, visual_policy)
                    rendered_figures = render_visual_candidates(
                        page=page,
                        page_number=page_number,
                        dpi=dpi,
                        candidates=visual_candidates,
                        debug_dir=page_image_dir if keep_page_images else None,
                    )
                    if rendered_figures:
                        visual_status = f"figure rilevate ({len(rendered_figures)})"
                except Exception as exc:
                    visual_status = f"rilevamento figure saltato: {exc}"

            try:
                page_text = ocr_page(session, api_url, model, png_bytes, timeout)
                status_parts = [f"OCR ok ({len(page_text)} caratteri)"]
                if visual_status:
                    status_parts.append(visual_status)

                run_figure_pass = (
                    figure_recognition
                    and visual_policy != "never"
                    and (
                        force_figure_recognition
                        or bool(rendered_figures)
                        or has_substantial_nontext_visual(page)
                    )
                )

                if run_figure_pass:
                    deterministic_figure_text = describe_vector_graph(page)
                    try:
                        if rendered_figures:
                            figure_text = recognize_rendered_figures(
                                session=session,
                                api_url=api_url,
                                model=figure_model,
                                figures=rendered_figures,
                                timeout=figure_timeout,
                                page_markdown=page_text,
                            )
                        else:
                            figure_png_bytes, _, _ = render_page_png(
                                page, dpi, max_edge, mask_text=True
                            )
                            if keep_page_images:
                                figure_image_path = page_image_dir / f"figure_{page_number:04d}.png"
                                figure_image_path.write_bytes(figure_png_bytes)
                            figure_text = recognize_missing_figures(
                                session=session,
                                api_url=api_url,
                                model=figure_model,
                                png_bytes=figure_png_bytes,
                                page_markdown=page_text,
                                timeout=figure_timeout,
                            )
                        deterministic_figure_text = remove_duplicate_lines(
                            deterministic_figure_text,
                            join_markdown_blocks(page_text, figure_text),
                        )
                        if deterministic_figure_text and not is_duplicate_response(
                            deterministic_figure_text,
                            join_markdown_blocks(page_text, figure_text),
                        ):
                            figure_text = join_markdown_blocks(
                                figure_text,
                                deterministic_figure_text,
                            )
                        if figure_text:
                            figure_text = dedupe_figure_text(figure_text)
                        if figure_text:
                            page_text = join_markdown_blocks(
                                page_text,
                                f"**Contenuto figure**\n\n{figure_text}",
                            )
                            status_parts.append(f"figure ok ({len(figure_text)} caratteri)")
                        else:
                            status_parts.append("nessuna figura utile extra")
                    except Exception as exc:
                        deterministic_figure_text = remove_duplicate_lines(
                            deterministic_figure_text,
                            page_text,
                        )
                        if deterministic_figure_text:
                            deterministic_figure_text = dedupe_figure_text(deterministic_figure_text)
                        if deterministic_figure_text:
                            page_text = join_markdown_blocks(
                                page_text,
                                f"**Contenuto figure**\n\n{deterministic_figure_text}",
                            )
                            status_parts.append(
                                f"figure fallback ok ({len(deterministic_figure_text)} caratteri)"
                            )
                        else:
                            status_parts.append(f"figure saltata: {exc}")
                elif figure_recognition:
                    status_parts.append("figure saltata: nessun diagramma non selezionabile rilevato")

                page_results.append(page_text)
                write_markdown(document_dir / f"{document_name}.md", pdf_path, model, page_results, figure_model)
                print(". ".join(status_parts) + ".")
            except Exception as exc:
                ok = False
                message = f"OCR fallito per pagina {page_number}: {exc}"
                page_results.append(f"<!-- {message} -->")
                write_markdown(document_dir / f"{document_name}.md", pdf_path, model, page_results, figure_model)
                print(f"fallita. {exc}")
    finally:
        document.close()

    output_path = document_dir / f"{document_name}.md"
    write_markdown(output_path, pdf_path, model, page_results, figure_model)
    print(f"[OK] Markdown salvato in: {output_path}")
    return ok


def main() -> int:
    args = parse_args()

    if args.embed_page_images:
        args.visual_policy = "always"
    if args.no_embed_page_images:
        args.visual_policy = "never"

    if args.dpi < 72:
        print("[ERRORE] --dpi deve essere almeno 72.")
        return 2
    if args.max_edge and args.max_edge < 512:
        print("[ERRORE] --max-edge deve essere almeno 512, oppure 0 per disattivarlo.")
        return 2
    if args.figure_timeout < 30:
        print("[ERRORE] --figure-timeout deve essere almeno 30.")
        return 2
    if args.no_figure_recognition and args.force_figure_recognition:
        print("[ERRORE] Usa solo una tra --no-figure-recognition e --force-figure-recognition.")
        return 2
    if args.visual_policy not in {"auto", "always", "never"}:
        print("[ERRORE] --visual-policy deve essere auto, always o never.")
        return 2

    output_root = Path(args.output).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    api_url = ollama_generate_url(args.ollama_host)
    print("===================================================")
    print("[GLM-OCR] Conversione PDF in Markdown via Ollama")
    print(f"[GLM-OCR] Endpoint: {api_url}")
    print(f"[GLM-OCR] Modello OCR: {args.model}")
    print(f"[GLM-OCR] Modello figure: {args.figure_model}")
    print(f"[GLM-OCR] DPI rendering: {args.dpi}")
    print(f"[GLM-OCR] Lato massimo pagina: {args.max_edge if args.max_edge else 'disattivato'} px")
    print(
        "[GLM-OCR] Figure recognition: "
        f"{'no' if args.no_figure_recognition else 'auto, su render senza testo selezionabile'}"
    )
    print(f"[GLM-OCR] Trascrizione figure utili: {args.visual_policy}")
    print(f"[GLM-OCR] Salva render pagina debug: {'si' if args.keep_page_images else 'no'}")
    print(f"[GLM-OCR] Timeout per pagina: {args.timeout}s")
    print(f"[GLM-OCR] Timeout figure: {args.figure_timeout}s")
    print("===================================================")

    all_ok = True
    with requests.Session() as session:
        for pdf in args.pdfs:
            print()
            if not convert_pdf(
                session=session,
                pdf_path=Path(pdf).expanduser().resolve(),
                output_root=output_root,
                api_url=api_url,
                model=args.model,
                figure_model=args.figure_model,
                dpi=args.dpi,
                max_edge=args.max_edge,
                timeout=args.timeout,
                figure_timeout=args.figure_timeout,
                keep_page_images=args.keep_page_images,
                figure_recognition=not args.no_figure_recognition,
                force_figure_recognition=args.force_figure_recognition,
                visual_policy=args.visual_policy,
            ):
                all_ok = False

    print()
    print("===================================================")
    if all_ok:
        print("[COMPLETATO] Conversione terminata.")
    else:
        print("[AVVISO] Conversione terminata con errori su uno o piu' file/pagine.")
    print("===================================================")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
