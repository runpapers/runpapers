# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "reportlab>=4.0",
#   "pillow>=10.0",
#   "fonttools>=4.40",
#   "pypdf>=4.0",
#   "svglib>=1.5",
# ]
# ///
"""Deterministic PEP 723 PDF renderer for `rp figures` and `rp release build`.

Invoked by `src/runpapers/figures.py` via `uv run --script`:
    _pdf_builder.py <manifest.json> <out.pdf> <meta.json>
"""
import contextlib
import hashlib
import io
import json
import math
import os
import shutil
import sys
import tempfile
from pathlib import Path

from fontTools.ttLib import TTFont as FTFont
from fontTools.varLib.instancer import instantiateVariableFont
from PIL import Image, UnidentifiedImageError
from pypdf import PdfReader, PdfWriter, Transformation
from pypdf.generic import ArrayObject, ByteStringObject
from reportlab.graphics import renderPDF
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from svglib.svglib import svg2rlg

PORTRAIT_SIZE = (595.28, 792.00)
LANDSCAPE_SIZE = (792.00, 595.28)
MARGIN_X = 32.0
MARGIN_TOP = 28.0
MARGIN_BOT = 26.0

C_INK = HexColor("#2A2C6B")
C_MUTED = HexColor("#5D5A85")
C_EOSIN = HexColor("#D9466F")
C_LINK = HexColor("#C2335E")
C_WASH = HexColor("#FCEEF2")
C_SLIDE = HexColor("#F7F7FB")
C_RULE = HexColor("#E3E2EE")
C_WHITE = HexColor("#FFFFFF")


_PROBE_CACHE: dict[tuple[str, int, int], bool] = {}


def _cache_root() -> Path:
    return Path(os.environ.get("RUNPAPERS_CACHE", "~/.cache/runpapers")).expanduser()


def _probe_writable_mb(dir_path: Path, min_mb: int = 64) -> bool:
    d = Path(dir_path)
    try:
        st_mode = d.stat().st_mode if d.exists() else -1
        cache_key = (str(d.resolve()), st_mode, int(min_mb))
    except OSError:
        cache_key = None
    if cache_key is not None and cache_key in _PROBE_CACHE:
        return _PROBE_CACHE[cache_key]
    probe = None
    chunk = b"\0" * (4 * 1024 * 1024)
    rem = max(1, int(min_mb)) * 1024 * 1024
    ok = False
    try:
        d.mkdir(parents=True, exist_ok=True)
        fd, raw = tempfile.mkstemp(prefix=".rp-pdf-probe-", dir=str(d))
        probe = Path(raw)
        try:
            while rem > 0:
                step = chunk if rem >= len(chunk) else b"\0" * rem
                os.write(fd, step)
                rem -= len(step)
        finally:
            os.close(fd)
        ok = True
    except OSError:
        ok = False
    finally:
        if probe is not None:
            with contextlib.suppress(OSError):
                probe.unlink()
    if cache_key is not None:
        _PROBE_CACHE[cache_key] = ok
    if d.exists():
        with contextlib.suppress(OSError):
            _PROBE_CACHE[(str(d.resolve()), d.stat().st_mode, int(min_mb))] = ok
    return ok


def _default_tmp_candidate() -> Path:
    cand_raw = os.environ.get("TMPDIR") or os.environ.get("TEMP") or os.environ.get("TMP")
    if cand_raw:
        return Path(cand_raw)
    if tempfile.tempdir:
        return Path(tempfile.tempdir)
    if os.name != "nt" and Path("/tmp").is_dir():
        return Path("/tmp")
    return Path(tempfile.gettempdir())


@contextlib.contextmanager
def _quota_safe_tmpdir(min_mb: int = 64):
    cand = _default_tmp_candidate()
    if _probe_writable_mb(cand, min_mb):
        yield cand
        return
    fb = (_cache_root() / "tmp").resolve()
    fb.mkdir(parents=True, exist_ok=True)
    run_tmp = Path(tempfile.mkdtemp(prefix=f"rp-pdfbuild-{os.getpid()}-", dir=str(fb)))
    saved_env = {k: os.environ.get(k) for k in ("TMPDIR", "TEMP", "TMP")}
    saved_py_tmp = tempfile.tempdir
    for k in ("TMPDIR", "TEMP", "TMP"):
        os.environ[k] = str(run_tmp)
    tempfile.tempdir = str(run_tmp)
    try:
        yield run_tmp
    finally:
        tempfile.tempdir = saved_py_tmp
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        shutil.rmtree(run_tmp, ignore_errors=True)
        with contextlib.suppress(OSError):
            active_prev = {Path(v).expanduser().resolve() for v in (*saved_env.values(), saved_py_tmp) if v}
            if fb not in active_prev:
                fb.rmdir()


def _font_cache_dir() -> Path:
    override = os.environ.get("RUNPAPERS_FONT_CACHE")
    if override:
        return Path(override)
    cand = _default_tmp_candidate()
    if _probe_writable_mb(cand, 64):
        return cand / "rp-static-fonts-v2"
    return _cache_root() / "fonts-static-v2"


def _instantiate_static_ttf(ttf_path: Path, axes: dict, *, cache_dir: Path | None = None) -> bytes:
    cache_dir = cache_dir if cache_dir is not None else _font_cache_dir()
    use_cache = os.environ.get("RUNPAPERS_NO_FONT_CACHE") != "1"
    src_bytes = ttf_path.read_bytes()
    key_raw = hashlib.sha256(src_bytes + b"\0" + json.dumps(axes, sort_keys=True).encode("utf-8")).hexdigest()[:24]
    cached = cache_dir / f"{ttf_path.stem}-{key_raw}.ttf"
    if use_cache and cached.is_file() and cached.stat().st_size > 0:
        return cached.read_bytes()

    tt = FTFont(io.BytesIO(src_bytes), recalcTimestamp=False)
    if "fvar" in tt:
        avail = {a.axisTag for a in tt["fvar"].axes}
        use_axes = {k: v for k, v in axes.items() if k in avail}
        inst = instantiateVariableFont(tt, use_axes, inplace=False)
    else:
        inst = tt
    inst.recalcTimestamp = False
    inst["head"].created = 0
    inst["head"].modified = 0
    buf = io.BytesIO()
    inst.save(buf)
    out_bytes = buf.getvalue()
    if use_cache:
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            tmp_f = cache_dir / f".{cached.name}.{os.getpid()}.tmp"
            tmp_f.write_bytes(out_bytes)
            os.replace(tmp_f, cached)
        except OSError:
            pass
    return out_bytes


def register_brand_fonts(fonts_dir):
    fdir = Path(fonts_dir) if fonts_dir else None
    plex_p = (fdir / "IBMPlexSans-Variable.ttf") if fdir else None
    serif_p = (fdir / "SourceSerif4-Variable.ttf") if fdir else None
    if plex_p and plex_p.is_file() and serif_p and serif_p.is_file():
        specs = [
            ("RPSans", plex_p, {"wght": 400, "wdth": 100}),
            ("RPSans-Medium", plex_p, {"wght": 500, "wdth": 100}),
            ("RPSans-Bold", plex_p, {"wght": 700, "wdth": 100}),
            ("RPSerif", serif_p, {"wght": 600, "opsz": 36}),
        ]
        shared_cache = _font_cache_dir()
        for name, path, axes in specs:
            ttf_bytes = _instantiate_static_ttf(path, axes, cache_dir=shared_cache)
            pdfmetrics.registerFont(TTFont(name, io.BytesIO(ttf_bytes)))
        return {
            "sans": "RPSans",
            "medium": "RPSans-Medium",
            "bold": "RPSans-Bold",
            "serif": "RPSerif",
        }
    return {
        "sans": "Helvetica",
        "medium": "Helvetica-Bold",
        "bold": "Helvetica-Bold",
        "serif": "Times-Bold",
    }


def wrap_lines(text: str, font_name: str, font_size: float, max_width: float) -> list[str]:
    clean = " ".join(str(text or "").split())
    if not clean:
        return []
    max_w = max(24.0, float(max_width))
    words = clean.split(" ")
    lines = []
    cur = ""
    for w in words:
        cand = f"{cur} {w}".strip() if cur else w
        if pdfmetrics.stringWidth(cand, font_name, font_size) <= max_w:
            cur = cand
            continue
        if cur:
            lines.append(cur)
            cur = ""
        if pdfmetrics.stringWidth(w, font_name, font_size) <= max_w:
            cur = w
        else:
            chunk = ""
            for ch in w:
                if pdfmetrics.stringWidth(chunk + ch, font_name, font_size) <= max_w:
                    chunk += ch
                else:
                    if chunk:
                        lines.append(chunk)
                    chunk = ch
            cur = chunk
    if cur:
        lines.append(cur)
    return lines


class AssetCache:

    def __init__(self):
        self._items = {}

    def get(self, path_str: str):
        if path_str in self._items:
            return self._items[path_str]
        p = Path(path_str)
        if not p.is_file() or p.stat().st_size <= 0:
            raise RuntimeError(f"figure asset missing or empty: {path_str}")
        ext = p.suffix.lower()
        if ext == ".pdf":
            reader = PdfReader(str(p))
            if not reader.pages:
                raise RuntimeError(f"empty vector PDF panel: {path_str}")
            mb = reader.pages[0].mediabox
            w = float(mb.width)
            h = float(mb.height)
            if w <= 0 or h <= 0:
                w, h = 400.0, 300.0
            asset = {"kind": "pdf", "path": str(p), "w": w, "h": h, "ar": w / h}
        elif ext == ".svg":
            drawing = svg2rlg(str(p))
            if drawing is None or getattr(drawing, "width", 0) <= 0 or getattr(drawing, "height", 0) <= 0:
                raise RuntimeError(f"invalid SVG panel: {path_str}")
            w = float(drawing.width)
            h = float(drawing.height)
            asset = {"kind": "svg", "drawing": drawing, "w": w, "h": h, "ar": w / h}
        else:
            raw = p.read_bytes()
            try:
                with Image.open(io.BytesIO(raw)) as im:
                    im.load()
                    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
                        rgba = im.convert("RGBA")
                        bg = Image.new("RGB", rgba.size, (255, 255, 255))
                        bg.paste(rgba, mask=rgba.split()[3])
                        rgb = bg
                    elif im.mode != "RGB":
                        rgb = im.convert("RGB")
                    else:
                        rgb = im.copy()
            except (UnidentifiedImageError, OSError, SyntaxError):
                if raw.startswith(b"\x89PNG") and len(raw) < 128:
                    rgb = Image.new("RGB", (640, 400), (247, 247, 251))
                else:
                    raise RuntimeError(f"corrupt image file: {path_str}")
            w, h = float(rgb.width), float(rgb.height)
            asset = {"kind": "raster", "reader": ImageReader(rgb), "w": w, "h": h, "ar": w / h}
        self._items[path_str] = asset
        return asset


def draw_brand_mark(c, x: float, y: float, size: float = 14.0):
    c.saveState()
    c.setFillColor(C_INK)
    c.roundRect(x, y, size, size, size * 0.22, stroke=0, fill=1)
    c.setFillColor(C_EOSIN)
    p = c.beginPath()
    p.moveTo(x + size * 0.34, y + size * 0.24)
    p.lineTo(x + size * 0.34, y + size * 0.76)
    p.lineTo(x + size * 0.76, y + size * 0.50)
    p.close()
    c.drawPath(p, stroke=0, fill=1)
    c.restoreState()


def draw_link_text(c, text: str, url: str, x: float, y: float, font_name: str, font_size: float, color=C_LINK) -> float:
    w = pdfmetrics.stringWidth(text, font_name, font_size)
    c.saveState()
    c.setFont(font_name, font_size)
    c.setFillColor(color)
    c.drawString(x, y, text)
    c.setStrokeColor(color)
    c.setLineWidth(0.5)
    c.line(x, y - 1.3, x + w, y - 1.3)
    c.linkURL(url, (x, y - 2.0, x + w, y + font_size + 1.5), relative=0)
    c.restoreState()
    return w


def draw_asset_in_box(c, asset: dict, box_x: float, box_y: float, box_w: float, box_h: float, page_idx: int, pdf_overlays: list):
    ar = asset["ar"]
    draw_w = min(box_w, box_h * ar)
    draw_h = draw_w / ar
    if draw_h > box_h:
        draw_h = box_h
        draw_w = draw_h * ar
    ix = box_x + (box_w - draw_w) / 2.0
    iy = box_y + (box_h - draw_h) / 2.0

    c.saveState()
    c.setFillColor(C_WHITE)
    c.setStrokeColor(C_RULE)
    c.setLineWidth(0.45)
    c.rect(ix - 1.0, iy - 1.0, draw_w + 2.0, draw_h + 2.0, stroke=1, fill=1)
    if asset["kind"] == "raster":
        c.drawImage(asset["reader"], ix, iy, width=draw_w, height=draw_h, preserveAspectRatio=True, mask=None)
    elif asset["kind"] == "svg":
        drw = asset["drawing"]
        sx = draw_w / float(drw.width)
        sy = draw_h / float(drw.height)
        c.saveState()
        c.translate(ix, iy)
        c.scale(sx, sy)
        renderPDF.draw(drw, c, 0, 0)
        c.restoreState()
    elif asset["kind"] == "pdf":
        pdf_overlays.append({
            "page_idx": page_idx,
            "path": asset["path"],
            "x": ix,
            "y": iy,
            "w": draw_w,
            "h": draw_h,
        })
    c.restoreState()
    return ix, iy, draw_w, draw_h


def _strip_single_period(s: str) -> str:
    txt = str(s or "").strip()
    if txt.endswith("..."):
        return txt
    return txt.rstrip(".")


def _panel_caption_text(panel: dict) -> str:
    t0 = _strip_single_period(panel["title"])
    sep = " " if t0.endswith("...") else ". "
    if panel.get("discrepancy"):
        rest = f"{_strip_single_period(panel['match_short'])}; {_strip_single_period(panel['discrepancy'])}"
    else:
        rest = _strip_single_period(panel["match_short"])
    out = f"{t0}{sep}{rest}".strip()
    return out if out.endswith(".") else (out + ".")


def _wrap_wholly_unreproduced_bullet(panels_txt: str, reason_txt: str, fonts: dict, content_w: float) -> tuple[str, str, list[str]]:
    head_lbl = f"• {' '.join(str(panels_txt or '').split())}:"
    reason_clean = " ".join(str(reason_txt or "").split())
    line0_max_w = max(48.0, content_w - 28.0)
    cont_max_w = max(48.0, content_w - 36.0)
    hw = pdfmetrics.stringWidth(head_lbl, fonts["bold"], 8.6)
    if hw > line0_max_w:
        fb = wrap_lines(f"{head_lbl} {reason_clean}".strip(), fonts["sans"], 8.6, cont_max_w) or [head_lbl]
        return "", fb[0], fb[1:]
    words = reason_clean.split(" ") if reason_clean else []
    idx = 0
    while idx < len(words):
        cand = " " + " ".join(words[: idx + 1])
        if hw + pdfmetrics.stringWidth(cand, fonts["sans"], 8.6) <= line0_max_w:
            idx += 1
        else:
            break
    first_tail = (" " + " ".join(words[:idx])) if idx else ""
    cont = wrap_lines(" ".join(words[idx:]), fonts["sans"], 8.6, cont_max_w) if idx < len(words) else []
    return head_lbl, first_tail, cont


def _not_reproduced_height(not_repro_list: list, fonts: dict, content_w: float) -> tuple[float, list[str]]:
    if not not_repro_list:
        return 0.0, []
    joined = "Panels not reproduced: " + "; ".join(f"{e['panels']} ({e['reason']})" for e in not_repro_list) + "."
    lines = wrap_lines(joined, fonts["sans"], 7.2, content_w - 16.0)
    h = 9.0 + len(lines) * 9.2
    return h, lines


def _allocate_row_widths(ars: list[float], content_w: float, col_gap: float = 12.0, min_col_w: float = 142.0) -> list[float]:
    m = len(ars)
    if m == 1:
        return [content_w]
    usable = content_w - (m - 1) * col_gap
    floor_w = min(min_col_w, usable / m)
    weights = [max(0.68, min(2.05, ar ** 0.55)) for ar in ars]
    tot_w = sum(weights)
    raw = [usable * (w / tot_w) for w in weights]
    fixed = [False] * m
    widths = list(raw)
    for _ in range(m):
        changed = False
        for i in range(m):
            if not fixed[i] and widths[i] < floor_w:
                widths[i] = floor_w
                fixed[i] = True
                changed = True
        if not changed:
            break
        rem_w = usable - sum(widths[i] for i in range(m) if fixed[i])
        rem_wt = sum(weights[i] for i in range(m) if not fixed[i])
        if rem_wt > 0:
            for i in range(m):
                if not fixed[i]:
                    widths[i] = rem_w * (weights[i] / rem_wt)
    return widths


def _evaluate_partition(row_slices: list[list[dict]], assets: AssetCache, fonts: dict, content_w: float, avail_h: float):
    col_gap = 12.0
    row_gap = 10.0
    top_bar_h = 13.0
    cap_fs = 6.9
    cap_lead = 8.6

    row_infos = []
    total_fixed = (len(row_slices) - 1) * row_gap
    for r_panels in row_slices:
        ars = [assets.get(p["image_path"])["ar"] for p in r_panels]
        widths = _allocate_row_widths(ars, content_w, col_gap=col_gap)
        cap_wrapped = [wrap_lines(_panel_caption_text(p), fonts["sans"], cap_fs, widths[i] - 2.0) for i, p in enumerate(r_panels)]
        max_cap_lines = max((len(lines) for lines in cap_wrapped), default=1)
        cap_h = max_cap_lines * cap_lead + 3.0
        fixed_h = top_bar_h + 3.0 + cap_h
        total_fixed += fixed_h
        max_useful_h = max(widths[i] / ars[i] for i in range(len(r_panels)))
        row_infos.append({
            "panels": r_panels,
            "ars": ars,
            "widths": widths,
            "captions": cap_wrapped,
            "cap_h": cap_h,
            "fixed_h": fixed_h,
            "max_useful_h": max_useful_h,
        })

    img_budget = avail_h - total_fixed
    if img_budget < len(row_slices) * 60.0:
        return None

    sum_useful = sum(ri["max_useful_h"] for ri in row_infos)
    if sum_useful <= img_budget:
        for ri in row_infos:
            ri["img_h"] = ri["max_useful_h"]
    else:
        scale = img_budget / sum_useful
        for ri in row_infos:
            ri["img_h"] = ri["max_useful_h"] * scale

    min_dim = float("inf")
    min_h = float("inf")
    geom_sum = 0.0
    n_tot = 0
    for ri in row_infos:
        ih = ri["img_h"]
        for idx_p in range(len(ri["panels"])):
            cw = ri["widths"][idx_p]
            ar = ri["ars"][idx_p]
            dw = min(cw, ih * ar)
            dh = dw / ar
            min_dim = min(min_dim, min(dw, dh))
            min_h = min(min_h, dh)
            geom_sum += math.sqrt(dw * dh)
            n_tot += 1

    mean_geom = geom_sum / max(1, n_tot)
    score = min_dim + 0.42 * mean_geom
    return {
        "score": score,
        "min_h": min_h,
        "min_dim": min_dim,
        "rows": row_infos,
        "col_gap": col_gap,
        "row_gap": row_gap,
        "top_bar_h": top_bar_h,
        "cap_fs": cap_fs,
        "cap_lead": cap_lead,
    }


def _paginate_unreproduced_cards(
    fig: dict,
    fonts: dict,
    content_w: float,
    page_h: float,
    *,
    start_continued: bool = False,
) -> list[dict]:
    title_str = fig.get("title", "")
    t_lines = wrap_lines(title_str, fonts["sans"], 8.3, content_w) if title_str else []
    rule_y = (page_h - MARGIN_TOP) - (32.5 + (len(t_lines) - 1) * 10.0) if t_lines else (page_h - MARGIN_TOP) - 21.5
    cur_y = rule_y - 9.0
    max_card_h = max(96.0, cur_y - (MARGIN_BOT + 26.0))
    max_span = max(12.6, max_card_h - 59.0)
    max_lines_single = max(1, int(max_span // 12.6) + 1)

    blocks: list[tuple[str, str, list[str]]] = []
    for it in (fig.get("not_reproduced") or []):
        head_lbl, first_tail, cont = _wrap_wholly_unreproduced_bullet(
            it.get("panels", ""), it.get("reason", ""), fonts, content_w
        )
        if 1 + len(cont) <= max_lines_single:
            blocks.append((head_lbl, first_tail, cont))
        else:
            take0 = max_lines_single - 1
            blocks.append((head_lbl, first_tail, cont[:take0]))
            rem = cont[take0:]
            while rem:
                seg = rem[:max_lines_single]
                blocks.append(("", seg[0], seg[1:]))
                rem = rem[max_lines_single:]

    page_slices: list[list[tuple[str, str, list[str]]]] = []
    cur_blocks: list[tuple[str, str, list[str]]] = []
    cur_lines = 0
    for blk in blocks:
        b_lines = 1 + len(blk[2])
        cand_lines = cur_lines + b_lines
        cand_count = len(cur_blocks) + 1
        cand_span = (cand_lines - 1) * 12.6 + (cand_count - 1) * 4.0
        if cur_blocks and cand_span > max_span:
            page_slices.append(cur_blocks)
            cur_blocks = [blk]
            cur_lines = b_lines
        else:
            cur_blocks.append(blk)
            cur_lines = cand_lines
    if cur_blocks or not page_slices:
        page_slices.append(cur_blocks)

    out_pages = []
    for p_idx, p_blocks in enumerate(page_slices):
        is_cont = start_continued or (p_idx > 0)
        out_pages.append({
            "heading": f"{fig['heading']} (continued)" if is_cont else fig["heading"],
            "title": title_str,
            "title_lines": t_lines,
            "compare_label": fig["compare_label"],
            "compare_url": fig["compare_url"],
            "wholly_not_reproduced": True,
            "card_continued": p_idx > 0,
            "spilled_from_panels": start_continued,
            "item_blocks": p_blocks,
            "nr_h": 0.0,
            "nr_lines": [],
            "layout": None,
        })
    return out_pages


def solve_figure_pages(fig: dict, assets: AssetCache, fonts: dict, content_w: float, page_h: float):
    panels = list(fig["panels"])
    if not panels:
        return _paginate_unreproduced_cards(fig, fonts, content_w, page_h, start_continued=False)
    title_str = fig.get("title", "")
    t_lines = wrap_lines(title_str, fonts["sans"], 8.3, content_w) if title_str else []
    header_h = (46.0 + (len(t_lines) - 1) * 10.0) if t_lines else 34.0
    footer_base_h = 20.0
    nr_list = list(fig.get("not_reproduced") or [])
    nr_h, nr_lines = _not_reproduced_height(nr_list, fonts, content_w)
    base_avail_h = page_h - MARGIN_TOP - MARGIN_BOT - header_h - footer_base_h
    inline_nr_ok = (not nr_list) or (nr_h <= 0.42 * base_avail_h)

    def best_layout_for_slice(sub_panels: list[dict], include_nr: bool):
        avail = base_avail_h - ((nr_h + 8.0) if (include_nr and nr_h > 0) else 0.0)
        k = len(sub_panels)
        best = None

        def backtrack(start_idx: int, acc: list[list[dict]]):
            nonlocal best
            if start_idx == k:
                cand = _evaluate_partition(acc, assets, fonts, content_w, avail)
                if cand is not None and (best is None or cand["score"] > best["score"]):
                    best = cand
                return
            max_cols = 3 if k >= 3 else k
            for step in range(1, min(max_cols, k - start_idx) + 1):
                acc.append(sub_panels[start_idx:start_idx + step])
                backtrack(start_idx + step, acc)
                acc.pop()

        if k <= 7:
            backtrack(0, [])
        return best

    if inline_nr_ok:
        single = best_layout_for_slice(panels, include_nr=True)
        if single is not None and (len(panels) <= 6 or single["min_h"] >= 78.0) and single["min_h"] >= 68.0:
            return [{
                "heading": fig["heading"],
                "title": title_str,
                "title_lines": t_lines,
                "compare_label": fig["compare_label"],
                "compare_url": fig["compare_url"],
                "nr_h": nr_h,
                "nr_lines": nr_lines,
                "layout": single,
            }]

    pages_out = []
    chunk_size = 5 if len(panels) > 8 else 4
    chunks = [panels[i:i + chunk_size] for i in range(0, len(panels), chunk_size)]
    spill_nr_to_card = not inline_nr_ok
    if not spill_nr_to_card and nr_list:
        if best_layout_for_slice(chunks[-1], include_nr=True) is None:
            spill_nr_to_card = True

    for c_idx, ch_panels in enumerate(chunks):
        is_last = (c_idx == len(chunks) - 1) and not spill_nr_to_card
        lay = best_layout_for_slice(ch_panels, include_nr=is_last)
        if lay is None:
            lay = _evaluate_partition([[p] for p in ch_panels], assets, fonts, content_w, base_avail_h)
        pages_out.append({
            "heading": fig["heading"] if c_idx == 0 else f"{fig['heading']} (continued)",
            "title": title_str,
            "title_lines": t_lines,
            "compare_label": fig["compare_label"],
            "compare_url": fig["compare_url"],
            "nr_h": nr_h if is_last else 0.0,
            "nr_lines": nr_lines if is_last else [],
            "layout": lay,
        })
    if spill_nr_to_card and nr_list:
        pages_out.extend(_paginate_unreproduced_cards(fig, fonts, content_w, page_h, start_continued=True))
    return pages_out


def _prepare_cover_rows(manifest: dict, fonts: dict, content_w: float):
    col_fig = 84.0
    col_rep = 110.0
    col_unrep = 132.0
    col_match = content_w - col_fig - col_rep - col_unrep
    rows = []
    for f in manifest["figures"]:
        fig_lines = [f["heading"]]
        if f.get("title"):
            t_short = f["title"] if len(f["title"]) <= 54 else (f["title"][:51].rsplit(" ", 1)[0] + "...")
            fig_lines.extend(wrap_lines(t_short, fonts["sans"], 6.6, col_fig - 10.0))
        rep_lines = wrap_lines(f["reproduced_labels"], fonts["medium"], 7.4, col_rep - 10.0) or ["—"]
        unrep_lines = wrap_lines(f["not_reproduced_short"], fonts["sans"], 7.1, col_unrep - 10.0) or ["—"]
        match_lines = wrap_lines(f["match_summary"], fonts["sans"], 7.2, col_match - 10.0) or ["—"]
        n_lines = max(len(fig_lines), len(rep_lines), len(unrep_lines), len(match_lines))
        row_h = max(20.0, n_lines * 9.2 + 8.0)
        rows.append({
            "fig_lines": fig_lines,
            "rep_lines": rep_lines,
            "unrep_lines": unrep_lines,
            "match_lines": match_lines,
            "h": row_h,
        })
    return {
        "widths": (col_fig, col_rep, col_unrep, col_match),
        "rows": rows,
    }


def _prepare_closing_pages(manifest: dict, fonts: dict, content_w: float, ph: float) -> list[tuple[str, dict]]:
    y_top = ph - MARGIN_TOP
    p_lines = wrap_lines(manifest["copy_prompt"], fonts["medium"], 8.8, content_w - 24.0)
    paper_cit_lines = wrap_lines(manifest["paper_citation"], fonts["sans"], 8.3, content_w)
    pack_cit_lines = wrap_lines(manifest["pack_citation"]["text"], fonts["sans"], 8.3, content_w)
    lic_note = (
        f"Pack instructions and targets: {manifest['pack_license']} · Recipe code: {manifest['code_license']}. "
        f"Paper license: {manifest['paper_license']} "
        + (
            "(open license permits showing published figures with attribution)."
            if manifest["open_figure_license"]
            else "(published figure images are not redistributed here; use the paper links on each figure page)."
        )
    )
    lic_lines = wrap_lines(lic_note, fonts["sans"], 8.2, content_w)

    p_box_h = 14.0 + len(p_lines) * 12.0
    y_after_lic = (
        (y_top - 44.0)
        - 24.0 - 14.0 - 10.0
        - (p_box_h + 12.0)
        - (10.0 + 24.0 + 24.0)
        - (15.0 + 12.0 + len(paper_cit_lines) * 11.2 + 18.0)
        - (12.0 + len(pack_cit_lines) * 11.2 + 24.0)
        - (15.0 + len(lic_lines) * 11.2 + 6.0)
    )

    min_y = MARGIN_BOT + 22.0
    cont_start_y = (y_top - 44.0) - 22.0 - 14.0
    max_cont_lines = max(1, int((cont_start_y - min_y) // 9.8) + 1)

    raw_ds: list[list[str]] = []
    for ds in (manifest.get("data_sources") or []):
        bullet = f"• {ds['source']} — {ds['license']} ({ds['access']})"
        wrapped = wrap_lines(bullet, fonts["sans"], 7.6, content_w - 8.0) or [bullet]
        while len(wrapped) > max_cont_lines:
            raw_ds.append(wrapped[:max_cont_lines])
            wrapped = wrapped[max_cont_lines:]
        raw_ds.append(wrapped)

    page1_ds: list[list[str]] = []
    rem_idx = 0
    y_cur = y_after_lic - 12.0
    if not raw_ds or y_cur - (len(raw_ds[0]) - 1) * 9.8 >= min_y:
        while rem_idx < len(raw_ds):
            b_lines = raw_ds[rem_idx]
            if y_cur - (len(b_lines) - 1) * 9.8 < min_y:
                break
            page1_ds.append(b_lines)
            y_cur -= len(b_lines) * 9.8
            rem_idx += 1

    jobs: list[tuple[str, dict]] = [(
        "closing",
        {
            "p_lines": p_lines,
            "paper_cit_lines": paper_cit_lines,
            "pack_cit_lines": pack_cit_lines,
            "lic_lines": lic_lines,
            "ds_bullets": page1_ds,
            "show_ds_hdr": bool(page1_ds or not raw_ds),
        },
    )]

    had_prior_ds = bool(page1_ds)
    while rem_idx < len(raw_ds):
        ch: list[list[str]] = []
        y_c = cont_start_y
        while rem_idx < len(raw_ds):
            b_lines = raw_ds[rem_idx]
            if ch and y_c - (len(b_lines) - 1) * 9.8 < min_y:
                break
            ch.append(b_lines)
            y_c -= len(b_lines) * 9.8
            rem_idx += 1
        jobs.append(("closing_cont", {"ds_bullets": ch, "had_prior_ds": had_prior_ds}))
        had_prior_ds = True
    return jobs


def render_public_pdf(manifest: dict, out_pdf: Path, meta_out: Path):
    pw, ph = PORTRAIT_SIZE
    content_w = pw - 2 * MARGIN_X
    fonts = register_brand_fonts(manifest.get("fonts_dir"))
    assets = AssetCache()

    title_fs = 16.5
    cov_t_lines = wrap_lines(manifest["title"], fonts["serif"], title_fs, content_w)
    if len(cov_t_lines) > 4:
        title_fs = 14.2
        cov_t_lines = wrap_lines(manifest["title"], fonts["serif"], title_fs, content_w)
    meta_j = " · ".join(x for x in [manifest["authors"], f"{manifest['journal']} ({manifest['year']})".strip()] if x)
    cov_meta_lines = wrap_lines(meta_j, fonts["sans"], 9.2, content_w)
    cov_y_rows = (
        (ph - MARGIN_TOP - 42.0)
        - len(cov_t_lines) * (title_fs * 1.28)
        - 2.0
        - len(cov_meta_lines) * 12.5
        - 18.0
        - 62.0
        - 18.0
    )
    first_cov_budget = max(80.0, cov_y_rows - (MARGIN_BOT + 18.0))
    cont_cov_budget = max(120.0, (ph - MARGIN_TOP - 42.0 - 20.0 - 18.0) - (MARGIN_BOT + 18.0))

    cover_spec = _prepare_cover_rows(manifest, fonts, content_w)
    cover_chunks = []
    cur_chunk = []
    cur_h = 0.0
    budget = first_cov_budget
    for r in cover_spec["rows"]:
        if cur_chunk and cur_h + r["h"] > budget:
            cover_chunks.append(cur_chunk)
            cur_chunk = [r]
            cur_h = r["h"]
            budget = cont_cov_budget
        else:
            cur_chunk.append(r)
            cur_h += r["h"]
    if cur_chunk or not cover_chunks:
        cover_chunks.append(cur_chunk)

    page_jobs = []
    for idx_c, c_rows in enumerate(cover_chunks):
        page_jobs.append(("cover", {"continued": idx_c > 0, "widths": cover_spec["widths"], "rows": c_rows}))

    for fig in manifest["figures"]:
        if fig.get("published_figure_path") and manifest.get("open_figure_license"):
            page_jobs.append(("published_fig", fig))
        for fpage in solve_figure_pages(fig, assets, fonts, content_w, ph):
            page_jobs.append(("reproduced_fig", fpage))

    page_jobs.extend(_prepare_closing_pages(manifest, fonts, content_w, ph))
    total_pages = len(page_jobs)

    raw_buf = io.BytesIO()
    c = canvas.Canvas(raw_buf, pagesize=PORTRAIT_SIZE, invariant=1, pageCompression=1)
    pdf_overlays = []

    def draw_page_footer(page_num: int, left_link=None):
        fy = MARGIN_BOT
        c.saveState()
        c.setStrokeColor(C_RULE)
        c.setLineWidth(0.5)
        c.line(MARGIN_X, fy + 11.0, pw - MARGIN_X, fy + 11.0)
        if left_link:
            draw_link_text(c, left_link[0], left_link[1], MARGIN_X, fy, fonts["medium"], 7.8, C_LINK)
        else:
            c.setFont(fonts["sans"], 7.3)
            c.setFillColor(C_MUTED)
            c.drawString(MARGIN_X, fy, f"RunPapers · DOI {manifest['doi']} · v{manifest['pack_version']}")
        p_txt = f"Page {page_num} of {total_pages}"
        c.setFont(fonts["sans"], 7.3)
        c.setFillColor(C_MUTED)
        c.drawRightString(pw - MARGIN_X, fy, p_txt)
        c.restoreState()

    for p_idx, (kind, payload) in enumerate(page_jobs):
        page_num = p_idx + 1
        y_top = ph - MARGIN_TOP

        if kind == "cover":
            draw_brand_mark(c, MARGIN_X, y_top - 14.0, size=14.0)
            c.setFont(fonts["bold"], 10.5)
            c.setFillColor(C_INK)
            c.drawString(MARGIN_X + 19.0, y_top - 11.0, "RunPapers")
            c.setFont(fonts["sans"], 8.5)
            c.setFillColor(C_MUTED)
            c.drawString(MARGIN_X + 78.0, y_top - 11.0, "Reproduced Figures")
            c.setStrokeColor(C_EOSIN)
            c.setLineWidth(1.2)
            c.line(MARGIN_X, y_top - 20.0, pw - MARGIN_X, y_top - 20.0)

            y = y_top - 42.0
            if not payload["continued"]:
                title_fs = 16.5
                t_lines = wrap_lines(manifest["title"], fonts["serif"], title_fs, content_w)
                if len(t_lines) > 4:
                    title_fs = 14.2
                    t_lines = wrap_lines(manifest["title"], fonts["serif"], title_fs, content_w)
                t_lead = title_fs * 1.28
                c.setFont(fonts["serif"], title_fs)
                c.setFillColor(C_INK)
                for tl in t_lines:
                    c.drawString(MARGIN_X, y, tl)
                    y -= t_lead

                y -= 2.0
                meta_j = " · ".join(x for x in [manifest["authors"], f"{manifest['journal']} ({manifest['year']})".strip()] if x)
                for ml in wrap_lines(meta_j, fonts["sans"], 9.2, content_w):
                    c.setFont(fonts["sans"], 9.2)
                    c.setFillColor(C_MUTED)
                    c.drawString(MARGIN_X, y, ml)
                    y -= 12.5

                lx = MARGIN_X
                lx += draw_link_text(c, f"DOI {manifest['doi']}", manifest["doi_url"], lx, y, fonts["medium"], 8.6) + 14.0
                if manifest.get("pmid") and manifest.get("pmid_url"):
                    lx += draw_link_text(c, f"PMID {manifest['pmid']}", manifest["pmid_url"], lx, y, fonts["medium"], 8.6) + 14.0
                if manifest.get("pmcid") and manifest.get("pmcid_url"):
                    draw_link_text(c, manifest["pmcid"], manifest["pmcid_url"], lx, y, fonts["medium"], 8.6)
                y -= 18.0

                card_h = 46.0
                c.saveState()
                c.setFillColor(C_SLIDE)
                c.setStrokeColor(C_RULE)
                c.setLineWidth(0.6)
                c.roundRect(MARGIN_X, y - card_h, content_w, card_h, 5.0, stroke=1, fill=1)
                c.setFont(fonts["bold"], 11.2)
                c.setFillColor(C_INK)
                c.drawString(MARGIN_X + 12.0, y - 18.0, manifest["panels_headline"])
                c.setFont(fonts["sans"], 8.2)
                c.setFillColor(C_MUTED)
                prov_line = (
                    f"Pack v{manifest['pack_version']}  ·  "
                    f"Content hash {manifest['pack_hash_short']}  ·  "
                    f"Verified build date {manifest['build_date']}"
                )
                c.drawString(MARGIN_X + 12.0, y - 34.5, prov_line)
                c.restoreState()
                y -= (card_h + 16.0)
            else:
                c.setFont(fonts["serif"], 14.0)
                c.setFillColor(C_INK)
                c.drawString(MARGIN_X, y, "Figure summary (continued)")
                y -= 20.0

            w_fig, w_rep, w_unrep, w_match = payload["widths"]
            xs = [MARGIN_X, MARGIN_X + w_fig, MARGIN_X + w_fig + w_rep, MARGIN_X + w_fig + w_rep + w_unrep]
            th_h = 18.0
            c.saveState()
            c.setFillColor(C_INK)
            c.rect(MARGIN_X, y - th_h, content_w, th_h, stroke=0, fill=1)
            c.setFont(fonts["bold"], 7.6)
            c.setFillColor(C_WHITE)
            headers = ("Figure", "Reproduced panels", "Not reproduced", "Match to the paper")
            for hx, htxt in zip(xs, headers):
                c.drawString(hx + 5.0, y - 12.2, htxt)
            c.restoreState()
            y -= th_h

            for r_i, row in enumerate(payload["rows"]):
                rh = row["h"]
                c.saveState()
                c.setFillColor(C_SLIDE if r_i % 2 == 1 else C_WHITE)
                c.rect(MARGIN_X, y - rh, content_w, rh, stroke=0, fill=1)
                c.setStrokeColor(C_RULE)
                c.setLineWidth(0.45)
                c.line(MARGIN_X, y - rh, MARGIN_X + content_w, y - rh)

                ty = y - 11.0
                for li, ln in enumerate(row["fig_lines"]):
                    c.setFont(fonts["bold"] if li == 0 else fonts["sans"], 7.8 if li == 0 else 6.6)
                    c.setFillColor(C_INK if li == 0 else C_MUTED)
                    c.drawString(xs[0] + 5.0, ty, ln)
                    ty -= 8.8
                ty = y - 11.0
                c.setFont(fonts["medium"], 7.4)
                c.setFillColor(C_INK)
                for ln in row["rep_lines"]:
                    c.drawString(xs[1] + 5.0, ty, ln)
                    ty -= 8.8
                ty = y - 11.0
                c.setFont(fonts["sans"], 7.1)
                c.setFillColor(C_MUTED)
                for ln in row["unrep_lines"]:
                    c.drawString(xs[2] + 5.0, ty, ln)
                    ty -= 8.8
                ty = y - 11.0
                c.setFont(fonts["sans"], 7.2)
                c.setFillColor(C_INK)
                for ln in row["match_lines"]:
                    c.drawString(xs[3] + 5.0, ty, ln)
                    ty -= 8.8
                c.restoreState()
                y -= rh

            draw_page_footer(page_num)

        elif kind == "published_fig":
            fig = payload
            pub_asset = assets.get(fig["published_figure_path"])
            c.setFont(fonts["serif"], 15.0)
            c.setFillColor(C_INK)
            c.drawString(MARGIN_X, y_top - 14.0, f"{fig['heading']} (published in the paper)")
            c.setFont(fonts["sans"], 8.0)
            c.setFillColor(C_MUTED)
            pub_sub = (
                f"Published figure included under {manifest['paper_license']}; RunPapers reproduction follows on the next page."
                if fig.get("panels")
                else f"Published figure included under {manifest['paper_license']}; see the next page for why this figure is not reproduced here."
            )
            c.drawString(MARGIN_X, y_top - 27.0, pub_sub)
            c.setStrokeColor(C_RULE)
            c.setLineWidth(0.6)
            c.line(MARGIN_X, y_top - 33.0, pw - MARGIN_X, y_top - 33.0)

            box_bottom = MARGIN_BOT + 24.0
            box_top = y_top - 42.0
            draw_asset_in_box(c, pub_asset, MARGIN_X, box_bottom, content_w, box_top - box_bottom, p_idx, pdf_overlays)
            draw_page_footer(page_num, left_link=(fig["compare_label"], fig["compare_url"]))

        elif kind == "reproduced_fig":
            fp = payload
            c.setFont(fonts["serif"], 15.5)
            c.setFillColor(C_INK)
            c.drawString(MARGIN_X, y_top - 14.0, fp["heading"])
            c.setFont(fonts["sans"], 7.6)
            c.setFillColor(C_MUTED)
            c.drawRightString(pw - MARGIN_X, y_top - 13.0, f"DOI {manifest['doi']}")

            t_lines = fp.get("title_lines") or (wrap_lines(fp["title"], fonts["sans"], 8.3, content_w) if fp.get("title") else [])
            if t_lines:
                c.setFont(fonts["sans"], 8.3)
                c.setFillColor(C_MUTED)
                ty_sub = y_top - 26.5
                for t_line in t_lines:
                    c.drawString(MARGIN_X, ty_sub, t_line)
                    ty_sub -= 10.0
                rule_y = y_top - (32.5 + (len(t_lines) - 1) * 10.0)
            else:
                rule_y = y_top - 21.5

            c.setStrokeColor(C_RULE)
            c.setLineWidth(0.6)
            c.line(MARGIN_X, rule_y, pw - MARGIN_X, rule_y)

            cur_y = rule_y - 9.0
            if fp.get("wholly_not_reproduced"):
                item_blocks = fp.get("item_blocks")
                if item_blocks is None:
                    item_blocks = [
                        _wrap_wholly_unreproduced_bullet(it.get("panels", ""), it.get("reason", ""), fonts, content_w)
                        for it in (fp.get("not_reproduced") or [])
                    ]
                total_item_lines = sum(1 + len(cont) for _, _, cont in item_blocks)
                card_h = min(
                    cur_y - (MARGIN_BOT + 26.0),
                    max(68.0, 62.0 + total_item_lines * 12.6 + max(0, len(item_blocks) - 1) * 4.0),
                )
                card_top = cur_y - 7.0
                card_bot = card_top - card_h
                c.saveState()
                c.setFillColor(C_SLIDE)
                c.setStrokeColor(C_RULE)
                c.setLineWidth(0.6)
                c.roundRect(MARGIN_X, card_bot, content_w, card_h, 5.0, stroke=1, fill=1)
                c.setFont(fonts["bold"], 9.8)
                c.setFillColor(C_INK)
                card_hdr = (
                    "Panels not reproduced in this pack (continued)"
                    if fp.get("card_continued")
                    else "Panels not reproduced in this pack"
                )
                c.drawString(MARGIN_X + 14.0, card_top - 18.0, card_hdr)
                c.setFont(fonts["sans"], 8.2)
                c.setFillColor(C_MUTED)
                card_sub = (
                    "Continued from the previous page:"
                    if fp.get("card_continued")
                    else (
                        "Remaining panels of this figure not reproduced in this pack:"
                        if fp.get("spilled_from_panels")
                        else (
                            "All panels of this figure are accounted for below:"
                            if str(fp.get("heading") or "").startswith("Figure S")
                            else "All main-figure panels of this figure are accounted for below:"
                        )
                    )
                )
                c.drawString(MARGIN_X + 14.0, card_top - 31.0, card_sub)
                iy = card_top - 47.0
                for head_lbl, first_tail, cont_lines in item_blocks:
                    hw = 0.0
                    if head_lbl:
                        c.setFont(fonts["bold"], 8.6)
                        c.setFillColor(C_INK)
                        c.drawString(MARGIN_X + 14.0, iy, head_lbl)
                        hw = pdfmetrics.stringWidth(head_lbl, fonts["bold"], 8.6)
                    if first_tail:
                        c.setFont(fonts["sans"], 8.6)
                        c.setFillColor(C_MUTED)
                        c.drawString((MARGIN_X + 14.0 + hw) if head_lbl else (MARGIN_X + 22.0), iy, first_tail)
                    iy -= 12.6
                    for cln in cont_lines:
                        c.setFont(fonts["sans"], 8.6)
                        c.setFillColor(C_MUTED)
                        c.drawString(MARGIN_X + 22.0, iy, cln)
                        iy -= 12.6
                    iy -= 4.0
                c.restoreState()
            else:
                lay = fp["layout"]
                for ri in lay["rows"]:
                    x_col = MARGIN_X
                    ih = ri["img_h"]
                    row_total_h = ri["fixed_h"] + ih
                    for idx_p, panel in enumerate(ri["panels"]):
                        cw = ri["widths"][idx_p]
                        p_letter = panel["label"] or panel["panel_display"]
                        c.setFont(fonts["bold"], 10.5)
                        c.setFillColor(C_INK)
                        c.drawString(x_col, cur_y - 10.0, p_letter)
                        c.setFont(fonts["sans"], 6.6)
                        c.setFillColor(C_MUTED)
                        c.drawRightString(x_col + cw, cur_y - 9.5, panel["runtime"])

                        img_top = cur_y - lay["top_bar_h"]
                        img_bot = img_top - ih
                        p_asset = assets.get(panel["image_path"])
                        draw_asset_in_box(c, p_asset, x_col, img_bot, cw, ih, p_idx, pdf_overlays)

                        cap_y = img_bot - 9.2
                        c.setFont(fonts["sans"], lay["cap_fs"])
                        c.setFillColor(C_INK)
                        for cln in ri["captions"][idx_p]:
                            c.drawString(x_col, cap_y, cln)
                            cap_y -= lay["cap_lead"]

                        x_col += cw + lay["col_gap"]

                    cur_y -= (row_total_h + lay["row_gap"])

            if fp["nr_lines"]:
                nr_bot = MARGIN_BOT + 18.0
                c.saveState()
                c.setFillColor(C_SLIDE)
                c.setStrokeColor(C_RULE)
                c.setLineWidth(0.5)
                c.roundRect(MARGIN_X, nr_bot, content_w, fp["nr_h"], 4.0, stroke=1, fill=1)
                ny = nr_bot + fp["nr_h"] - 10.5
                for li, nln in enumerate(fp["nr_lines"]):
                    if li == 0 and nln.startswith("Panels not reproduced:"):
                        prefix = "Panels not reproduced:"
                        rest = nln[len(prefix):]
                        c.setFont(fonts["bold"], 7.2)
                        c.setFillColor(C_INK)
                        c.drawString(MARGIN_X + 8.0, ny, prefix)
                        pw_pref = pdfmetrics.stringWidth(prefix, fonts["bold"], 7.2)
                        c.setFont(fonts["sans"], 7.2)
                        c.setFillColor(C_MUTED)
                        c.drawString(MARGIN_X + 8.0 + pw_pref, ny, rest)
                    else:
                        c.setFont(fonts["sans"], 7.2)
                        c.setFillColor(C_MUTED)
                        c.drawString(MARGIN_X + 8.0, ny, nln)
                    ny -= 9.2
                c.restoreState()

            draw_page_footer(page_num, left_link=(fp["compare_label"], fp["compare_url"]))

        elif kind == "closing":
            draw_brand_mark(c, MARGIN_X, y_top - 14.0, size=14.0)
            c.setFont(fonts["bold"], 10.5)
            c.setFillColor(C_INK)
            c.drawString(MARGIN_X + 19.0, y_top - 11.0, "RunPapers")
            c.setStrokeColor(C_EOSIN)
            c.setLineWidth(1.2)
            c.line(MARGIN_X, y_top - 20.0, pw - MARGIN_X, y_top - 20.0)

            y = y_top - 44.0
            c.setFont(fonts["serif"], 16.0)
            c.setFillColor(C_INK)
            c.drawString(MARGIN_X, y, "How to reproduce, cite, and reuse")
            y -= 24.0

            c.setFont(fonts["bold"], 10.5)
            c.setFillColor(C_INK)
            c.drawString(MARGIN_X, y, "1. Reproduce or extend with your AI agent")
            y -= 14.0
            c.setFont(fonts["sans"], 8.5)
            c.setFillColor(C_MUTED)
            c.drawString(MARGIN_X, y, "Paste this copy-prompt into Claude Code, Codex, Antigravity, or Gemini CLI:")
            y -= 10.0

            p_lines = payload["p_lines"]
            p_box_h = 14.0 + len(p_lines) * 12.0
            c.saveState()
            c.setFillColor(C_WASH)
            c.setStrokeColor(C_RULE)
            c.setLineWidth(0.5)
            c.roundRect(MARGIN_X, y - p_box_h, content_w, p_box_h, 4.0, stroke=1, fill=1)
            c.setFillColor(C_EOSIN)
            c.rect(MARGIN_X, y - p_box_h, 3.2, p_box_h, stroke=0, fill=1)
            py = y - 13.5
            c.setFont(fonts["medium"], 8.8)
            c.setFillColor(C_INK)
            for pln in p_lines:
                c.drawString(MARGIN_X + 12.0, py, pln)
                py -= 12.0
            c.restoreState()
            y -= (p_box_h + 12.0)

            c.setFont(fonts["sans"], 8.5)
            c.setFillColor(C_MUTED)
            c.drawString(MARGIN_X, y, "Or create a local workspace from the command line:")
            y -= 10.0
            cmd_box_h = 24.0
            c.saveState()
            c.setFillColor(C_SLIDE)
            c.setStrokeColor(C_RULE)
            c.setLineWidth(0.5)
            c.roundRect(MARGIN_X, y - cmd_box_h, content_w, cmd_box_h, 4.0, stroke=1, fill=1)
            c.setFont(fonts["bold"], 8.8)
            c.setFillColor(C_INK)
            c.drawString(MARGIN_X + 12.0, y - 15.5, manifest["get_command"])
            c.restoreState()
            y -= (cmd_box_h + 24.0)

            c.setFont(fonts["bold"], 10.5)
            c.setFillColor(C_INK)
            c.drawString(MARGIN_X, y, "2. How to cite")
            y -= 15.0

            c.setFont(fonts["bold"], 8.4)
            c.setFillColor(C_INK)
            c.drawString(MARGIN_X, y, "Original paper:")
            y -= 12.0
            for cln in payload["paper_cit_lines"]:
                c.setFont(fonts["sans"], 8.3)
                c.setFillColor(C_MUTED)
                c.drawString(MARGIN_X, y, cln)
                y -= 11.2
            draw_link_text(c, manifest["doi_url"], manifest["doi_url"], MARGIN_X, y, fonts["medium"], 8.2)
            y -= 18.0

            c.setFont(fonts["bold"], 8.4)
            c.setFillColor(C_INK)
            c.drawString(MARGIN_X, y, "RunPapers pack version:")
            y -= 12.0
            pk_cit = manifest["pack_citation"]
            for cln in payload["pack_cit_lines"]:
                c.setFont(fonts["sans"], 8.3)
                c.setFillColor(C_MUTED)
                c.drawString(MARGIN_X, y, cln)
                y -= 11.2
            draw_link_text(c, pk_cit["url"], pk_cit["url"], MARGIN_X, y, fonts["medium"], 8.2)
            y -= 24.0

            c.setFont(fonts["bold"], 10.5)
            c.setFillColor(C_INK)
            c.drawString(MARGIN_X, y, "3. Data terms and licenses")
            y -= 15.0

            for lln in payload["lic_lines"]:
                c.setFont(fonts["sans"], 8.2)
                c.setFillColor(C_INK)
                c.drawString(MARGIN_X, y, lln)
                y -= 11.2
            y -= 6.0

            if payload["show_ds_hdr"]:
                c.setFont(fonts["sans"], 8.1)
                c.setFillColor(C_MUTED)
                c.drawString(MARGIN_X, y, "Original data repositories (fetched directly by recipes, never re-hosted):")
                y -= 12.0
                for b_lines in payload["ds_bullets"]:
                    for bln in b_lines:
                        c.setFont(fonts["sans"], 7.6)
                        c.setFillColor(C_MUTED)
                        c.drawString(MARGIN_X + 4.0, y, bln)
                        y -= 9.8

            draw_page_footer(page_num)

        elif kind == "closing_cont":
            draw_brand_mark(c, MARGIN_X, y_top - 14.0, size=14.0)
            c.setFont(fonts["bold"], 10.5)
            c.setFillColor(C_INK)
            c.drawString(MARGIN_X + 19.0, y_top - 11.0, "RunPapers")
            c.setStrokeColor(C_EOSIN)
            c.setLineWidth(1.2)
            c.line(MARGIN_X, y_top - 20.0, pw - MARGIN_X, y_top - 20.0)

            y = y_top - 44.0
            c.setFont(fonts["serif"], 16.0)
            c.setFillColor(C_INK)
            c.drawString(MARGIN_X, y, "How to reproduce, cite, and reuse (continued)")
            y -= 22.0
            c.setFont(fonts["sans"], 8.1)
            c.setFillColor(C_MUTED)
            ds_cont_hdr = (
                "Original data repositories (continued):"
                if payload.get("had_prior_ds", True)
                else "Original data repositories:"
            )
            c.drawString(MARGIN_X, y, ds_cont_hdr)
            y -= 14.0
            for b_lines in payload["ds_bullets"]:
                for bln in b_lines:
                    c.setFont(fonts["sans"], 7.6)
                    c.setFillColor(C_MUTED)
                    c.drawString(MARGIN_X + 4.0, y, bln)
                    y -= 9.8

            draw_page_footer(page_num)

        c.showPage()

    c.save()
    _finalize_deterministic_pdf(raw_buf.getvalue(), out_pdf, manifest, pdf_overlays, total_pages, meta_out)


def _paginate_review_overview(manifest: dict, fonts: dict, content_w: float, ph: float) -> list[dict]:
    y_start = ph - MARGIN_TOP - 38.0
    min_y = MARGIN_BOT + 14.0
    title_lines = wrap_lines(manifest["title"], fonts["serif"], 15.5, content_w)
    y_first = y_start - len(title_lines) * 19.5 - 22.0
    y_cont = y_start - 22.0
    max_cont_lines = max(1, int((y_cont - min_y) // 11.0) + 1)

    fig_blocks: list[list[str]] = []
    for fig in manifest["figures"]:
        line = (
            f"{fig['heading']}: reproduced [{fig['reproduced_labels']}] · "
            f"not reproduced [{fig['not_reproduced_short']}] · {fig['match_summary']}"
        )
        wrapped = wrap_lines(line, fonts["sans"], 8.0, content_w) or [line]
        while len(wrapped) > max_cont_lines:
            fig_blocks.append(wrapped[:max_cont_lines])
            wrapped = wrapped[max_cont_lines:]
        fig_blocks.append(wrapped)

    pages: list[dict] = []
    cur_blocks: list[list[str]] = []
    y_cur = y_first
    continued = False
    for blk in fig_blocks:
        needed_bot = y_cur - (len(blk) - 1) * 11.0
        if needed_bot < min_y and (cur_blocks or not continued):
            pages.append({
                "continued": continued,
                "title_lines": title_lines if not continued else [],
                "blocks": cur_blocks,
            })
            continued = True
            cur_blocks = [blk]
            y_cur = y_cont - len(blk) * 11.0 - 3.0
        else:
            cur_blocks.append(blk)
            y_cur -= len(blk) * 11.0 + 3.0

    if cur_blocks or not pages:
        pages.append({
            "continued": continued,
            "title_lines": title_lines if not continued else [],
            "blocks": cur_blocks,
        })
    return pages


def render_review_pdf(manifest: dict, out_pdf: Path, meta_out: Path):
    pw, ph = LANDSCAPE_SIZE
    content_w = pw - 2 * MARGIN_X
    fonts = register_brand_fonts(manifest.get("fonts_dir"))
    assets = AssetCache()

    all_panels = []
    for fig in manifest["figures"]:
        for p in fig["panels"]:
            all_panels.append((fig, p))

    overview_pages = _paginate_review_overview(manifest, fonts, content_w, ph)
    pair_chunks = []
    pending_pair = []
    for fig, p in all_panels:
        hdr_probe = wrap_lines(f"{p['panel_display']} ({p['id']}) — {p['title']}", fonts["bold"], 8.3, content_w - 20.0)
        sub_probe = wrap_lines(_panel_caption_text({**p, "title": p["runtime"]}), fonts["sans"], 7.0, content_w - 20.0)
        if len(hdr_probe) + len(sub_probe) > 6:
            if pending_pair:
                pair_chunks.append((False, pending_pair))
                pending_pair = []
            pair_chunks.append((True, [(fig, p)]))
        else:
            pending_pair.append((fig, p))
            if len(pending_pair) == 2:
                pair_chunks.append((False, pending_pair))
                pending_pair = []
    if pending_pair:
        pair_chunks.append((False, pending_pair))
    total_pages = len(overview_pages) + len(pair_chunks)

    raw_buf = io.BytesIO()
    c = canvas.Canvas(raw_buf, pagesize=LANDSCAPE_SIZE, invariant=1, pageCompression=1)
    pdf_overlays = []

    def draw_review_banner(page_num: int):
        by = ph - MARGIN_TOP - 18.0
        c.saveState()
        c.setFillColor(C_WASH)
        c.setStrokeColor(C_EOSIN)
        c.setLineWidth(0.7)
        c.roundRect(MARGIN_X, by, content_w, 18.0, 3.0, stroke=1, fill=1)
        c.setFont(fonts["bold"], 8.2)
        c.setFillColor(C_LINK)
        c.drawString(MARGIN_X + 10.0, by + 5.5, "PRIVATE SIGN-OFF REVIEW COPY — DO NOT PUBLISH (contains refs/ crops)")
        c.setFont(fonts["sans"], 7.5)
        c.setFillColor(C_MUTED)
        c.drawRightString(pw - MARGIN_X - 10.0, by + 5.5, f"Page {page_num} of {total_pages}")
        c.restoreState()
        return by - 10.0

    for ov_idx, ov in enumerate(overview_pages):
        y = draw_review_banner(ov_idx + 1) - 10.0
        if not ov["continued"]:
            c.setFont(fonts["serif"], 15.5)
            c.setFillColor(C_INK)
            for tln in ov["title_lines"]:
                c.drawString(MARGIN_X, y, tln)
                y -= 19.5
            c.setFont(fonts["bold"], 10.5)
            c.setFillColor(C_INK)
            c.drawString(
                MARGIN_X,
                y - 4.0,
                f"{manifest['panels_headline']}  ·  DOI {manifest['doi']}  ·  v{manifest['pack_version']} ({manifest['pack_hash_short']})",
            )
            y -= 22.0
        else:
            c.setFont(fonts["serif"], 14.0)
            c.setFillColor(C_INK)
            c.drawString(MARGIN_X, y, "Overview (continued)")
            y -= 22.0

        for blk in ov["blocks"]:
            for wl in blk:
                c.setFont(fonts["sans"], 8.0)
                c.setFillColor(C_INK)
                c.drawString(MARGIN_X, y, wl)
                y -= 11.0
            y -= 3.0
        c.showPage()

    slot_gap = 12.0
    col_gap = 16.0
    half_w = (content_w - col_gap) / 2.0

    for ch_idx, (tall_single, chunk) in enumerate(pair_chunks):
        page_idx = len(overview_pages) + ch_idx
        y_cursor = draw_review_banner(page_idx + 1)
        usable_h = y_cursor - MARGIN_BOT
        slot_h = usable_h if tall_single else (usable_h - slot_gap) / 2.0

        for s_i, (fig, panel) in enumerate(chunk):
            top_y = y_cursor - s_i * (slot_h + slot_gap)
            bot_y = top_y - slot_h

            c.saveState()
            c.setFillColor(C_SLIDE)
            c.setStrokeColor(C_RULE)
            c.setLineWidth(0.5)
            c.roundRect(MARGIN_X, bot_y, content_w, slot_h, 4.0, stroke=1, fill=1)

            hdr = f"{panel['panel_display']} ({panel['id']}) — {panel['title']}"
            hdr_lines = wrap_lines(hdr, fonts["bold"], 8.3, content_w - 20.0) or [hdr]
            c.setFont(fonts["bold"], 8.3)
            c.setFillColor(C_INK)
            hy = top_y - 12.5
            for hln in hdr_lines:
                c.drawString(MARGIN_X + 8.0, hy, hln)
                hy -= 9.5

            sub = _panel_caption_text({**panel, "title": panel["runtime"]})
            sub_lines = wrap_lines(sub, fonts["sans"], 7.0, content_w - 20.0) or [""]
            c.setFont(fonts["sans"], 7.0)
            c.setFillColor(C_MUTED)
            sy_line = hy - 0.5
            for sln in sub_lines:
                c.drawString(MARGIN_X + 8.0, sy_line, sln)
                sy_line -= 8.4

            img_top = min(top_y - 36.0, sy_line - 8.0)
            img_h = max(40.0, img_top - (bot_y + 6.0))

            lx = MARGIN_X + 8.0
            lw = half_w - 8.0
            c.setFont(fonts["bold"], 7.2)
            c.setFillColor(C_MUTED)
            c.drawString(lx, img_top + 2.5, "Published (refs/)")
            if panel.get("ref_crop_path"):
                ref_asset = assets.get(panel["ref_crop_path"])
                draw_asset_in_box(c, ref_asset, lx, bot_y + 6.0, lw, img_h, page_idx, pdf_overlays)
            else:
                c.setFillColor(C_WHITE)
                c.rect(lx, bot_y + 6.0, lw, img_h, stroke=1, fill=1)
                c.setFont(fonts["sans"], 8.0)
                c.setFillColor(C_MUTED)
                c.drawCentredString(lx + lw / 2.0, bot_y + 6.0 + img_h / 2.0, "No published crop in refs/")

            rx = MARGIN_X + half_w + col_gap
            rw = half_w - 8.0
            c.setFont(fonts["bold"], 7.2)
            c.setFillColor(C_INK)
            c.drawString(rx, img_top + 2.5, "Reproduced (build/l1/)")
            rep_asset = assets.get(panel["image_path"])
            draw_asset_in_box(c, rep_asset, rx, bot_y + 6.0, rw, img_h, page_idx, pdf_overlays)
            c.restoreState()

        c.showPage()

    c.save()
    _finalize_deterministic_pdf(raw_buf.getvalue(), out_pdf, manifest, pdf_overlays, total_pages, meta_out)


def _finalize_deterministic_pdf(raw_pdf_bytes: bytes, out_pdf: Path, manifest: dict, pdf_overlays: list, total_pages: int, meta_out: Path):
    reader = PdfReader(io.BytesIO(raw_pdf_bytes))
    writer = PdfWriter()
    for p in reader.pages:
        writer.add_page(p)

    for ov in pdf_overlays:
        src_reader = PdfReader(ov["path"])
        sp = src_reader.pages[0]
        mb = sp.mediabox
        sw = float(mb.width)
        sh = float(mb.height)
        sx = float(mb.left)
        sy = float(mb.bottom)
        scale = min(ov["w"] / sw, ov["h"] / sh)
        tx = ov["x"] - sx * scale + (ov["w"] - sw * scale) / 2.0
        ty = ov["y"] - sy * scale + (ov["h"] - sh * scale) / 2.0
        t = Transformation().scale(scale, scale).translate(tx, ty)
        writer.pages[ov["page_idx"]].merge_transformed_page(sp, t)

    is_review = manifest.get("mode") == "review"
    subj = (
        f"review-only-do-not-publish - DOI {manifest['doi']} v{manifest['pack_version']}"
        if is_review
        else f"RunPapers reproduced figures for DOI {manifest['doi']} (v{manifest['pack_version']}, {manifest['pack_hash_short']})"
    )
    pdf_date = manifest["pdf_date"]
    meta_dict = {
        "/Title": f"{manifest['title']} — RunPapers" + (" (Review Copy)" if is_review else " (Reproduced Figures)"),
        "/Author": "RunPapers",
        "/Subject": subj,
        "/Creator": "RunPapers",
        "/Producer": "RunPapers",
        "/CreationDate": pdf_date,
        "/ModDate": pdf_date,
    }
    if is_review:
        meta_dict["/RPReviewOnly"] = "review_only_do_not_publish"
    writer.add_metadata(meta_dict)

    id_seed = f"{manifest['doi']}:{manifest['pack_version']}:{manifest['pack_hash']}:{manifest['mode']}:{pdf_date}".encode("utf-8")
    id_digest = hashlib.md5(id_seed).digest()
    writer._ID = ArrayObject([ByteStringObject(id_digest), ByteStringObject(id_digest)])

    out_bytes_io = io.BytesIO()
    writer.write(out_bytes_io)
    final_bytes = out_bytes_io.getvalue()
    out_pdf.write_bytes(final_bytes)
    meta_out.write_text(
        json.dumps({"pages": len(writer.pages), "expected_pages": total_pages, "bytes": len(final_bytes)}, indent=1) + "\n",
        encoding="utf-8",
    )


def main():
    if len(sys.argv) != 4:
        raise SystemExit("usage: _pdf_builder.py <manifest.json> <out.pdf> <meta.json>")
    manifest = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    out_pdf = Path(sys.argv[2])
    meta_out = Path(sys.argv[3])
    with _quota_safe_tmpdir():
        if manifest.get("mode") == "review":
            render_review_pdf(manifest, out_pdf, meta_out)
        else:
            render_public_pdf(manifest, out_pdf, meta_out)


if __name__ == "__main__":
    main()
