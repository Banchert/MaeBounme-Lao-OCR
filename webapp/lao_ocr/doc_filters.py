"""Document Preprocessing Filters & Multi-Page/Multi-Column Reading Order for Lao & Thai OCR.

Provides:
  1. remove_stamps_and_watermarks(rgb):
     - Removes red/blue rubber stamps without damaging overlapping black text
     - Suppresses faint gray diagonal (45 deg) watermarks while preserving thin dark Lao tone marks
     - Optionally returns the isolated watermark mask so it can be rotated +-45 deg and read separately
  2. order_boxes_multipage(boxes, page_w, page_h):
     - Recursive XY-Cut supporting single-column, 2-page book spreads (left page -> right page),
       and 4-page 2x2 grids (TL -> TR -> BL -> BR), plus paragraph indentation markers!
"""
from __future__ import annotations

import re

import cv2
import numpy as np


def remove_stamps_and_watermarks(
    rgb: np.ndarray,
    remove_red_blue_stamps: bool = True,
    remove_faint_watermark: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Clean colored stamps (and optionally isolated faint gray watermarks) from an RGB page.

    NOTE: remove_faint_watermark defaults to False so faded/scanned gray text and thin Lao
    tone marks (່ ້) are NEVER accidentally bleached. Even when True, any pixel within 5px
    of dark text ink is strictly protected.

    Returns (cleaned_rgb, watermark_gray_mask_or_None).
    """
    if rgb.ndim != 3 or rgb.shape[2] < 3:
        return rgb, None

    out = rgb[:, :, :3].copy()
    H, W = out.shape[:2]
    r = out[:, :, 0].astype(np.int16)
    g = out[:, :, 1].astype(np.int16)
    b = out[:, :, 2].astype(np.int16)
    gray = cv2.cvtColor(out, cv2.COLOR_RGB2GRAY)

    # Estimate paper white
    paper = int(np.percentile(gray, 92))
    if paper < 150:
        return out, None  # dark-mode screen: skip paper-white stamp/watermark cleaning

    wm_mask = np.zeros((H, W), dtype=np.uint8)

    if remove_red_blue_stamps:
        # White-balance against the PAPER colour first.  On yellowed / tan / pink paper the paper
        # itself has R >> B, and the old absolute rule took the whole page + the soft edges of every
        # letter for a "red stamp": strokes were eroded, tone marks broke off into specks and the
        # detector returned 100+ fragments instead of the lines (junk like "ນ ນ ມມ", "R", "0").
        bright = gray >= np.percentile(gray, 80)
        paper_rgb = np.median(out[bright], axis=0).astype(np.float32) if bright.any() else np.full(3, 255.0, np.float32)
        gain = np.clip(245.0 / np.maximum(paper_rgb, 1.0), 0.5, 3.0)
        rb = np.clip(r * gain[0], 0, 255)
        gb = np.clip(g * gain[1], 0, 255)
        bb = np.clip(b * gain[2], 0, 255)
        grayb = 0.299 * rb + 0.587 * gb + 0.114 * bb
        # Red stamp pixels: R clearly higher than G & B (relative to the paper), not dark black ink
        red_mask = ((rb - np.maximum(gb, bb)) > 40) & (grayb > 80)
        # Blue stamp pixels: B clearly higher than R & G (relative to the paper), not dark black ink
        blue_mask = ((bb - np.maximum(rb, gb)) > 48) & (grayb > 80)
        stamp_mask = red_mask | blue_mask
        # A "stamp" covering a fifth of the page is a coloured background / photo, not a stamp.
        if stamp_mask.any() and stamp_mask.mean() < 0.20:
            out[stamp_mask] = paper_rgb.astype(np.uint8)
            wm_mask[stamp_mask] = 255

    if remove_faint_watermark:
        # Protect all dark text + a 5px safety halo around every dark text pixel
        g2 = cv2.cvtColor(out, cv2.COLOR_RGB2GRAY)
        dark_text = (g2 < min(155, paper - 65)).astype(np.uint8) * 255
        text_halo = cv2.dilate(dark_text, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
        wm_lo = int(min(paper - 20, 185))
        wm_hi = int(paper - 8)
        if wm_hi > wm_lo + 8:
            cand = ((g2 >= wm_lo) & (g2 <= wm_hi) & (text_halo == 0)).astype(np.uint8) * 255
            # Require thick strokes (morphological opening with 3x3) and large area (>= 300px)
            cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            n, labels, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
            for i in range(1, n):
                area = stats[i, cv2.CC_STAT_AREA]
                bw_i = stats[i, cv2.CC_STAT_WIDTH]
                bh_i = stats[i, cv2.CC_STAT_HEIGHT]
                if area >= 300 and (bw_i >= 28 or bh_i >= 28):
                    m = labels == i
                    out[m] = (paper, paper, paper)
                    wm_mask[m] = 255

    has_wm = (wm_mask > 0).sum() > 400
    return out, (255 - wm_mask if has_wm else None)


def looks_like_paired_rows(rects, left_ids, right_ids, lh: float, gap: float) -> bool:
    """True when the two sides of a gutter are the two HALVES of the same rows (Lao klon poems,
    song lyrics, two-part verse lines, label : value lists), not two pages / two text columns.

    Then the page must be read row by row (left half, right half, next row ...), not
    "whole left side, then whole right side".  Signs of paired rows:
      * most lines on each side have a partner on the other side at the same height
      * the lines are short (a few words) or ragged, unlike justified column / page text
      * the gap is not as wide as the fold between two pages of a book spread
    """
    if gap > 8.0 * lh or min(len(left_ids), len(right_ids)) < 3:
        return False

    def partner_rate(src, dst):
        hit = 0
        for i in src:
            y1, y2 = rects[i][1], rects[i][3]
            for j in dst:
                ov = min(y2, rects[j][3]) - max(y1, rects[j][1])
                if ov > 0.5 * min(y2 - y1, rects[j][3] - rects[j][1]):
                    hit += 1
                    break
        return hit / len(src)

    if min(partner_rate(left_ids, right_ids), partner_rate(right_ids, left_ids)) < 0.6:
        return False
    widths = np.array([rects[i][2] - rects[i][0] for i in list(left_ids) + list(right_ids)], dtype=np.float32)
    lw = np.array([rects[i][2] - rects[i][0] for i in left_ids], dtype=np.float32)
    short = float(np.median(widths)) < 14.0 * lh
    ragged = float(lw.std() / max(1.0, lw.mean())) > 0.25
    return short or ragged


def _xy_cut_indices(rects: list[tuple[float, float, float, float]], indices: list[int],
                    lh: float, depth: int = 0) -> list[list[int]]:
    """Recursively partition box indices into page/column blocks (handles 2-page spreads & 4-page 2x2 grids)."""
    if len(indices) < 4 or depth >= 4:
        return [indices]

    xs1 = [rects[i][0] for i in indices]
    ys1 = [rects[i][1] for i in indices]
    xs2 = [rects[i][2] for i in indices]
    ys2 = [rects[i][3] for i in indices]
    bx1, by1, bx2, by2 = min(xs1), min(ys1), max(xs2), max(ys2)
    bw, bh = bx2 - bx1, by2 - by1

    # 1) Try a clean horizontal split first if this looks like a 2-row (4-page) grid
    if bh > 12 * lh:
        ys_sorted = sorted(indices, key=lambda i: 0.5 * (rects[i][1] + rects[i][3]))
        best_h_gap, best_h_split = 0.0, None
        max_y2 = rects[ys_sorted[0]][3]
        for k in range(1, len(ys_sorted)):
            cur_y1 = rects[ys_sorted[k]][1]
            gap = cur_y1 - max_y2
            if gap > best_h_gap and k >= 3 and (len(ys_sorted) - k) >= 3:
                # Gap must sit roughly in middle 25%..75% of block height
                mid_y = 0.5 * (max_y2 + cur_y1)
                if by1 + 0.25 * bh < mid_y < by1 + 0.75 * bh:
                    best_h_gap = gap
                    best_h_split = k
            if rects[ys_sorted[k]][3] > max_y2:
                max_y2 = rects[ys_sorted[k]][3]
        if best_h_split is not None and best_h_gap >= max(3.2 * lh, 0.06 * bh):
            top_ids = ys_sorted[:best_h_split]
            bot_ids = ys_sorted[best_h_split:]
            return _xy_cut_indices(rects, top_ids, lh, depth + 1) + _xy_cut_indices(rects, bot_ids, lh, depth + 1)

    # 2) Try a clean full-height vertical gutter (2-page book spread / 2-column page)
    # Allow up to 1 stray box (e.g. center book spine or watermark fragment) in the gutter when >= 10 boxes
    if bw > 10 * lh:
        bins = max(16, int(bw / 2))
        occ = np.zeros(bins, dtype=np.int32)
        for i in indices:
            c0 = max(0, int((rects[i][0] - bx1) / 2))
            c1 = min(bins, int(np.ceil((rects[i][2] - bx1) / 2)))
            occ[c0:c1] += 1
        lo_b, hi_b = int(bins * 0.25), int(bins * 0.75)
        max_cross = 1 if len(indices) >= 10 else 0
        best_g, best_mid_x = 0, None
        for thr in (0, max_cross):
            s = None
            for b_i in range(lo_b, hi_b):
                if occ[b_i] <= thr:
                    if s is None:
                        s = b_i
                else:
                    if s is not None:
                        gw = (b_i - s) * 2
                        if gw > best_g:
                            best_g = gw
                            best_mid_x = bx1 + (s + b_i)
                        s = None
            if s is not None:
                gw = (hi_b - s) * 2
                if gw > best_g:
                    best_g = gw
                    best_mid_x = bx1 + (s + hi_b)
            if best_mid_x is not None and best_g >= max(1.6 * lh, 0.025 * bw):
                break

        if best_mid_x is not None and best_g >= max(1.6 * lh, 0.025 * bw):
            left_ids = [i for i in indices if 0.5 * (rects[i][0] + rects[i][2]) < best_mid_x]
            right_ids = [i for i in indices if 0.5 * (rects[i][0] + rects[i][2]) >= best_mid_x]
            if len(left_ids) >= 3 and len(right_ids) >= 3 and not looks_like_paired_rows(rects, left_ids, right_ids, lh, best_g):
                return _xy_cut_indices(rects, left_ids, lh, depth + 1) + _xy_cut_indices(rects, right_ids, lh, depth + 1)

    return [indices]


def merge_orphan_marks(boxes: list[np.ndarray]) -> list[np.ndarray]:
    """Lao/Thai safety net: a box much shorter than a text line that sits just ABOVE a line (top
    vowels / tone marks ີ ້ ່ ໍ ັ split off by the detector) or just BELOW it (ຸ ູ ຼ) is merged into
    that line instead of being read as its own "row" of junk ("ນ ນ ມມ", "R", "0").

    Quads are [top-left, top-right, bottom-right, bottom-left]; the line's top (or bottom) edge is
    moved to cover the marks, so the line crop gets its marks back.  Unmatched small boxes are kept.
    """
    if len(boxes) < 3:
        return boxes
    rect = [(float(b[:, 0].min()), float(b[:, 1].min()), float(b[:, 0].max()), float(b[:, 1].max())) for b in boxes]
    hs = np.array([r[3] - r[1] for r in rect])
    # "line height" = 75th percentile: where many marks were split off, the median is a MARK height
    med = float(np.percentile(hs, 75))
    small = [i for i in range(len(boxes)) if hs[i] < 0.62 * med]
    # Only a safety net: when small pieces are the MAJORITY the detection itself is fragmented
    # -> merging would glue rows together.
    if not small or len(small) >= 0.5 * len(boxes):
        return boxes
    lines = [i for i in range(len(boxes)) if hs[i] >= 0.62 * med]
    out = {i: boxes[i].astype(np.float32).copy() for i in lines}
    kept_small = []
    for m in small:
        mx1, my1, mx2, my2 = rect[m]
        mw = max(1.0, mx2 - mx1)
        best, best_score, best_side = None, None, None
        for L in lines:
            lx1, ly1, lx2, ly2 = rect[L]
            if min(mx2, lx2) - max(mx1, lx1) < 0.5 * mw:
                continue
            lh = ly2 - ly1
            if my2 <= ly1 + 0.35 * lh:
                gap, side = ly1 - my2, 'top'
            elif my1 >= ly2 - 0.35 * lh:
                gap, side = my1 - ly2, 'bot'
            else:
                gap, side = 0.0, 'in'
            if gap > 0.6 * med or (ly2 - my1 if side == 'top' else my2 - ly1) > 1.6 * lh:
                continue   # too far away, or the line would grow by more than 60 % of its height
            score = max(0.0, gap) + (0.15 * med if side == 'bot' else 0.0)   # top marks are far more common
            if best_score is None or score < best_score:
                best, best_score, best_side = L, score, side
        if best is None:
            kept_small.append(boxes[m])
            continue
        q = out[best]
        if best_side == 'top':
            q[0, 1] = min(q[0, 1], my1); q[1, 1] = min(q[1, 1], my1)
        elif best_side == 'bot':
            q[2, 1] = max(q[2, 1], my2); q[3, 1] = max(q[3, 1], my2)
        q[0, 0] = q[3, 0] = min(q[0, 0], q[3, 0], mx1)
        q[1, 0] = q[2, 0] = max(q[1, 0], q[2, 0], mx2)
    return [out[i] for i in lines] + kept_small


def drop_faint_boxes(gray: np.ndarray, boxes: list[np.ndarray], rel: float = 0.33) -> list[np.ndarray]:
    """Drop text boxes whose ink is far fainter than the page's real text: show-through from the
    back of a thin page (mirrored grey text), faint scan ghosts, light background watermarks.
    They are otherwise read as junk ("SHA - 1", "00e - ae") and break the row order.

    Contrast of a box = paper level (90th percentile) - ink level (3rd percentile).  A box is
    dropped when its contrast is below `rel` x the contrast of the page's typical strong text
    (75th percentile over all boxes); real text: 150-220, show-through: ~20 on a scanned book page.
    A uniformly faint page (all boxes low) keeps everything, because the threshold is relative.
    """
    if len(boxes) < 3:
        return boxes
    # boxes far shorter than a text line are dotted leaders / underlines / specks, not text
    hs = [float(b[:, 1].max() - b[:, 1].min()) for b in boxes]
    med_h = float(np.median(hs))
    tall = [b for b, h in zip(boxes, hs) if h >= 0.45 * med_h]
    if 2 <= len(tall) < len(boxes):
        boxes = tall
    H, W = gray.shape[:2]
    con = []
    for b in boxes:
        x1, y1 = max(0, int(b[:, 0].min())), max(0, int(b[:, 1].min()))
        x2, y2 = min(W, int(np.ceil(b[:, 0].max())) + 1), min(H, int(np.ceil(b[:, 1].max())) + 1)
        p = gray[y1:y2, x1:x2]
        if p.size < 16:
            con.append(255.0)
            continue
        c = float(np.percentile(p, 90) - np.percentile(p, 3))
        con.append(c if np.median(p) >= 110 else 255.0)   # light text on dark: not handled here
    ref = float(np.percentile(con, 75))
    if ref < 60:
        return boxes
    keep = [b for b, c in zip(boxes, con) if c >= rel * ref]
    return keep if keep else boxes


def filter_non_text_boxes(boxes: list[np.ndarray]) -> list[np.ndarray]:
    """Drop giant square icons, ornaments, logos, or stamp blobs (> 3x median line height)."""
    if len(boxes) < 3:
        return boxes
    hs = []
    for b in boxes:
        ys = [float(p[1]) for p in b]
        hs.append(max(ys) - min(ys))
    med_lh = max(10.0, float(np.median(hs)))
    kept = []
    for b in boxes:
        xs = [float(p[0]) for p in b]
        ys = [float(p[1]) for p in b]
        bw, bh = max(xs) - min(xs), max(ys) - min(ys)
        is_giant_icon = bh > med_lh * 3.0 and (bw / max(1.0, bh)) < 2.2
        if not is_giant_icon:
            kept.append(b)
    return kept if kept else boxes


def group_rows_multipage_blocks(boxes: list[np.ndarray]) -> list[list[list[int]]]:
    """Return list of page/column blocks, each block containing reading-order rows of box indices.
    Automatically splits 2-page book spreads and 4-page 2x2 grids!"""
    if not boxes:
        return []
    rects = []
    hs = []
    for b in boxes:
        xs = [float(p[0]) for p in b]
        ys = [float(p[1]) for p in b]
        rects.append((min(xs), min(ys), max(xs), max(ys)))
        hs.append(max(ys) - min(ys))
    lh = max(10.0, float(np.median(hs)))

    blocks = _xy_cut_indices(rects, list(range(len(boxes))), lh)
    out_blocks: list[list[list[int]]] = []
    for blk in blocks:
        blk_sorted = sorted(blk, key=lambda i: 0.5 * (rects[i][1] + rects[i][3]))
        rows: list[list[int]] = []
        for idx in blk_sorted:
            _, y1, _, y2 = rects[idx]
            placed = False
            for r in rows:
                _, ry1, _, ry2 = rects[r[-1]]
                ov = min(ry2, y2) - max(ry1, y1)
                if ov > 0.45 * min(ry2 - ry1, y2 - y1):
                    r.append(idx)
                    placed = True
                    break
            if not placed:
                rows.append([idx])
        for r in rows:
            r.sort(key=lambda i: rects[i][0])
        if rows:
            out_blocks.append(rows)
    return out_blocks


def group_rows_multipage(boxes: list[np.ndarray]) -> list[list[int]]:
    """Flat reading-order rows across all detected page/column blocks."""
    out: list[list[int]] = []
    for blk_rows in group_rows_multipage_blocks(boxes):
        out.extend(blk_rows)
    return out


_LEADER_END = re.compile(r'\s*[.…·_]{2,}[.…·_\s]*$')
_LEADER_MID = re.compile(r'\s*(?:[.·_]{3,}|…{2,}|[.…]{3,})[.…·_\s]*(?=[0-9໐-໙๐-๙])')
LEADER = ' .......... '


def join_row_cells(texts: list[str], gaps: list[float] | None = None, lh: float = 20.0) -> str:
    """Join the cells of one visual row.  A dotted leader (table of contents: "title ....... 278")
    is normalised to one uniform leader instead of a random number of dots / a lone "...";
    other cells are separated by 3 spaces (6 for a wide gap: two columns / label and value)."""
    out = ''
    for k, t in enumerate(texts):
        t = _LEADER_MID.sub(LEADER, t)
        if k == 0:
            out = t
            continue
        wide = gaps is not None and k - 1 < len(gaps) and gaps[k - 1] > 2.5 * lh
        num_next = t[:1] in '0123456789໐໑໒໓໔໕໖໗໘໙๐๑๒๓๔๕๖๗๘๙'
        # leader: dots before a page number, or a single dot + a wide gap (faint dots not detected)
        if num_next and (_LEADER_END.search(out) or (wide and out.rstrip()[-1:] in '.…')):
            out = re.sub(r'[\s.…·_]+$', '', out) + LEADER + t
        else:
            out += ('      ' if wide else '   ') + t
    return out


def format_blocks_text(
    rows_cells: list[list[tuple[str, np.ndarray]]],
    row_blocks: list[int] | None = None,
    line_height: float = 20.0,
) -> str:
    """Format recognized rows: page/column blocks separated, indentation kept from the page
    (2 spaces per ~line-height of indent, for EVERY row), blank line only where the page has a
    real vertical gap (new paragraph / section), dotted leaders normalised."""
    if not rows_cells:
        return ""
    lh = max(10.0, float(line_height or 20.0))
    if not row_blocks or len(row_blocks) != len(rows_cells):
        row_blocks = [0] * len(rows_cells)

    blocks: dict[int, list[list[tuple[str, np.ndarray]]]] = {}
    for rc, bi in zip(rows_cells, row_blocks):
        blocks.setdefault(bi, []).append(rc)

    rendered_blocks: list[str] = []
    for bi in sorted(blocks.keys()):
        b_rows = blocks[bi]
        lefts = sorted(float(r[0][1][:, 0].min()) for r in b_rows)
        body_left = lefts[int(len(lefts) * 0.1)] if lefts else 0.0
        out: list[str] = []
        prev_y2: float | None = None
        for r in b_rows:
            y1 = min(float(b[:, 1].min()) for _, b in r)
            y2 = max(float(b[:, 1].max()) for _, b in r)
            x1 = float(r[0][1][:, 0].min())
            gaps = [float(r[k + 1][1][:, 0].min() - r[k][1][:, 0].max()) for k in range(len(r) - 1)]
            txt = join_row_cells([t for t, _ in r], gaps, lh)
            indent = int(min(12, max(0, round((x1 - body_left) / lh)) * 2))
            if prev_y2 is not None and (y1 - prev_y2 > lh * 1.15) and out and out[-1] != "":
                out.append("")
            out.append(" " * indent + txt)
            prev_y2 = y2
        txt_blk = "\n".join(out).strip("\n")
        if txt_blk.strip():
            rendered_blocks.append(txt_blk)

    return "\n\n".join(rendered_blocks)


def read_watermark_layer(
    wm_gray: np.ndarray | None,
    recognize_fn,
    detect_fn=None,
) -> list[str]:
    """Optionally read isolated watermark/stamp mask at -45 deg, +45 deg, and 0 deg."""
    if wm_gray is None or wm_gray.size == 0:
        return []
    from .rectify import rotate_bound

    best_lines: list[str] = []
    best_score = 0
    for angle in (-45.0, 45.0, 0.0):
        rot = rotate_bound(wm_gray, angle) if angle != 0.0 else wm_gray
        lines_here: list[str] = []
        if detect_fn is not None:
            bgr = cv2.cvtColor(rot, cv2.COLOR_GRAY2BGR)
            boxes = detect_fn(bgr)
            for b in boxes[:8]:
                xs = [int(p[0]) for p in b]
                ys = [int(p[1]) for p in b]
                x1, x2 = max(0, min(xs) - 4), min(rot.shape[1], max(xs) + 4)
                y1, y2 = max(0, min(ys) - 4), min(rot.shape[0], max(ys) + 4)
                if x2 - x1 >= 16 and y2 - y1 >= 10:
                    t = recognize_fn(rot[y1:y2, x1:x2]).strip()
                    if len(t) >= 2:
                        lines_here.append(t)
        score = sum(len(s) for s in lines_here)
        if score > best_score:
            best_score = score
            best_lines = lines_here
    return best_lines
