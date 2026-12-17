"""Find a chess board in the start position on a screenshot, without clicks (numpy + cv2).

A board on a screen is an upright square. The seven inner lines between the files, and the seven between the ranks,
are steps between a light and a dark square along their whole length, so each one is a long axis-aligned edge run
of length 8 cells. Runs that cover the same extent are grouped, and groups with at least six equally spaced lines
(one cell apart, the cell the extent says within 10 %) propose an 8x8 grid; where it starts along the lines comes
from the seven cross lines. Every grid is checked against the edge maps (thin lines, not a photo that is edge
everywhere), refined at full resolution to a fraction of a pixel (both cell sizes the same within 3 %), and
accepted only if its squares show the start position: the four middle ranks (or files) empty, flat and alternating
between two colours, the two ranks at each end occupied, and MoveTracker's own start check passing. A grid moved by
one square must fail that check (it always does for a real board), so a board is found where it is or not at all.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import vision as V
from .tracker import ORIENT_MIN, Orientation, detect_orientation

MIN_CELL, MAX_CELL = 16.0, 150.0   # px: the cell sizes searched for
EDGE_STEP = 14          # gray levels: a step this large between neighbouring pixels (in any channel) is an edge
GAP = 3                 # edge runs broken by at most GAP - 1 px are joined
SAME = 0.03             # equal cell sizes: within 3 %
EXTENT_SLACK = 0.10     # a group's run length may differ this much from 8 spacings (a run cut at one end)
COVER_LINE, COVER_MEAN = 0.6, 0.75  # coverage of an inner line by edge pixels: each (6 of 7 per axis), and mean
MIN_THIN = (0.5, 0.25)  # coverage at the lines minus at the cell middles: the better axis, both axes (a photo or
                        # noise is edge everywhere; wood grain fills the middles along one axis only)
PROPOSAL_PIXELS = 4.2e6  # larger screenshots are searched at half size, then refined at full size
MAX_GRIDS = 40          # proposals refined and checked at most (the thinnest, best covered lines first)
BUDGET = 1.2            # s: no further proposal is checked after this (a screen full of grids stays fast)
WARP = 256              # px: the tracker's warp size, used for the start check
MIN_COLOUR_GAP = 20.0   # BGR distance between the light and the dark empty squares
MIN_ALTERNATION = 0.5   # every empty square nearer its own colour than the other by half the colour gap
MIN_EDGE_GAP = 0.25     # log edge energy: occupied squares above empty ones of the same colour by this much
# a game in progress (read_position)
RING = (0.04, 0.13)     # a square's own background: the band this far in from the square's sides (parts of a side)
OFF_COLOUR = 0.12       # a square whose background is this far from its colour (in colour gaps) is tinted or covered
HIGHLIGHT = 0.2         # the last move's two squares: tinted at least this much, every other square at most half
MIN_PLAIN = 48          # squares that must show their own colour and alternate: a board, perhaps partly covered
SURE = 0.5              # a reading at least this far from 0 is confident
SILHOUETTE = (0.15, 10.0, 40.0)  # a pixel unlike its square's background: BGR distance over this part of the colour
                                 # gap, within these bounds
MIN_SILHOUETTE = 0.04   # part of a square a piece's silhouette covers at least
TINTED_PIECE = (20.0, 3.0)  # a piece whose silhouette has more chroma than this, and this many times the pieces'
                            # median, is seen through a tint (a last-move or check tint drawn over it)


@dataclass
class Detection:
    """A board found on an image: corners TL, TR, BR, BL are the centres of the board's corner pixels (as the
    tracker's corners: a board on pixels 0..255 has TL (0, 0) and BR (255, 255))."""
    corners: np.ndarray
    cell: float
    score: float
    white_at: str  # orientation hint: the image edge that holds White's pieces (bottom, top, left, right)

    def bbox(self, pad: int = 0) -> tuple:
        """Integer (x0, y0, x1, y1), x1 and y1 exclusive, covering the board plus pad px on every side."""
        lo = np.floor(self.corners.min(axis=0)).astype(int) - pad
        hi = np.ceil(self.corners.max(axis=0)).astype(int) + 1 + pad
        return int(lo[0]), int(lo[1]), int(hi[0]), int(hi[1])


@dataclass
class Search:
    detection: Detection | None
    code: str            # "found", "no_grid" or "not_start"
    reason: str          # why nothing was found, in a short sentence ("" when found)
    grids: list = field(default_factory=list)  # (corners, accepted, reason) of every grid checked, for drawing
    seconds: float = 0.0


def find_board(image_bgr: np.ndarray) -> Detection | None:
    """The board in the start position on the image, or None (search_board gives the reason)."""
    return search_board(image_bgr).detection


def search_board(image_bgr: np.ndarray) -> Search:
    t0 = time.perf_counter()
    img = _bgr(image_bgr)
    H, W = img.shape[:2]
    small, fx, fy = img, 1.0, 1.0
    if H * W > PROPOSAL_PIXELS:
        small = cv2.resize(img, ((W + 1) // 2, (H + 1) // 2), interpolation=cv2.INTER_AREA)
        fx, fy = small.shape[1] / W, small.shape[0] / H
    proposals = _proposals(small, fx, fy)
    grids, found, best_fail = [], [], None
    for cover, (X0, Y0, sx, sy) in proposals[:MAX_GRIDS]:
        if time.perf_counter() - t0 > BUDGET:
            break
        r = int(np.ceil(1.0 / min(fx, fy))) + 2
        fit = _refine(img, X0 / fx, Y0 / fy, sx / fx, sy / fy, r)
        if fit is None:
            continue
        fit = _refine(img, *fit, 2) or fit
        if any(_near(fit, g) for g, _ in found):
            continue
        ok, score, why, white = check_start(img, *fit)
        if ok and any(check_start(img, *shifted)[0] for shifted in _shifted(fit)):
            ok, why = False, "a grid moved by one square fits as well"
        grids.append((_corners(*fit), ok, why))
        if ok:
            found.append((fit, Detection(_corners(*fit), (fit[2] + fit[3]) / 2, round(score * cover, 3), white)))
        elif best_fail is None:
            best_fail = (fit, why)
    seconds = time.perf_counter() - t0
    if found:
        # the largest board; of boards within 10 % of its size, the best score
        top = max(d.cell for _, d in found)
        det = max((d for _, d in found if d.cell >= 0.9 * top), key=lambda d: d.score)
        return Search(det, "found", "", grids, seconds)
    if best_fail is None:
        return Search(None, "no_grid", "no 8x8 grid of equally spaced lines with cells of 16 to 150 px", grids,
                      seconds)
    (X0, Y0, sx, sy), why = best_fail
    return Search(None, "not_start", f"the 8x8 grid at ({X0:.0f}, {Y0:.0f}) with {(sx + sy) / 2:.0f} px cells is "
                                     f"not a board in the start position: {why}", grids, seconds)


def find_grids(image_bgr: np.ndarray, budget: float = BUDGET, max_grids: int = MAX_GRIDS) -> list:
    """Every 8x8 grid of equally spaced lines on the image, refined at full resolution as search_board refines them,
    the thinnest best covered lines first: (X0, Y0, sx, sy) in edge coordinates. What the squares show is not
    checked here (search_board checks the start position, read_position a game in progress)."""
    t0 = time.perf_counter()
    img = _bgr(image_bgr)
    H, W = img.shape[:2]
    small, fx, fy = img, 1.0, 1.0
    if H * W > PROPOSAL_PIXELS:
        small = cv2.resize(img, ((W + 1) // 2, (H + 1) // 2), interpolation=cv2.INTER_AREA)
        fx, fy = small.shape[1] / W, small.shape[0] / H
    out = []
    for _, (X0, Y0, sx, sy) in _proposals(small, fx, fy)[:max_grids]:
        if time.perf_counter() - t0 > budget:
            break
        r = int(np.ceil(1.0 / min(fx, fy))) + 2
        fit = _refine(img, X0 / fx, Y0 / fy, sx / fx, sy / fy, r)
        if fit is None:
            continue
        fit = _refine(img, *fit, 2) or fit
        if not any(_near(fit, g) for g in out):
            out.append(fit)
    return out


def corners_to_grid(corners) -> tuple:
    """Corner-pixel centres TL, TR, BR, BL of an upright board -> (X0, Y0, sx, sy) in edge coordinates (the inverse
    of the corners that Detection holds)."""
    c = np.asarray(corners, np.float64).reshape(4, 2)
    return float(c[0, 0]), float(c[0, 1]), (c[2, 0] - c[0, 0] + 1) / 8.0, (c[2, 1] - c[0, 1] + 1) / 8.0


# ---- edge maps and runs ---------------------------------------------------------------------------------------
def _bgr(image: np.ndarray) -> np.ndarray:
    img = np.asarray(image)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return np.ascontiguousarray(img, dtype=np.uint8)


def steps(img: np.ndarray):
    """Largest per-channel step to the next pixel: gx (H, W-1) between columns x and x+1, gy (H-1, W) between rows
    y and y+1. A cell boundary between columns x and x+1 lies at edge coordinate x + 1."""
    def top(d):
        c = cv2.split(d)
        return cv2.max(cv2.max(c[0], c[1]), c[2]) if len(c) == 3 else c[0]
    return top(cv2.absdiff(img[:, 1:], img[:, :-1])), top(cv2.absdiff(img[1:], img[:-1]))


def _runs(b: np.ndarray, lo: int, hi: int):
    """Vertical runs of ones in a 0/1 uint8 map: (column, first row, end row exclusive), lo <= length <= hi."""
    m = b.view(np.int8)
    z = np.zeros((1, m.shape[1]), np.int8)
    d = np.diff(np.concatenate([z, m, z]), axis=0)
    ys, xs = np.nonzero(d == 1)
    ye, xe = np.nonzero(d == -1)
    o, p = np.lexsort((ys, xs)), np.lexsort((ye, xe))
    xs, ys, ye = xs[o], ys[o], ye[p]
    n = ye - ys
    k = (n >= lo) & (n <= hi)
    return xs[k].astype(np.float64), ys[k].astype(np.float64), ye[k].astype(np.float64)


def _proposals(small: np.ndarray, fx: float, fy: float) -> list:
    """Candidate grids (thinness, (X0, Y0, sx, sy)) in the coordinates of `small` (edge coordinates: pixel i spans
    [i, i+1)), the thinnest best covered lines first."""
    gx, gy = steps(small)
    f = min(fx, fy)
    s_lo, s_hi = MIN_CELL * f * (1 - SAME), MAX_CELL * max(fx, fy) * (1 + SAME)
    lo, hi = int(8 * s_lo * (1 - EXTENT_SLACK)) - 2, int(8 * s_hi * 1.35) + 3
    maps = []
    for g, kernel in ((gx, (GAP, 1)), (gy, (1, GAP))):
        b = cv2.threshold(g, EDGE_STEP - 1, 1, cv2.THRESH_BINARY)[1]
        maps.append(cv2.morphologyEx(b, cv2.MORPH_CLOSE, np.ones(kernel, np.uint8)))
    bx, by = maps
    cands = set()
    open_x = cv2.morphologyEx(bx, cv2.MORPH_OPEN, np.ones((lo, 1), np.uint8))
    pos, a0, a1 = _runs(open_x, lo, hi)
    for X0, s, q0, q1 in _line_groups(pos + 1, a0, a1, s_lo, s_hi):
        Y0 = _along(by, X0, s, q0, q1)
        if Y0 is not None:
            cands.add((round(X0, 1), Y0, round(s, 2), round(s, 2)))
    open_y = cv2.morphologyEx(by, cv2.MORPH_OPEN, np.ones((1, lo), np.uint8))
    pos, a0, a1 = _runs(np.ascontiguousarray(open_y.T), lo, hi)
    for Y0, s, q0, q1 in _line_groups(pos + 1, a0, a1, s_lo, s_hi):
        X0 = _along(bx.T, Y0, s, q0, q1)
        if X0 is not None:
            cands.add((X0, round(Y0, 1), round(s, 2), round(s, 2)))
    scored = []
    for c in cands:
        cov = coverage(bx, by, *c)
        if cov is None:
            continue
        on, mid = cov
        thin = ((on - mid)[:7].mean(), (on - mid)[7:].mean())
        if ((on[:7] >= COVER_LINE).sum() >= 6 and (on[7:] >= COVER_LINE).sum() >= 6 and on.mean() >= COVER_MEAN
                and max(thin) >= MIN_THIN[0] and sum(thin) / 2 >= MIN_THIN[1]):
            scored.append((float(sum(thin) / 2), c))
    scored.sort(key=lambda t: (-t[0], t[1]))
    return _unique(scored)


def _line_groups(pos, a0, a1, s_lo, s_hi) -> list:
    """Runs (lines across at `pos`, extent [a0, a1) along) of one board and at least six equally spaced positions
    -> (P0, s, q0, q1): the outer boundary across the lines, the cell size, and the lines' extent along.

    The inner lines of a board all run over the board's whole length. Clutter next to the board can lengthen a
    run by a few pixels, so the lines of one board are the runs that cover the extent of a seed run (and are
    not much longer); every run is tried as the seed, largest groups first."""
    out = set()
    n = len(pos)
    if n < 6:
        return []
    length = a1 - a0
    t = 2.0 + 0.012 * length
    cover = ((a0[None, :] <= a0[:, None] + t[:, None]) & (a1[None, :] >= a1[:, None] - t[:, None])
             & (length[None, :] <= 1.35 * length[:, None]))
    seen = set()
    for i in np.argsort(-cover.sum(axis=1), kind="stable"):
        mem = np.nonzero(cover[i])[0]
        if len(mem) < 6:
            break
        key = tuple(mem.tolist())
        if key in seen:
            continue
        seen.add(key)
        q0, q1 = float(a0[i]), float(a1[i])
        s_ext = (q1 - q0) / 8.0
        if not s_lo * (1 - EXTENT_SLACK) <= s_ext <= s_hi * (1 + EXTENT_SLACK):
            continue
        lines = _merge(np.sort(pos[mem]))
        for p0, s, ks in _chains(lines, s_ext):
            if not s_lo <= s <= s_hi or abs(s - s_ext) > EXTENT_SLACK * s_ext:
                continue
            hits = set(ks)
            for kk in range(ks[0] - 1, ks[-1] - 4):  # seven inner lines kk..kk+6, at most one of them unseen
                if sum(k in hits for k in range(kk, kk + 7)) >= 6:
                    out.add((round(p0 + (kk - 1) * s, 1), round(s, 2), q0, q1))
    return sorted(out)


def _along(b: np.ndarray, P0: float, s: float, q0: float, q1: float):
    """Where the board starts along its lines: the offset whose seven inner cross lines are best covered by the
    edges of b (rows of b: steps along the lines, row r is the boundary at r + 1; columns: across them, only the
    board's inner part is read). Searched within 0.6 cell of the lines' own extent; None if out of the map."""
    c_lo, c_hi = int(round(P0 + 0.25 * s)), int(round(P0 + 7.75 * s))
    q_min, q_max = min(q0, q1 - 8 * s), max(q0, q1 - 8 * s)
    lo, hi = max(int(np.floor(q_min - 0.6 * s)), 0), min(int(np.ceil(q_max + 8.6 * s)) + 2, b.shape[0])
    if c_lo < 0 or c_hi > b.shape[1] or hi - lo < 8:
        return None
    prof = b[lo:hi, c_lo:c_hi].mean(axis=1)
    prof = np.maximum(prof, np.maximum(np.r_[0.0, prof[:-1]], np.r_[prof[1:], 0.0]))  # one row either way
    offsets = np.arange(np.floor(q_min - 0.6 * s), np.ceil(q_max + 0.6 * s) + 1)
    idx = np.round(offsets[:, None] + np.arange(1, 8)[None, :] * s).astype(int) - 1 - lo
    ok = (idx.min(axis=1) >= 0) & (idx.max(axis=1) < len(prof))
    if not ok.any():
        return None
    score = np.where(ok, prof[np.clip(idx, 0, len(prof) - 1)].sum(axis=1), -1.0)
    best = offsets[score >= score.max() - 1e-9]
    return float(best[len(best) // 2])


def _merge(xs: np.ndarray, tol: float = 1.5) -> np.ndarray:
    """Sorted positions with neighbours within tol joined (an anti-aliased line is two runs side by side)."""
    if len(xs) == 0:
        return xs
    groups, cur = [], [xs[0]]
    for x in xs[1:]:
        if x - cur[-1] <= tol:
            cur.append(x)
        else:
            groups.append(np.mean(cur))
            cur = [x]
    groups.append(np.mean(cur))
    return np.array(groups)


def _chains(lines: np.ndarray, s_ext: float) -> list:
    """Equally spaced subsets of the sorted line positions with a spacing near s_ext: (p0, s, indices) with
    position p0 + k * s for every index k; grown one line at a time, one missing line allowed between two."""
    out, seen = [], set()
    n = len(lines)
    for i in range(n):
        for j in range(i + 1, n):
            s0 = lines[j] - lines[i]
            if s0 < (1 - EXTENT_SLACK) * s_ext:
                continue
            if s0 > (1 + EXTENT_SLACK) * s_ext:
                break
            ks, ps = [0, 1], [lines[i], lines[j]]
            for direction in (1, -1):
                while True:
                    k_fit, p_fit = np.polyfit(ks, ps, 1) if len(ks) > 2 else (ps[1] - ps[0], ps[0])
                    edge_k = max(ks) if direction > 0 else min(ks)
                    tol = max(1.5, SAME * k_fit)
                    nxt = None
                    for step in (1, 2):
                        k = edge_k + direction * step
                        want = p_fit + k * k_fit
                        d = np.abs(lines - want)
                        m = int(np.argmin(d))
                        if d[m] <= tol:
                            nxt = (k, lines[m])
                            break
                    if nxt is None or len(ks) >= 12:
                        break
                    ks.append(nxt[0])
                    ps.append(nxt[1])
            if len(ks) < 6:
                continue
            order = np.argsort(ks)
            ks = [ks[o] for o in order]
            ps = [ps[o] for o in order]
            key = tuple(round(p, 1) for p in ps)
            if key in seen:
                continue
            seen.add(key)
            s, p0 = np.polyfit(ks, ps, 1)
            base = ks[0]
            out.append((float(p0 + base * s), float(s), [k - base for k in ks]))
    return out


def _unique(scored: list) -> list:
    """(coverage, grid) best first -> the same without grids within a fifth of a cell of a better one."""
    out = []
    for cov, c in scored:
        if not any(abs(c[0] - d[0]) < 0.2 * c[2] and abs(c[1] - d[1]) < 0.2 * c[2] and abs(c[2] - d[2]) < SAME * c[2]
                   for _, d in out):
            out.append((cov, c))
    return out


def coverage(bx: np.ndarray, by: np.ndarray, X0: float, Y0: float, sx: float, sy: float):
    """Fraction of each inner line's length that is edge (within 2 px): 7 lines between files, then 7 between
    ranks; and along the middles of the cells beside them, one pixel wide (low on a board, high in a photo).
    Returns (at the lines (14,), at the middles (14,)) or None if the grid is not inside the maps."""
    on, mid = [], []
    for b, P0, Q0, sp, sq in ((bx, X0, Y0, sx, sy), (by.T, Y0, X0, sy, sx)):
        q_lo, q_hi = int(round(Q0 + 0.16 * sq)), int(round(Q0 + 8 * sq - 0.16 * sq))
        if q_lo < 0 or q_hi > b.shape[0] or q_hi - q_lo < 8:
            return None
        for k in range(1, 8):
            c = int(round(P0 + k * sp)) - 1
            if c - 2 < 0 or c + 3 > b.shape[1]:
                return None
            on.append(float(b[q_lo:q_hi, c - 2:c + 3].max(axis=1).mean()))
            mid.append(float(b[q_lo:q_hi, int(round(P0 + (k - 0.5) * sp)) - 1].mean()))
    return np.array(on), np.array(mid)


# ---- refinement at full resolution --------------------------------------------------------------------------
def _peak(profile: np.ndarray, want: float, r: int):
    """Sub-pixel position of the strongest step within r of `want` (index into profile), or None."""
    a, b = int(np.floor(want - r)), int(np.ceil(want + r)) + 1
    if a < 1 or b > len(profile) - 1:
        return None
    win = profile[a:b]
    c = a + int(np.argmax(win))
    base = float(win.min())
    w = np.maximum(profile[c - 1:c + 2] - base, 0.0)
    if w.sum() <= 0:
        return None
    return float((w * np.arange(c - 1, c + 2)).sum() / w.sum()), float(profile[c] - base)


def _fit_lines(profile: np.ndarray, P0: float, s: float, r: int):
    """Inner line positions from a summed step profile (index c = boundary at c + 1) -> fitted (P0, s) or None."""
    ks, ps = [], []
    for k in range(1, 8):
        pk = _peak(profile, P0 + k * s - 1, r)
        if pk is not None and pk[1] > 0:
            ks.append(k)
            ps.append(pk[0] + 1)
    while len(ks) >= 6:
        s_fit, p_fit = np.polyfit(ks, ps, 1)
        res = np.abs(np.array(ps) - (p_fit + s_fit * np.array(ks)))
        if res.max() <= 1.0 + 0.01 * s_fit:
            return float(p_fit), float(s_fit)
        worst = int(np.argmax(res))
        del ks[worst], ps[worst]
    return None


def _refine(img: np.ndarray, X0: float, Y0: float, sx: float, sy: float, r: int):
    """(X0, Y0, sx, sy) in full-resolution edge coordinates fitted to the 7 + 7 inner lines, or None."""
    H, W = img.shape[:2]
    xa, xb = int(np.floor(X0)) - r - 2, int(np.ceil(X0 + 8 * sx)) + r + 3
    ya, yb = int(np.floor(Y0)) - r - 2, int(np.ceil(Y0 + 8 * sy)) + r + 3
    xa, ya, xb, yb = max(xa, 0), max(ya, 0), min(xb, W), min(yb, H)
    if xb - xa < 8 * MIN_CELL or yb - ya < 8 * MIN_CELL:
        return None
    gx, gy = steps(img[ya:yb, xa:xb])
    r0, r1 = int(Y0 + 0.3 * sy) - ya, int(Y0 + 7.7 * sy) - ya
    c0, c1 = int(X0 + 0.3 * sx) - xa, int(X0 + 7.7 * sx) - xa
    if r0 < 0 or c0 < 0 or r1 > gx.shape[0] or c1 > gy.shape[1]:
        return None
    px = gx[r0:r1].sum(axis=0, dtype=np.float64)
    py = gy[:, c0:c1].sum(axis=1, dtype=np.float64)
    fx = _fit_lines(px, X0 - xa, sx, r)
    fy = _fit_lines(py, Y0 - ya, sy, r)
    if fx is None or fy is None:
        return None
    (X, sx2), (Y, sy2) = fx, fy
    if abs(sx2 - sy2) > SAME * (sx2 + sy2) / 2 or not MIN_CELL - 0.5 <= (sx2 + sy2) / 2 <= MAX_CELL + 0.5:
        return None
    return X + xa, Y + ya, sx2, sy2


def _near(a, b) -> bool:
    return abs(a[0] - b[0]) < 0.25 * a[2] and abs(a[1] - b[1]) < 0.25 * a[3] and abs(a[2] - b[2]) < SAME * a[2]


def _shifted(fit):
    X0, Y0, sx, sy = fit
    return [(X0 - sx, Y0, sx, sy), (X0 + sx, Y0, sx, sy), (X0, Y0 - sy, sx, sy), (X0, Y0 + sy, sx, sy)]


def _corners(X0: float, Y0: float, sx: float, sy: float) -> np.ndarray:
    """Edge coordinates of the outer boundary -> centres of the corner pixels, TL, TR, BR, BL."""
    x1, y1 = X0 + 8 * sx - 1, Y0 + 8 * sy - 1
    return np.float32([[X0, Y0], [x1, Y0], [x1, y1], [X0, y1]])


# ---- the start position ----------------------------------------------------------------------------------------
def check_start(img: np.ndarray, X0: float, Y0: float, sx: float, sy: float):
    """Do the 8x8 cells of this grid show the start position? Returns (ok, score 0..1, reason, white edge)."""
    H, W = img.shape[:2]
    if X0 < -0.5 or Y0 < -0.5 or X0 + 8 * sx > W + 0.5 or Y0 + 8 * sy > H + 0.5:
        return False, 0.0, "the grid runs off the image", ""
    xa, ya = max(int(np.floor(X0)) - 2, 0), max(int(np.floor(Y0)) - 2, 0)
    xb, yb = min(int(np.ceil(X0 + 8 * sx)) + 2, W), min(int(np.ceil(Y0 + 8 * sy)) + 2, H)
    crop = img[ya:yb, xa:xb]
    corners = _corners(X0, Y0, sx, sy) - np.float32([xa, ya])
    # the tracker's own view: warp, cell regions, orientation and occupancy fit of its start check
    gray = V.warp_board(crop, corners, WARP)
    regions = V.cell_regions(WARP, "none")
    feat = V.cell_features(gray, regions)
    orient = detect_orientation(feat, regions)
    dst = np.float32([[0, 0], [WARP - 1, 0], [WARP - 1, WARP - 1], [0, WARP - 1]])
    colour = cv2.warpPerspective(crop, cv2.getPerspectiveTransform(corners, dst), (WARP, WARP),
                                 flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    means = np.array([colour[y0:y1, x0:x1].reshape(-1, 3).mean(axis=0) for y0, y1, x0, x1 in regions])
    rows = orient.white_edge in ("bottom", "top")
    edge = feat.edge.reshape(8, 8)
    means = means.reshape(8, 8, 3)
    if not rows:  # a board on its side: files 3-6 are the empty ones, so look at it turned
        edge, means = edge.T, means.transpose(1, 0, 2)
    parity = (np.add.outer(np.arange(8), np.arange(8)) % 2).astype(bool)
    middle = np.zeros((8, 8), bool)
    middle[2:6] = True
    m0 = means[middle & ~parity].mean(axis=0)
    m1 = means[middle & parity].mean(axis=0)
    gap = float(np.linalg.norm(m0 - m1))
    if gap < MIN_COLOUR_GAP:
        return False, 0.0, "the middle squares are not two colours", orient.white_edge
    own = np.where(parity[..., None], m1, m0)
    other = np.where(parity[..., None], m0, m1)
    alt = (np.linalg.norm(means - other, axis=2) - np.linalg.norm(means - own, axis=2)) / gap
    alternation = float(alt[middle].min())
    if alternation < MIN_ALTERNATION:
        return False, 0.0, "the middle squares do not alternate between two colours", orient.white_edge
    le = np.log(edge + V.OCC_EPS)
    edge_gap = min(float(le[~middle & (parity == p)].min() - le[middle & (parity == p)].max()) for p in (0, 1))
    if edge_gap < MIN_EDGE_GAP:
        return False, 0.0, "pieces stand in the middle ranks or squares at the ends are empty", orient.white_edge
    labels = np.array([orient.sq_of_cell[c] // 8 in (0, 1, 6, 7) for c in range(64)])
    _, errors = V.fit_occupancy(feat.edge, labels, V.colour_classes())
    if errors:
        return False, 0.0, "the occupied squares are not the start position", orient.white_edge
    if orient.margin < ORIENT_MIN:
        return False, 0.0, "the pieces at the two ends look alike (white and black cannot be told apart)", \
            orient.white_edge
    score = min(1.0, alternation) * min(1.0, edge_gap / 1.0)
    return True, float(score), "", orient.white_edge


# ---- a game in progress -----------------------------------------------------------------------------------------
@dataclass
class Reading:
    """What a grid shows, square by square (index = square, a1 = 0), as read_position saw it."""
    ok: bool                # the grid shows a board: its squares' own colours are two and alternate
    reason: str             # why not ("" when ok)
    occ: np.ndarray         # (64,) -1 empty .. +1 occupied
    white: np.ndarray       # (64,) -1 black piece .. +1 white piece (0: not known, or the square reads empty)
    tint: np.ndarray        # (64,) how far the square's own background is from its colour, in colour gaps
    highlight: tuple        # the two squares of a clear last-move highlight, or ()
    colours: np.ndarray     # (2, 3) BGR of the plain squares of the two colour classes ((row + col) % 2 on the image)
    plain: int              # squares that show their own plain colour and alternate with their neighbours
    feat: V.Features | None = None  # the cell features of the warped board (for stillness checks)
    cell: float = 0.0       # px

    def sure(self) -> bool:
        """Every square's occupancy is read with confidence (a piece's colour may be unsure: it then counts for
        neither colour)."""
        return bool(self.ok and (np.abs(self.occ) >= SURE).all())

    def state(self) -> str:
        """64 characters, a1 first: '.' empty, 'w' / 'b' a piece of that colour, '?' not sure."""
        out = []
        for s in range(64):
            if abs(self.occ[s]) < SURE:
                out.append("?")
            elif self.occ[s] < 0:
                out.append(".")
            else:
                out.append("w" if self.white[s] >= SURE else "b" if self.white[s] <= -SURE else "?")
        return "".join(out)


def _split(values: np.ndarray, labels: np.ndarray):
    """The threshold on values with the fewest labels on the wrong side (True above), ties to the middle of the
    widest gap (as vision.fit_occupancy, for one class)."""
    order = np.argsort(values)
    v, lab = values[order], labels[order]
    best = None
    for i in range(len(v) + 1):
        err = int(lab[:i].sum() + (~lab[i:]).sum())
        lo = v[i - 1] if i > 0 else v[0] - 1.0
        hi = v[i] if i < len(v) else v[-1] + 1.0
        key = (err, -(hi - lo))
        if best is None or key < best[0]:
            best = (key, (lo + hi) / 2.0)
    return best[1]


def _silhouettes(cells: np.ndarray, backs: np.ndarray, tol: float, ring: np.ndarray, inner: np.ndarray):
    """Per square: the piece's silhouette (every pixel inside the square's edge that cannot be reached from the
    background band near its sides through pixels like the square's own background; a piece's fill inside its
    outline counts even where it has the background's colour), as (part of the square it covers, mean gray of the
    silhouette shrunk by a pixel). The square's outermost pixels are left out: on a zoomed page they blend the two
    square colours. Also the chroma (BGR max - min) of the mean colour of the silhouette's darkest fifth (a piece's
    outline or fill, never background enclosed by it): pieces are grey, so a piece seen through a tint drawn over it
    has the tint's chroma there, and one with the tint under it does not."""
    area, gray, chroma = np.zeros(len(cells)), np.full(len(cells), np.nan), np.zeros(len(cells))
    weights = np.float32([0.114, 0.587, 0.299])
    kernel = np.ones((3, 3), np.uint8)
    for i, (patch, back) in enumerate(zip(cells, backs)):
        like = ((np.linalg.norm(patch - back, axis=2) <= tol) & inner).astype(np.uint8)
        _, lab = cv2.connectedComponents(like, connectivity=4)
        sides = set(np.unique(lab[ring]).tolist()) - {0}
        sil = inner & ~np.isin(lab, list(sides))
        area[i] = sil.mean()
        if area[i] >= MIN_SILHOUETTE:
            core = cv2.erode(sil.astype(np.uint8), kernel) > 0
            px = patch[core] if core.sum() >= 4 else patch[sil]
            g = px @ weights
            gray[i] = float(g.mean())
            dark = px[g <= np.percentile(g, 20)].mean(axis=0)
            chroma[i] = float(dark.max() - dark.min())
    return area, gray, chroma


def read_position(img: np.ndarray, X0: float, Y0: float, sx: float, sy: float, board, white_at: str) -> Reading:
    """A game in progress, the mid-game check next to check_start: do the 8x8 cells of this grid show a board, and
    what stands on every square, read with White at `white_at`? `board` is the last position known (the squares
    that changed since are the few that do not fit it).

    The squares' own backgrounds (a band inside their sides) must be two colours that alternate, on at least
    MIN_PLAIN squares (a few may be tinted or covered). Occupancy is the tracker's edge energy, measured from the
    known empty squares of the same colour and split into two clusters at the widest gap. A piece's colour is the
    brightness of its silhouette, split at the threshold that fits the known white and black pieces best. No fixed
    threshold decides a square: the splits come from this picture. A clear last-move highlight (exactly two
    tinted squares) is reported as well."""
    zero = np.zeros(64)
    cell = (sx + sy) / 2

    def fail(reason, colours=np.zeros((2, 3)), plain=0):
        return Reading(False, reason, zero, zero, zero, (), colours, plain, None, cell)

    H, W = img.shape[:2]
    if X0 < -0.5 or Y0 < -0.5 or X0 + 8 * sx > W + 0.5 or Y0 + 8 * sy > H + 0.5:
        return fail("the grid runs off the image")
    img = _bgr(img)
    xa, ya = max(int(np.floor(X0)) - 2, 0), max(int(np.floor(Y0)) - 2, 0)
    xb, yb = min(int(np.ceil(X0 + 8 * sx)) + 2, W), min(int(np.ceil(Y0 + 8 * sy)) + 2, H)
    crop = img[ya:yb, xa:xb]
    corners = _corners(X0, Y0, sx, sy) - np.float32([xa, ya])
    gray = V.warp_board(crop, corners, WARP)
    feat = V.cell_features(gray, V.cell_regions(WARP, "none"))
    dst = np.float32([[0, 0], [WARP - 1, 0], [WARP - 1, WARP - 1], [0, WARP - 1]])
    colour = cv2.warpPerspective(crop, cv2.getPerspectiveTransform(corners, dst), (WARP, WARP),
                                 flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    cs = WARP // 8
    cells = colour.reshape(8, cs, 8, cs, 3).transpose(0, 2, 1, 3, 4).reshape(64, cs, cs, 3)
    b0 = max(1, int(round(RING[0] * cs)))
    b1 = max(b0 + 1, int(round(RING[1] * cs)))
    ring = np.zeros((cs, cs), bool)
    ring[b0:b1, b0:cs - b0] = ring[cs - b1:cs - b0, b0:cs - b0] = True
    ring[b0:cs - b0, b0:b1] = ring[b0:cs - b0, cs - b1:cs - b0] = True
    backs = np.median(cells[:, ring], axis=1)  # (64, 3): every square's own background
    cls = V.colour_classes()
    colours = np.array([np.median(backs[cls == k], axis=0) for k in (0, 1)])
    gap = float(np.linalg.norm(colours[0] - colours[1]))
    if gap < MIN_COLOUR_GAP:
        return fail("the squares are not two colours", colours)
    d_own = np.linalg.norm(backs - colours[cls], axis=1)
    d_other = np.linalg.norm(backs - colours[1 - cls], axis=1)
    tint = d_own / gap
    plain = int((((d_other - d_own) / gap >= MIN_ALTERNATION) & (tint <= OFF_COLOUR)).sum())
    if plain < MIN_PLAIN:
        return fail(f"only {plain} of 64 squares show the board's two alternating colours", colours, plain)
    sq_of_cell = Orientation(white_at).sq_of_cell
    known = np.array([board.squares[sq_of_cell[c]] for c in range(64)])
    labels = known != "."
    # occupancy: log edge energy above the known empty squares of the same colour, split at the widest gap
    le = np.log(feat.edge.astype(np.float64) + V.OCC_EPS)
    base = np.array([np.median(le[(cls == k) & ~labels]) if ((cls == k) & ~labels).any() else
                     np.median(le[cls == k]) for k in (0, 1)])
    x = le - base[cls]
    xs = np.sort(x)
    i = int(np.argmax(np.diff(xs)))
    thr = (xs[i] + xs[i + 1]) / 2.0
    spread = float(np.median(x[x > thr]) - np.median(x[x <= thr]))
    occ = np.clip((x - thr) / max(0.25 * spread, 1e-6), -1.0, 1.0)
    # piece colour: the silhouette's brightness, split where the known pieces' colours fit best
    tol = float(np.clip(SILHOUETTE[0] * gap, SILHOUETTE[1], SILHOUETTE[2]))
    inner = np.zeros((cs, cs), bool)
    inner[b0:cs - b0, b0:cs - b0] = True
    area, bright, chroma = _silhouettes(cells, backs, tol, ring, inner)
    seen = (occ > 0) & ~np.isnan(bright)
    if seen.any():  # a piece seen through a tint over it (its own colour unknown): left out
        bright[seen & (chroma > max(TINTED_PIECE[0], TINTED_PIECE[1] * float(np.median(chroma[seen]))))] = np.nan
    white = np.zeros(64)
    is_white = np.array([p.isupper() for p in known])
    use = (occ >= SURE) & labels & ~np.isnan(bright) & (tint <= OFF_COLOUR)
    if is_white[use].any() and (~is_white[use]).any():
        t = _split(bright[use], is_white[use])
        hi, lo = bright[use & (bright > t)], bright[use & (bright <= t)]
        if len(hi) and len(lo):
            scale = max(0.25 * float(np.median(hi) - np.median(lo)), 1e-6)
            seen = (occ > 0) & ~np.isnan(bright)
            white[seen] = np.clip((bright[seen] - t) / scale, -1.0, 1.0)
    # a clear last-move highlight: exactly two tinted squares
    order = np.argsort(-tint)
    highlight = ()
    if tint[order[1]] >= HIGHLIGHT and tint[order[2]] <= HIGHLIGHT / 2:
        highlight = tuple(sorted(int(sq_of_cell[c]) for c in order[:2]))
    cell_of_sq = np.argsort(sq_of_cell)
    return Reading(True, "", occ[cell_of_sq], white[cell_of_sq], tint[cell_of_sq], highlight, colours, plain, feat,
                   cell)


# ---- a picture for diagnosis ------------------------------------------------------------------------------------
def draw_search(image_bgr: np.ndarray, search: Search, max_side: int = 1280) -> np.ndarray:
    """A small copy of the image with every checked grid (red: rejected, green: the board found)."""
    img = _bgr(image_bgr).copy()
    thick = max(1, int(round(max(img.shape[:2]) / max_side)) * 2)
    for corners, ok, _ in search.grids:
        if not ok:
            cv2.polylines(img, [np.int32(np.round(corners))], True, (0, 0, 255), thick)
    d = search.detection
    if d is not None:
        c = d.corners.astype(np.float64)
        for k in range(9):
            a = c[0] + (c[3] - c[0]) * k / 8
            b = c[1] + (c[2] - c[1]) * k / 8
            cv2.line(img, tuple(int(v) for v in np.round(a)), tuple(int(v) for v in np.round(b)), (0, 200, 0), thick)
            a = c[0] + (c[1] - c[0]) * k / 8
            b = c[3] + (c[2] - c[3]) * k / 8
            cv2.line(img, tuple(int(v) for v in np.round(a)), tuple(int(v) for v in np.round(b)), (0, 200, 0), thick)
    scale = min(1.0, max_side / max(img.shape[:2]))
    if scale < 1:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    text = f"board, cell {d.cell:.1f} px, white at {d.white_at}" if d else f"no board: {search.code}"
    cv2.putText(img, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
    return img
