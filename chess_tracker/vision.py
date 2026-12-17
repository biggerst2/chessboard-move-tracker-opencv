"""Board warp, per-cell features, change scores, noise estimate and occupancy fit (numpy + cv2)."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

PATCH_SIZE = 8
PATCH_FLOOR = 4.0       # gray levels: patches with less contrast are not rescaled (flat cells)
CHANGE_EPS = 10.0       # edge units added before the log in the change score (keeps flat cells quiet)
OCC_EPS = 1.0           # edge units added before the log in the occupancy score
SIGMA_FLOOR = (0.5, 0.35)  # (patch in gray levels, log-edge) noise floors


@dataclass
class Features:
    patch: np.ndarray   # (64, 8, 8) contrast-normalised patch
    edge: np.ndarray    # (64,) mean gradient magnitude
    mean: np.ndarray    # (64,) mean gray
    contrast: np.ndarray  # (64,) std of the raw 8x8 patch
    img: np.ndarray | None = None  # the warped gray image (kept for representatives only)

    @property
    def log_edge(self) -> np.ndarray:
        return np.log(self.edge + CHANGE_EPS)


def warp_board(frame_bgr: np.ndarray, corners, size: int = 256) -> np.ndarray:
    """Top-down gray float32 board; corners TL, TR, BR, BL in image pixels; TL maps to (0, 0)."""
    gray = frame_bgr if frame_bgr.ndim == 2 else cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    src = np.asarray(corners, np.float32).reshape(4, 2)
    dst = np.float32([[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]])
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(gray.astype(np.float32), M, (size, size), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)


def _standardise(img: np.ndarray) -> np.ndarray:
    return (img - img.mean()) / max(float(img.std()), 1e-3)


class ShiftEstimator:
    """Global camera shake against the first frame, around the board: phase correlation, then two
    Lucas-Kanade (Gauss-Newton) steps on the standardised images for sub-pixel accuracy. The caller decides
    how large a shift it trusts (TrackerConfig.max_shift)."""

    def __init__(self, frame_bgr: np.ndarray, corners, margin: int = 60, border: int = 10):
        h, w = frame_bgr.shape[:2]
        c = np.asarray(corners, np.float32).reshape(4, 2)
        x0, y0 = (max(int(v) - margin, 0) for v in c.min(axis=0))
        x1, y1 = (min(int(v) + margin, lim) for v, lim in zip(c.max(axis=0), (w, h)))
        self.box = (y0, y1, x0, x1)
        self.size = (x1 - x0, y1 - y0)
        self.window = cv2.createHanningWindow(self.size, cv2.CV_32F)
        self.ref = self._crop(frame_bgr)
        self.inner = (slice(border, -border), slice(border, -border))
        r = _standardise(self.ref)
        self.ref_n = r[self.inner]
        self.gx = (cv2.Scharr(r, cv2.CV_32F, 1, 0) / 32.0)[self.inner]
        self.gy = (cv2.Scharr(r, cv2.CV_32F, 0, 1) / 32.0)[self.inner]
        a = np.array([[(self.gx * self.gx).sum(), (self.gx * self.gy).sum()],
                      [(self.gx * self.gy).sum(), (self.gy * self.gy).sum()]], np.float64)
        self.a_inv = np.linalg.inv(a) if abs(np.linalg.det(a)) > 1e-9 else None

    def _crop(self, frame_bgr):
        y0, y1, x0, x1 = self.box
        gray = frame_bgr if frame_bgr.ndim == 2 else cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        return gray[y0:y1, x0:x1].astype(np.float32)

    def shift(self, frame_bgr: np.ndarray):
        """(dx, dy) such that the current frame is the first frame moved by (dx, dy)."""
        cur = self._crop(frame_bgr)
        (dx, dy), _resp = cv2.phaseCorrelate(self.ref, cur, self.window)
        if self.a_inv is not None:
            for _ in range(2):
                m = np.float32([[1, 0, dx], [0, 1, dy]])
                w = cv2.warpAffine(cur, m, self.size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                   borderMode=cv2.BORDER_REPLICATE)
                e = _standardise(w)[self.inner] - self.ref_n
                step = self.a_inv @ np.array([(e * self.gx).sum(), (e * self.gy).sum()])
                dx, dy = dx - float(step[0]), dy - float(step[1])
        return float(dx), float(dy)


def photometric_normalise(gray: np.ndarray, ref_mean: float, ref_std: float) -> np.ndarray:
    return (gray - gray.mean()) / max(float(gray.std()), 1.0) * ref_std + ref_mean


def fit_tone(cur: np.ndarray, ref: np.ndarray, bins: int = 64, min_count: int = 40):
    """Monotone piecewise-linear tone curve that maps the gray levels of `cur` onto those of `ref` (the same
    board seen before an exposure / gamma change). Per gray-level bin of `cur`: the median of `cur` and the
    median of `ref` at the same pixels, so the few cells that really changed do not move the curve.
    Returns (xs, ys) for np.interp, or None."""
    a, b = cur.ravel(), ref.ravel()
    lo, hi = float(a.min()), float(a.max())
    idx = np.minimum(((a - lo) / max(hi - lo, 1e-6) * bins).astype(np.int64), bins - 1)
    order = np.argsort(idx, kind="stable")
    xs, ys, start = [], [], 0
    for n in np.bincount(idx, minlength=bins):
        if n >= min_count:
            sel = order[start:start + n]
            xs.append(float(np.median(a[sel])))
            ys.append(float(np.median(b[sel])))
        start += n
    if len(xs) < 3:
        return None
    return np.array(xs), np.maximum.accumulate(np.array(ys))


def apply_tone(gray: np.ndarray, curve) -> np.ndarray:
    return np.interp(gray, curve[0], curve[1]).astype(np.float32)


def cell_regions(size: int, near_edge: str = "none") -> list:
    """64 (y0, y1, x0, x1) inner regions, index = row*8 + col, row 0 at the top of the warped image."""
    cs = size / 8.0
    out = []
    for row in range(8):
        for col in range(8):
            y0, x0 = row * cs, col * cs
            ys = (y0 + 0.25 * cs, y0 + 0.75 * cs)
            xs = (x0 + 0.25 * cs, x0 + 0.75 * cs)
            # sample the half of the cell farthest from the camera: [0.15, 0.55] measured from the far edge
            if near_edge == "bottom":
                ys = (y0 + 0.15 * cs, y0 + 0.55 * cs)
            elif near_edge == "top":
                ys = (y0 + 0.45 * cs, y0 + 0.85 * cs)
            elif near_edge == "right":
                xs = (x0 + 0.15 * cs, x0 + 0.55 * cs)
            elif near_edge == "left":
                xs = (x0 + 0.45 * cs, x0 + 0.85 * cs)
            out.append((int(round(ys[0])), int(round(ys[1])), int(round(xs[0])), int(round(xs[1]))))
    return out


def edge_image(gray: np.ndarray) -> np.ndarray:
    g = cv2.GaussianBlur(gray, (3, 3), 0)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def cell_features(gray: np.ndarray, regions) -> Features:
    mag = edge_image(gray)
    patch = np.empty((64, PATCH_SIZE, PATCH_SIZE), np.float32)
    edge = np.empty(64, np.float32)
    mean = np.empty(64, np.float32)
    for i, (y0, y1, x0, x1) in enumerate(regions):
        reg = gray[y0:y1, x0:x1]
        patch[i] = cv2.resize(reg, (PATCH_SIZE, PATCH_SIZE), interpolation=cv2.INTER_AREA)
        edge[i] = mag[y0:y1, x0:x1].mean()
        mean[i] = reg.mean()
    patch -= patch.mean(axis=(1, 2), keepdims=True)
    contrast = patch.std(axis=(1, 2))
    patch /= np.maximum(contrast, PATCH_FLOOR)[:, None, None]
    return Features(patch, edge, mean, contrast)


def raw_differences(a: Features, b: Features):
    """Gain-invariant patch difference in gray levels of the stronger patch, and log edge difference."""
    scale = np.maximum(np.maximum(a.contrast, b.contrast), PATCH_FLOOR)
    dp = np.abs(a.patch - b.patch).mean(axis=(1, 2)) * scale
    de = np.abs(a.log_edge - b.log_edge)
    return dp, de


def change_scores(a: Features, b: Features, sigma) -> np.ndarray:
    dp, de = raw_differences(a, b)
    return np.maximum(dp / sigma[0], de / sigma[1])


def estimate_noise(feature_list, percentile: float = 95.0, floor=SIGMA_FLOOR):
    dps, des = [], []
    for a, b in zip(feature_list[:-1], feature_list[1:]):
        dp, de = raw_differences(a, b)
        dps.append(dp)
        des.append(de)
    if not dps:
        return float(floor[0]), float(floor[1])
    return (max(float(np.percentile(np.concatenate(dps), percentile)), floor[0]),
            max(float(np.percentile(np.concatenate(des), percentile)), floor[1]))


def colour_classes() -> np.ndarray:
    """Parity class of each warped cell: 0 if (row+col) even, else 1."""
    return np.array([(i // 8 + i % 8) % 2 for i in range(64)])


def fit_occupancy(edge, labels, colour_class):
    """Per colour class: threshold on log edge with the fewest misclassified cells.

    Returns ({class: (thr, margin)}, misclassified count). Ties -> midpoint of the widest gap; margin = a quarter
    of the gap between the largest empty and the smallest occupied value (the score ramps over the middle half
    of the gap, so cells near their own cluster stay confident when noise moves them a little), floored at
    0.1 * |thr| (and 0.05)."""
    le = np.log(np.asarray(edge, np.float64) + OCC_EPS)
    labels = np.asarray(labels, bool)
    fit, errors = {}, 0
    for cls in (0, 1):
        sel = np.asarray(colour_class) == cls
        v, lab = le[sel], labels[sel]
        order = np.argsort(v)
        v, lab = v[order], lab[order]
        best = None
        for i in range(len(v) + 1):
            # threshold between v[i-1] and v[i]: cells below are empty
            err = int(lab[:i].sum() + (~lab[i:]).sum())
            lo = v[i - 1] if i > 0 else v[0] - 1.0
            hi = v[i] if i < len(v) else v[-1] + 1.0
            key = (err, -(hi - lo))
            if best is None or key < best[0]:
                best = (key, (lo + hi) / 2.0)
        thr = best[1]
        errors += best[0][0]
        emp, occ = v[~lab], v[lab]
        gap = (occ.min() - emp.max()) if len(emp) and len(occ) else 1.0
        margin = max(gap / 4.0, 0.1 * abs(thr), 0.05)
        fit[cls] = (float(thr), float(margin))
    return fit, errors


def occupancy_score(edge, fit, colour_class) -> np.ndarray:
    le = np.log(np.asarray(edge, np.float64) + OCC_EPS)
    thr = np.array([fit[c][0] for c in colour_class])
    margin = np.array([fit[c][1] for c in colour_class])
    return np.clip((le - thr) / margin, -1.0, 1.0)
