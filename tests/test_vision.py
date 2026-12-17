import unittest

import cv2
import numpy as np

from helpers import OPERA, Timed
from chess_tracker import vision as V
from chess_tracker.movegen import Board
from chess_tracker.synth import THEME_NAMES, THEMES, CameraSim, add_noise, cell_of, render_position
from chess_tracker.tracker import TrackerConfig, detect_orientation

CORNERS = np.float32([[0, 0], [255, 0], [255, 255], [0, 255]])
REGIONS = V.cell_regions(256, "none")
CFG = TrackerConfig()


def feats(img, regions=REGIONS):
    return V.cell_features(V.warp_board(img, CORNERS), regions)


def after(n):
    b = Board()
    for m in OPERA[:n]:
        b.push(m)
    return b


def gray_of(bgr):
    return float(cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2GRAY)[0, 0])


class TestVision(Timed, unittest.TestCase):
    def test_warp_reproduces_cell_means(self):
        light, dark = THEMES["brown_board"][:2]
        img = render_position(Board("8/8/8/8/8/8/8/8 w - - 0 1"), "brown_board", coords=False)
        f = feats(img)
        for c in range(64):
            want = gray_of(light) if (c // 8 + c % 8) % 2 == 0 else gray_of(dark)
            self.assertAlmostEqual(float(f.mean[c]), want, delta=1.0)

    def test_noise_floor_on_identical_frames(self):
        img = render_position(Board(), "brown_board")
        sig = V.estimate_noise([feats(img) for _ in range(6)])
        self.assertEqual(sig, tuple(float(s) for s in V.SIGMA_FLOOR))

    def test_highlight_is_invisible(self):
        rng = np.random.default_rng(1)
        b, last = after(20), OPERA[19]
        for theme in THEME_NAMES:
            base = render_position(b, theme)
            hl = render_position(b, theme, last_move=last)
            sig = V.estimate_noise([feats(add_noise(base, 1, rng)) for _ in range(6)])
            for _ in range(3):
                z = V.change_scores(feats(add_noise(base, 1, rng)), feats(add_noise(hl, 1, rng)), sig)
                self.assertLess(z.max(), CFG.tau_stab, theme)

    def test_check_glow_is_visible(self):
        rng = np.random.default_rng(2)
        b = after(21)  # 11. Bxb5+
        self.assertTrue(b.in_check())
        r, c = cell_of(b.king_sq(b.turn))
        for theme in THEME_NAMES:
            off = render_position(b, theme)
            on = render_position(b, theme, check_glow=True)
            sig = V.estimate_noise([feats(add_noise(off, 1, rng)) for _ in range(6)])
            z = V.change_scores(feats(add_noise(off, 1, rng)), feats(add_noise(on, 1, rng)), sig)
            self.assertGreaterEqual(z[r * 8 + c], CFG.ramp[1], theme)

    def test_occupancy_fit_on_start(self):
        labels = np.array([c // 8 in (0, 1, 6, 7) for c in range(64)])
        for theme in THEME_NAMES:
            f = feats(render_position(Board(), theme))
            fit, errors = V.fit_occupancy(f.edge, labels, V.colour_classes())
            self.assertEqual(errors, 0, theme)
            q = V.occupancy_score(f.edge, fit, V.colour_classes())
            self.assertTrue(((q > 0) == labels).all(), theme)

    def test_orientation_four_rotations(self):
        img = render_position(Board(), "brown_board")
        for k, want in enumerate(("bottom", "right", "top", "left")):
            o = detect_orientation(feats(np.ascontiguousarray(np.rot90(img, k))))
            self.assertEqual(o.white_edge, want)
            self.assertGreaterEqual(o.margin, 4.0)
        for edge in ("top", "left", "right"):  # upright glyphs, board turned
            o = detect_orientation(feats(render_position(Board(), "grey", white_at=edge)))
            self.assertEqual(o.white_edge, edge)
            self.assertEqual(o.square(*cell_of(0, edge)), 0)

    def test_shift_estimator(self):
        cam = CameraSim(3)
        frame = cam.project(render_position(Board(), "brown_board", coords=False), 0)
        est = V.ShiftEstimator(frame, cam.corners)
        for dx, dy in ((2, -1), (-2, 2), (0, 0), (1, 1)):
            sx, sy = est.shift(np.roll(frame, (dy, dx), axis=(0, 1)))
            self.assertAlmostEqual(sx, dx, delta=0.1)
            self.assertAlmostEqual(sy, dy, delta=0.1)


if __name__ == "__main__":
    unittest.main()
