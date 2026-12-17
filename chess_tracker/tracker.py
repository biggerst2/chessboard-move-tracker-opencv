"""MoveTracker: stable frames -> the one legal move (or pair, take-back, re-anchor) that explains the change."""
from __future__ import annotations

import collections
import math
from dataclasses import dataclass, field

import numpy as np

from . import vision as V
from .movegen import Board, Move, pgn as make_pgn

CAL_QUIET = 8.0      # gray levels: largest patch difference allowed between calibration frames
ORIENT_MIN = 4.0     # gray levels: required brightness difference between the white and the black end
NUDGE_COST = 0.25    # change cost of a piece nudged inside its own cell beside a move (an unexplained cell costs 1)
CASTLE_ROOK = {(7, 5): Move(4, 6), (0, 3): Move(4, 2), (63, 61): Move(60, 62), (56, 59): Move(60, 58)}
ROOK_OF_KING = {(k.from_sq, k.to_sq): rook for rook, k in CASTLE_ROOK.items()}


@dataclass
class TrackerConfig:
    warp_size: int = 256
    near_edge: str = "none"
    stable_frames: int = 2
    noise_window: int = 6
    noise_percentile: float = 95.0
    sigma_floor: tuple = V.SIGMA_FLOOR
    sigma_ema: float = 0.1
    tau_stab: float = 3.0
    ramp: tuple = (3.0, 6.0)
    commit_cost: float = 0.6
    commit_margin: float = 1.0
    occ_weight: float = 1.0
    confirm_frames: int = 1
    confirm_frames_suspicious: int = 5
    promotion: str = "q"
    reanchor_max_cells: int = 2
    retract_depth: int = 2
    white_at: str | None = None
    uncertain_report_every: int = 30
    register: bool | None = None  # camera-shake compensation; None = on when near_edge != "none"
    max_shift: float = 8.0        # px of shake corrected around the calibrated camera position; beyond: reported
    tint_under_piece: bool | None = None  # last-move cells may change look; None = on when near_edge == "none"


@dataclass
class Event:
    kind: str
    ply: int = 0
    san: str = ""
    uci: str = ""
    side: str = ""
    fen: str = ""
    plies: int = 0
    candidates: list = field(default_factory=list)
    message: str = ""


class Orientation:
    """white_edge = the warped-image edge that holds White's back rank."""

    def __init__(self, white_edge: str, margin: float = math.inf):
        if white_edge not in ("bottom", "top", "left", "right"):
            raise ValueError(f"bad white edge {white_edge!r}")
        self.white_edge = white_edge
        self.margin = margin
        self.sq_of_cell = np.array([self.square(c // 8, c % 8) for c in range(64)])
        self.cell_of_sq = np.argsort(self.sq_of_cell)

    def square(self, row: int, col: int) -> int:
        e = self.white_edge
        f, r = {"bottom": (col, 7 - row), "top": (7 - col, row), "left": (row, col), "right": (7 - row, 7 - col)}[e]
        return r * 8 + f

    def __repr__(self):
        return f"Orientation({self.white_edge!r})"


def detect_orientation(features: V.Features, regions=None) -> Orientation:
    """Start frame only: ranks run along the axis with more edge energy at both ends; White's end is brighter."""
    e = features.edge.reshape(8, 8)
    m = features.mean.reshape(8, 8)
    cls = V.colour_classes().reshape(8, 8)
    along_rows = e[[0, 1, 6, 7], :].sum() > e[:, [0, 1, 6, 7]].sum()
    if not along_rows:
        e, m, cls = e.T, m.T, cls.T
    empty_mean = {c: m[2:6][cls[2:6] == c].mean() for c in (0, 1)}
    delta = {}
    for name, rows in (("low", [6, 7]), ("high", [0, 1])):
        delta[name] = float(np.mean([m[r, c] - empty_mean[cls[r, c]] for r in rows for c in range(8)]))
    white, black = ("low", "high") if delta["low"] >= delta["high"] else ("high", "low")
    edge = {("low", True): "bottom", ("high", True): "top", ("low", False): "right", ("high", False): "left"}
    return Orientation(edge[(white, bool(along_rows))], delta[white] - delta[black])


@dataclass
class Hyp:
    cost: float
    kind: str           # none, reanchor, moves, retract, retract2, line
    back: int           # plies taken back first (0, 1, 2)
    seq: tuple          # moves played after the take-back
    base: Board         # position the sequence starts from
    suspicious: bool = False
    steps: tuple = ()   # line: ((hypothesis, representative), ...) followed over several stable pictures

    @property
    def cls(self):
        return "nomove" if self.kind in ("none", "reanchor") else (self.back, tuple(m.uci() for m in self.seq))

    def text(self) -> str:
        if self.kind == "line":
            return " / ".join(h.text() for h, _ in self.steps)
        if self.kind == "none":
            return "(no move)"
        if self.kind == "reanchor":
            return "(re-anchor)"
        b, sans = self.base.copy(), []
        for m in self.seq:
            sans.append(b.san(m))
            b.push(m)
        return " ".join(["<<" * self.back] * bool(self.back) + sans)


class MoveTracker:
    """Follows a game from the standard start position, or from a known position `board` (a game in progress).
    From a known position the orientation must be known too (config.white_at: it is only found from the start
    layout), calibration learns occupancy from that position's own pieces, and last_move is the move that led to
    it (on screens its cells may show the last-move tint). moves are the plies after the start board; event ply
    numbers and the PGN go on from the start board's move number. prior: plies already played from `board` (the last
    plies of a game followed before, at most config.retract_depth are of use): they are this tracker's first moves,
    the position shown is the one after them, and a take-back of them is recognised (seen against the picture of the
    position shown, as the pictures before it were never seen here)."""

    def __init__(self, corners, config: TrackerConfig | None = None, board: Board | None = None,
                 last_move: Move | None = None, prior=()):
        self.config = cfg = config or TrackerConfig()
        self.corners = np.asarray(corners, np.float32).reshape(4, 2)
        self.regions = V.cell_regions(cfg.warp_size, cfg.near_edge)
        self.register = cfg.register if cfg.register is not None else cfg.near_edge != "none"
        self.tint = cfg.tint_under_piece if cfg.tint_under_piece is not None else cfg.near_edge == "none"
        self.classes = V.colour_classes()
        self.state = "calibrating"
        self.start = board.copy() if board is not None else Board()
        self.board = self.start.copy()
        self._undos = []
        self.moves: list[Move] = []
        for m in prior:
            self._undos.append(self.board.push(m))
            self.moves.append(m)
        self._start_layout = self.board.squares == Board().squares
        if not self._start_layout and not cfg.white_at:
            raise ValueError("a position other than the start needs config.white_at: the orientation is only found "
                             "from the start layout")
        self.last_move = last_move
        self.ply0 = 2 * (self.start.fullmove - 1) + (self.start.turn == "b")  # plies played before the start board
        self.last_stable = 0           # frame number of the last stable frame while tracking (0: none yet)
        self.misfit = False            # the last stable picture fitted no hypothesis at all (not even ambiguously)
        self.orientation: Orientation | None = None
        self._behind = None            # camera: square -> the square behind it (where a tall piece leans)
        self.frame_no = 0
        self.sigma = self.sigma0 = None
        self._shift = None
        self._shift_origin = np.zeros(2)   # mean shake of the calibration frames (the camera's home position)
        self._ref_stats = None
        self._tones: list = []             # tone curves adopted after exposure changes, applied in order
        self._ring = collections.deque(maxlen=max(cfg.noise_window, cfg.stable_frames + 1) + 1)
        self._quiet = collections.deque(maxlen=cfg.stable_frames)
        self._run = 0                  # frames in the current quiet run while calibrating
        self._unsettled = 0            # frames since the last stable frame while tracking
        self._reps: list = []          # representatives of P_{k-2}, P_{k-1}, P_k (None if never seen)
        self._fit = None
        self._pending = (None, 0)
        self._early: list = []         # cells seen changed in the stable frames since the last commit
        self._amb = None               # (pictures, lines) since an ambiguous picture: later moves may settle it
        self._last_unc = None          # (features, frame number) of the last uncertain report
        self._last_hyps: list = []
        self._last_R = None
        self._last_wait = None
        self.pgn_text = make_pgn(self.moves, start=self.start)

    # ---- frame loop -----------------------------------------------------------------------------
    def update(self, frame_bgr: np.ndarray) -> list:
        cfg = self.config
        self.frame_no += 1
        corners, d = self.corners, (0.0, 0.0)
        if self.register:
            if self._shift is None:
                self._shift = V.ShiftEstimator(frame_bgr, corners)
            else:
                d = self._shift.shift(frame_bgr)
            off = np.subtract(d, self._shift_origin)
            if np.abs(off).max() > cfg.max_shift:  # bumped beyond the shake correction: this frame is unusable
                self._quiet.append(False)
                return self._unsettled_frame(f"camera moved ({off[0]:+.0f}, {off[1]:+.0f}) px, more than the "
                                             f"{cfg.max_shift:.0f} px shake correction, recalibrate;")
            corners = corners + np.float32(d)
        gray = V.warp_board(frame_bgr, corners, cfg.warp_size)
        if self._ref_stats is not None:
            gray = V.photometric_normalise(gray, *self._ref_stats)
        for curve in self._tones:
            gray = V.apply_tone(gray, curve)
        feat = V.cell_features(gray, self.regions)
        prev = self._ring[-1][1] if self._ring else None
        self._ring.append((gray, feat, d))
        events = []
        if self.state == "calibrating":
            events = self._calibrate(prev, feat)
            if self.state == "calibrating" or prev is None:
                return events
            # calibrated on the quiet run that this frame ended: track this frame normally
        z = V.change_scores(feat, prev, self.sigma)
        self._quiet.append(bool(z.max() < cfg.tau_stab))
        if len(self._quiet) < cfg.stable_frames or not all(self._quiet):
            return events + self._unsettled_frame("board moving:")
        self._unsettled = 0
        self.last_stable = self.frame_no
        self._update_sigma(prev, feat)
        frames = list(self._ring)[-(cfg.stable_frames + 1):]
        img = np.mean([g for g, _, _ in frames], axis=0)
        R = V.cell_features(img, self.regions)
        R.img = img
        return events + self._evaluate(R)

    def _unsettled_frame(self, message: str) -> list:
        """No stable frame: say so every uncertain_report_every frames (camera bumped, a hand, flicker)."""
        self._pending = (None, 0)
        if self.state == "calibrating":
            return self._waiting()
        self._unsettled += 1
        if self._unsettled < self.config.uncertain_report_every:
            return []
        self._unsettled = 0
        return [Event("uncertain", ply=self.ply0 + len(self.moves), fen=self.board.fen(),
                      message=f"{message} no stable frame for {self.config.uncertain_report_every} frames")]

    def _calibrate(self, prev, feat) -> list:
        """Start on the first W quiet frames, or on a quiet run of at least N+1 frames that the new frame ends."""
        cfg = self.config
        W, n_min = cfg.noise_window, cfg.stable_frames + 1
        quiet = prev is not None and V.raw_differences(prev, feat)[0].max() <= CAL_QUIET
        ring = list(self._ring)
        if quiet:
            self._run += 1
            if self._run >= W and self._try_start(ring[-W:]):
                return [self._calibrated_event()]
        else:
            if n_min <= self._run and self._try_start(ring[-1 - min(self._run, W):-1]):
                return [self._calibrated_event()]
            self._run = 1
        return self._waiting()

    def _waiting(self) -> list:
        cfg = self.config
        if self.frame_no < cfg.noise_window:
            return []
        if self._last_wait is None or self.frame_no - self._last_wait >= cfg.uncertain_report_every:
            self._last_wait = self.frame_no
            return [Event("uncertain", message="waiting for a quiet start position" if self._start_layout
                          else "waiting for a quiet picture of the known position")]
        return []

    def _try_start(self, frames) -> bool:
        cfg = self.config
        mean_img = np.mean([g for g, _, _ in frames], axis=0)
        R = V.cell_features(mean_img, self.regions)
        R.img = mean_img
        orient = Orientation(cfg.white_at) if cfg.white_at else detect_orientation(R, self.regions)
        # the start board's own occupancy (for the standard start: ranks 1, 2, 7 and 8)
        labels = np.array([self.board.squares[orient.sq_of_cell[c]] != "." for c in range(64)])
        fit, err = V.fit_occupancy(R.edge, labels, self.classes)
        if err or orient.margin < ORIENT_MIN:
            return False
        self.sigma0 = self.sigma = V.estimate_noise([f for _, f, _ in frames], cfg.noise_percentile,
                                                    cfg.sigma_floor)
        self._ref_stats = (float(mean_img.mean()), float(mean_img.std()))
        self._shift_origin = np.mean([d for _, _, d in frames], axis=0)
        self.orientation, self._fit, self._reps = orient, fit, [R]
        self._behind = self._behind_map()
        self.state = "tracking"
        self._quiet.extend([True] * cfg.stable_frames)
        self._ring = collections.deque(list(self._ring)[-(cfg.stable_frames + 1):], maxlen=cfg.stable_frames + 1)
        return True

    def _calibrated_event(self) -> Event:
        o = self.orientation
        row, col = divmod(int(o.cell_of_sq[0]), 8)
        return Event("calibrated", fen=self.board.fen(),
                     message=f"white at {o.white_edge}, a1 at row {row} col {col}, "
                             f"sigma=({self.sigma[0]:.2f}, {self.sigma[1]:.2f})")

    def _update_sigma(self, a: V.Features, b: V.Features) -> None:
        cfg = self.config
        dp, de = V.raw_differences(a, b)
        pair = (np.percentile(dp, cfg.noise_percentile), np.percentile(de, cfg.noise_percentile))
        self.sigma = tuple(
            float(max(min((1 - cfg.sigma_ema) * s + cfg.sigma_ema * p, 3 * s0), 0.5 * s0, f))
            for s, p, s0, f in zip(self.sigma, pair, self.sigma0, cfg.sigma_floor))

    def _sigma_rep(self):
        """Representatives are means of N+1 frames: their noise is lower by sqrt(N+1)."""
        k = math.sqrt(self.config.stable_frames + 1)
        return np.maximum(np.array(self.sigma) / k, self.config.sigma_floor)

    # ---- hypotheses ------------------------------------------------------------------------------
    def _legal(self, b: Board) -> list:
        return [m for m in b.legal_moves() if m.promo in (None, self.config.promotion)]

    def _board_back(self, n: int) -> Board:
        b = self.board.copy()
        for u in reversed(self._undos[len(self._undos) - n:]):
            b.pop(u)
        return b

    def _rep(self, back: int):
        return self._reps[-1 - back] if back < len(self._reps) else None

    def _predict(self, base: Board, seq, ref: Board | None = None) -> tuple:
        """What the picture after seq from base shows, against the picture of ref (default base)."""
        ref = base if ref is None else ref
        b = base.copy()
        dont = np.zeros(64, bool)
        if ref.in_check():
            dont[ref.king_sq(ref.turn)] = True
        for m in seq:
            b.push(m)
        if (seq or ref is not base) and b.in_check():
            dont[b.king_sq(b.turn)] = True
        changed = np.fromiter((x != y for x, y in zip(ref.squares, b.squares)), bool, 64)
        occ = np.fromiter((x != "." for x in b.squares), bool, 64)
        spill = np.zeros(64, bool)
        if self._behind is not None:
            # camera: a tall piece's top reaches into the cell behind it, so a cell behind a changed cell may
            # change look (its change does not count), and if it is empty it may look occupied (nor does that)
            spill[self._behind[changed & (self._behind >= 0)]] = True
            dont |= spill & ~changed
        return changed, occ, dont, spill & ~occ

    def _behind_map(self):
        """Square -> the square behind it as seen from the camera (row/col step away from near_edge), or -1."""
        step = {"bottom": (-1, 0), "top": (1, 0), "left": (0, 1), "right": (0, -1)}.get(self.config.near_edge)
        if step is None:
            return None
        out = np.full(64, -1)
        for c in range(64):
            r, col = divmod(c, 8)
            r2, c2 = r + step[0], col + step[1]
            if 0 <= r2 < 8 and 0 <= c2 < 8:
                out[self.orientation.sq_of_cell[c]] = self.orientation.sq_of_cell[r2 * 8 + c2]
        return out

    def _tinted(self, back: int, base: Board) -> np.ndarray:
        """Online boards paint the last-move tint under the piece: those cells may change look without a move."""
        keep = np.zeros(64)
        j = len(self.moves) - back
        m = self.moves[j - 1] if j >= 1 else self.last_move  # at the start board: the move that led to it, if known
        if self.tint and m is not None:
            cells = [m.from_sq, m.to_sq]
            if base.squares[m.to_sq] in "Kk":
                cells += list(ROOK_OF_KING.get((m.from_sq, m.to_sq), ()))
            keep[cells] = 1.0
        return keep

    def _costs(self, y, q, preds, keep, occ0, nudge: bool):
        cfg = self.config
        C, O, D, L = (np.array([p[i] for p in preds], np.float64) for i in range(4))
        err = np.abs(y[None] - C) * (1 - D) * (1 - keep[None] * (1 - C))
        change = err.sum(1)
        if nudge and cfg.reanchor_max_cells > 0:
            # a piece nudged inside its own cell beside the move (occupied before and after, seen occupied)
            # costs NUDGE_COST instead of a whole unexplained cell, for at most reanchor_max_cells cells
            mask = (1 - C) * O * occ0[None] * (q > 0)[None]
            save = np.sort(np.maximum(err - NUDGE_COST, 0.0) * mask, axis=1)[:, -cfg.reanchor_max_cells:]
            change = change - save.sum(1)
        # occupancy is evidence where something changed (predicted or seen): a cell that stayed as it was is not
        # held against any hypothesis because its occupancy reading is off (e.g. a tall piece's top behind it)
        occ = (np.maximum(0.0, 1.0 - q[None] * (2 * O - 1)) / 2 * (1 - L) * np.maximum(C, y[None])).sum(1)
        return change + cfg.occ_weight * occ, occ

    def _observed(self, R, back: int, sig):
        ref = self._rep(back)
        if ref is None:
            return None
        z = V.change_scores(R, ref, sig)
        r0, r1 = self.config.ramp
        y = np.clip((z - r0) / (r1 - r0), 0.0, 1.0)
        return y[self.orientation.cell_of_sq]

    def _pairs(self, base: Board, y, exclude_first=None) -> list:
        out = []
        for m1 in self._legal(base):
            if m1 == exclude_first or y[m1.from_sq] < 0.5:
                continue
            b1 = base.copy()
            b1.push(m1)
            out += [(m1, m2) for m2 in self._legal(b1) if y[m2.from_sq] >= 0.5]
        return out

    def _setup(self, R, sig, tier: int):
        """Tier 1: none, re-anchor, single moves; 2: pairs; 3: take back 1 (+0/1/2 plies); 4: take back 2
        (+0/1 ply). Returns what the costs need, or None."""
        back = {1: 0, 2: 0, 3: 1, 4: 2}[tier]
        if back > len(self.moves) or back > self.config.retract_depth:
            return None
        y = self._observed(R, back, sig)
        ref = None
        if y is None and back:
            # the position taken back to was never seen here (the tracker started after it, with prior plies): the
            # change is seen against the picture of the position now, and predicted against it
            y = self._observed(R, 0, sig)
            ref = self.board
        if y is None:
            return None
        base = self._board_back(back)
        if tier == 1:
            seqs = [()] + [(m,) for m in self._legal(base)]
        elif tier == 2:
            seqs = self._pairs(base, y)
        else:
            done = self.moves[-back]  # replaying the ply that was taken back is the shorter take-back
            seqs = [()] + [(m,) for m in self._legal(base) if m != done]
            if tier == 3:
                seqs += self._pairs(base, y, exclude_first=done)
        if not seqs:
            return None
        keep = self._tinted(back, base)
        if ref is not None:
            keep = np.maximum(keep, self._tinted(0, ref))  # the tint of the move shown now may go as well
        occ0 = np.fromiter((p != "." for p in (base if ref is None else ref).squares), bool, 64)
        return back, y, base, seqs, [self._predict(base, s, ref) for s in seqs], keep, occ0

    def _hyps(self, setup, q, tier: int, nudge: bool) -> list:
        cfg = self.config
        back, y, base, seqs, preds, keep, occ0 = setup
        costs, occs = self._costs(y, q, preds, keep, occ0, nudge)
        kind0 = ("none", "retract", "retract2")[back]
        hyps = [Hyp(float(c), "moves" if (s and not back) else kind0, back, s, base) for c, s in zip(costs, seqs)]
        if tier == 2 and self._early:
            # a stable frame since the last commit already showed the second ply without the first one:
            # the pair is out of order (e.g. a piece knocked before the other side moved), it cannot commit
            for h in hyps:
                m1, m2 = h.seq
                own = {m2.from_sq, m2.to_sq} - {m1.from_sq, m1.to_sq}
                if any(not e[m1.from_sq] and any(e[c] for c in own) for e in self._early):
                    h.cost += cfg.commit_margin
        if tier == 1:
            for h in hyps:
                if len(h.seq) == 1:
                    m = h.seq[0]
                    king = CASTLE_ROOK.get((m.from_sq, m.to_sq))
                    h.suspicious = (base.squares[m.from_sq] in "Rr" and king is not None
                                    and king in base.legal_moves())
            changed, occ_k, dont, _ = preds[0]
            cells = np.nonzero((y > 0) & ~dont & (keep == 0))[0]
            if (0 < len(cells) <= cfg.reanchor_max_cells and y[cells].max() >= 0.5
                    and occ_k[cells].all() and (q[cells] > 0).all()):
                hyps.append(Hyp(float(occs[0] * cfg.occ_weight), "reanchor", 0, (), base))
        return hyps

    def _decide(self, hyps):
        hyps.sort(key=lambda h: h.cost)
        best = hyps[0]
        runner = next((h for h in hyps[1:] if h.cls != best.cls), None)
        margin = runner.cost - best.cost if runner else math.inf
        ok = best.cost <= self.config.commit_cost and margin >= self.config.commit_margin - 1e-9
        return ok, best

    def _search(self, R, q, sig, nudge: bool, cache: dict):
        hyps, ok, best = [], False, None
        for tier in range(1, 5):
            if tier not in cache:
                cache[tier] = self._setup(R, sig, tier)
            if cache[tier] is None:
                continue
            hyps += self._hyps(cache[tier], q, tier, nudge)
            ok, best = self._decide(hyps)
            # a forward pair can be the same picture as a take-back (a piece went back, or on along its line,
            # while the other side moved): it commits only if it also beats the take-back tiers
            if ok and not (best.back == 0 and len(best.seq) == 2):
                break
        return hyps, ok, best

    def _explain(self, R):
        """All tiers; if nothing commits, all tiers again with nudged pieces allowed beside a move.
        Returns (hypotheses, committable, best, change seen against rep[k])."""
        sig = self._sigma_rep()
        q = V.occupancy_score(R.edge, self._fit, self.classes)[self.orientation.cell_of_sq]
        cache = {}
        out = self._search(R, q, sig, False, cache)
        if not out[1] and out[2] is not None:
            nudged = self._search(R, q, sig, True, cache)
            if nudged[1] or nudged[2].cost < out[2].cost:
                out = nudged
        return out + (cache[1][1] if cache.get(1) else np.zeros(64),)

    def _fits(self, best) -> bool:
        return best is not None and best.cost <= self.config.commit_cost

    def _branch(self, line, pictures, R):
        """Commit a line (one hypothesis per picture) on a copy of the state, explain R from there, restore.
        Returns (committable, best)."""
        live = (self.board, self.moves, self._undos, self._reps, self._fit, self._early, self._amb, self.pgn_text)
        self.board, self.moves, self._undos, self._reps = self.board.copy(), self.moves[:], self._undos[:], self._reps[:]
        try:
            for h, Ri in zip(line, pictures):
                self._commit(h, Ri)
            q = V.occupancy_score(R.edge, self._fit, self.classes)[self.orientation.cell_of_sq]
            return self._search(R, q, self._sigma_rep(), False, {})[1:]
        finally:
            (self.board, self.moves, self._undos, self._reps, self._fit, self._early, self._amb,
             self.pgn_text) = live

    def _settle(self, R):
        """An earlier stable picture fitted several lines equally well (e.g. a pair and a take-back that look the
        same, with a different side to move). Follow every line that the new picture continues with a committable
        move; when only one line goes on, commit it. Returns None when the new picture continues no line."""
        cfg = self.config
        pictures, lines = self._amb
        following = len(pictures) > 1  # beyond the ambiguous picture: the plain search from P_k has nothing to add
        if V.change_scores(R, pictures[-1], self._sigma_rep()).max() <= cfg.ramp[0]:
            return [] if following else None  # the same picture again
        nexts = [(line,) + self._branch(line, pictures, R) for line in lines]
        going = [(line, nxt) for line, ok, nxt in nexts
                 if ok and nxt.kind == "moves" and not nxt.back and not nxt.suspicious]
        if not going:
            return [] if following else None  # e.g. a hand: wait for the next picture
        cost = min(nxt.cost for _, nxt in going)
        rivals = [nxt for _, ok, nxt in nexts if nxt is not None and not ok and nxt.cost < cost + cfg.commit_margin]
        steps = [tuple(zip(line + [nxt], pictures + [R])) for line, nxt in going]
        if len(going) == 1 and not rivals and all(h.cost <= cfg.commit_cost for h in going[0][0]):
            self._pending, self.state, self._last_unc = (None, 0), "tracking", None
            return self._commit(Hyp(cost, "line", 0, (), self.board, steps=steps[0]), R)
        if rivals or len(pictures) >= 6:
            self._amb = None  # a line that is ambiguous in itself, or too long: leave it to resolve()
            return None
        self._amb = (pictures + [R], [line + [nxt] for line, nxt in going])
        self._last_hyps = [Hyp(nxt.cost, "line", 0, (), self.board, steps=s) for (_, nxt), s in zip(going, steps)]
        self._last_unc, self._last_R, self.state = (R, self.frame_no), R, "uncertain"
        return [Event("uncertain", ply=self.ply0 + len(self.moves), fen=self.board.fen(), message="ambiguous",
                      candidates=[(h.text(), round(h.cost, 3)) for h in self._last_hyps])]

    def _evaluate(self, R) -> list:
        cfg = self.config
        self.misfit = False
        if self._amb is not None:
            settled = self._settle(R)
            if settled is not None:
                return settled
        hyps, ok, best, y0 = self._explain(R)
        ref = self._reps[-1]
        if not self._fits(best) and R.img is not None and ref is not None and ref.img is not None:
            # the exposure or tone curve may have changed since rep[k]: map R onto it and look again; keep the
            # curve only if it makes the frame fit and takes away changed cells (a global change, not a hand)
            curve = V.fit_tone(R.img, ref.img)
            if curve is not None:
                img = V.apply_tone(R.img, curve)
                R2 = V.cell_features(img, self.regions)
                R2.img = img
                again = self._explain(R2)
                if self._fits(again[2]) and (again[3] >= 0.5).sum() + 2 <= (y0 >= 0.5).sum():
                    self._adopt_tone(curve)
                    R, (hyps, ok, best, y0) = R2, again
        if ok:
            key = best.cls
            count = self._pending[1] + 1 if self._pending[0] == key else 1
            self._pending = (key, count)
            need = cfg.confirm_frames_suspicious if best.suspicious else cfg.confirm_frames
            if count < need:
                return []
            self._pending = (None, 0)
            self.state = "tracking"
            self._last_unc = None
            return self._commit(best, R)
        self._pending = (None, 0)
        self._early = (self._early + [y0 >= 0.5])[-8:]
        self.misfit = not self._fits(best)
        if self._fits(best):  # ambiguous: keep the lines that blocked the commit for later moves to settle
            lines = {}
            for h in hyps:
                if h.cost < best.cost + cfg.commit_margin:
                    lines.setdefault(h.cls, h)
            self._amb = ([R], [[h] for h in lines.values()]) if len(lines) <= 4 else None
        self.state = "uncertain"
        report = self._last_unc is None
        if not report:
            r0 = cfg.ramp[0]
            report = (V.change_scores(R, self._last_unc[0], self._sigma_rep()).max() > r0
                      or self.frame_no - self._last_unc[1] >= cfg.uncertain_report_every)
        if not report:
            return []
        self._last_unc = (R, self.frame_no)
        self._last_hyps, self._last_R = hyps[:5], R
        msg = "ambiguous" if self._fits(best) else "no hypothesis fits"
        cands = [(h.text(), round(h.cost, 3)) for h in self._last_hyps]
        return [Event("uncertain", ply=self.ply0 + len(self.moves), fen=self.board.fen(), candidates=cands,
                      message=msg)]

    def _adopt_tone(self, curve) -> None:
        """Map every later frame, and the frames already in the ring, through the fitted tone curve."""
        self._tones.append(curve)
        self._early = []  # seen through the old tone
        grays = [(V.apply_tone(g, curve), d) for g, _, d in self._ring]
        self._ring = collections.deque(((g, V.cell_features(g, self.regions), d) for g, d in grays),
                                       maxlen=self._ring.maxlen)

    def resolve(self, index: int) -> list:
        """Commit the index-th candidate of the last uncertain event by hand."""
        if not self._last_hyps or not 0 <= index < len(self._last_hyps):
            return []
        h = self._last_hyps[index]
        self._last_hyps, self._last_unc, self.state = [], None, "tracking"
        return self._commit(h, self._last_R)

    # ---- commits ---------------------------------------------------------------------------------
    def _commit(self, h: Hyp, R) -> list:
        if h.kind == "line":
            return [e for step, Ri in h.steps for e in self._commit(step, Ri)]
        events = []
        self._early, self._amb = [], None
        if h.kind == "none":
            return events
        if h.kind == "reanchor":
            self._reps[-1] = R
            events.append(Event("reanchor", ply=self.ply0 + len(self.moves), fen=self.board.fen(),
                                message="re-anchored"))
        if h.back:
            for _ in range(h.back):
                self.board.pop(self._undos.pop())
                self.moves.pop()
                if self._reps:
                    self._reps.pop()
            self._reps = self._reps or [None]
            if not h.seq:  # R shows the position we went back to; otherwise keep its old representative
                self._reps[-1] = R
            events.append(Event("retract", ply=self.ply0 + len(self.moves), plies=h.back, fen=self.board.fen(),
                                message=f"took back {h.back} ply"))
        for i, m in enumerate(h.seq):
            side, san = self.board.turn, self.board.san(m)
            self._undos.append(self.board.push(m))
            self.moves.append(m)
            self._reps.append(R if i == len(h.seq) - 1 else None)
            events.append(Event("move", ply=self.ply0 + len(self.moves), san=san, uci=m.uci(), side=side,
                                fen=self.board.fen()))
        self._reps = self._reps[-3:]
        if h.seq or h.back:
            labels = np.array([self.board.squares[s] != "." for s in self.orientation.sq_of_cell])
            fit, err = V.fit_occupancy(R.edge, labels, self.classes)
            if err == 0:
                self._fit = fit
        self.pgn_text = make_pgn(self.moves, start=self.start)
        return events

    def pgn(self) -> str:
        return make_pgn(self.moves, start=self.start)
