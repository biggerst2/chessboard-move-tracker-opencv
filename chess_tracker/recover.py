"""Catch-up after an interruption: the legal plies that lead from the last position known to the position a board on
the screen shows now (detect.read_position).

Every sequence of 0 to MAX_PLIES legal plies from the known position is a candidate, but each ply must start or end
on a square that the reading shows changed (or cannot read with confidence) or that an earlier ply of the sequence
touched (so 17...Bxc4 18. b3 a5 19. bxc4 is found although c4 shows a white piece before and after), and a candidate
is not searched on if the plies left cannot bring the white and black pieces to the squares the reading shows them
on. A position reached by several move orders is one candidate (a transposition table keyed by the position, with
every last move that reaches it; a last move that explains the highlight keeps its own entry, so a deeper order that
ends with the highlighted move is not lost behind a shorter one that does not). Every candidate's cost is how much
its squares disagree with the reading (a
confidently wrong square costs 1), plus HIGHLIGHT_COST if the board shows a clear last-move highlight that no last
move of it explains. Every ply is tried up to the first depth where a position fits. The search does not stop there:
a picture shows the colours of the pieces, not the pieces, and a look-alike can lie deeper (3. Qd2 a5 4. h3 and
3. Bd2 a6 4. Qc1 a5 5. h3 put white and black pieces on the same squares and end with the same move; so do a king's
trip 3. Kd2 a5 4. Ke1 and a king and queen that swapped squares, 3. Qd2 a6 4. Kd1 a5 5. Qe1). Down to MAX_PLIES it
looks for positions that fit, trying only plies that can still lead to one (the last one shows the highlight; one
that must put a wrong square right touches it; with the side to move settled, only depths with that side to move),
and such a deeper position counts if it leaves a trace: the other side to move, or plies in which no piece goes out
and comes back (wandering(): such a trip shows nowhere, so 7. b3 Qd4 8. Qc3 Qd8 9. Qb2 Qe7 is not a look-alike of
7. Qb3 Qe7). One position is accepted only if it costs at most COST_MAX and every other position at least MARGIN
more; then its plies are caught up in one fixed order, and the plies whose order is not sure are named, among them
the plies that another ply could replace (3...f6 4. exf6 and 3...f5 4. exf6 e.p. reach one position). Anything else
is never adopted.

The side to move: a ply more or fewer can give the same squares with the other side to move (a bishop that went
c1-d2-g5 instead of c1-g5). A clear highlight settles it when the colour of the piece on it is read: that square holds
the piece of the side that moved last. Otherwise the other side may have passed: a piece that went out and came back
on two of that side's turns leaves no trace (1...a6 2. Nf3 a5 3. Ng1 shows what 1...a5 shows, with Black to move
instead of White). Then the search for look-alikes also lets one side pass on two of its turns (PASS in a sequence);
a position reached only so is never adopted, but with the other side to move it is another position that fits.
Without a highlight at most BLIND_PLIES plies are caught up; a longer catch-up is "ambiguous" and waits.

A ply that touches neither a changed square nor a square an earlier ply of its sequence touched is never tried
otherwise: a piece that went out and came back during the interruption cannot be seen, and a position that needs such
plies is not found (then nothing fits and nothing is adopted; or an equally invisible other piece's round trip is
caught up instead, and its plies are named "not sure", see wandering()). Nor is a position searched on that has more
squares wrong than the plies left can change (two a ply, two more for a castling that is still allowed, one more for
an en passant capture that is possible now).

When the pieces themselves can be read (pieces.read, with a look stored for the board), settle() tells the look-alikes
of an ambiguous catch-up apart: the one position whose pieces stand exactly as read is taken, if no other look-alike
has those pieces too (CatchUp.alike holds every position that costs at most COST_MAX + MARGIN)."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

from .detect import SURE
from .movegen import DIAG, KING, KNIGHT, ORTHO, Board, Move, _pawn_add

MAX_PLIES = 6          # plies caught up at most
BLIND_PLIES = 1        # ... without a clear last-move highlight
COST_MAX = 0.6         # a position fits if its squares disagree with the reading by at most this (one wrong square: 1)
MARGIN = 1.0           # ... and every other position disagrees by at least this much more
HIGHLIGHT_COST = 1.0   # a position whose last move does not explain the highlighted squares
PATHS = 8              # move orders kept per position (besides one per last move)
NODES = 250000         # plies tried at most in one search
CASTLE_SQUARES = {"K": (4, 5, 6, 7), "Q": (0, 2, 3, 4), "k": (60, 61, 62, 63), "q": (56, 58, 59, 60)}
PASS = None            # in a sequence: the side passes (half of a piece's trip out and back, which no picture shows)


@dataclass
class CatchUp:
    status: str              # found, ambiguous, none (nothing fits), timeout (the search ran out of time or nodes)
    moves: list              # the plies from the known position to the best one, in one fixed order (PASS only in a
                             # sequence that is never adopted)
    board: Board | None      # the best position
    cost: float
    margin: float            # the next other position's cost minus the best one's (inf: there is none)
    unsure: list             # indices into moves whose order is not sure (several orders lead to the position)
    runner: list = field(default_factory=list)  # the plies to the next other position
    nodes: int = 0           # plies tried
    positions: int = 0       # positions reached
    seconds: float = 0.0
    changed: tuple = ()      # the squares the reading shows changed (or not sure)
    replaceable: list = field(default_factory=list)  # indices into moves (also in unsure) that another ply could
                                                     # replace: a sequence with other plies leads to the position
    alike: list = field(default_factory=list)  # ambiguous: every position that costs at most COST_MAX + MARGIN, as
                                               # Alike, the cheapest first (what settle() tells apart by the pieces)
    complete: bool = False   # every look-alike was searched for (no time limit hit, no blind catch-up cut short)
    pieces: bool = False     # settle() chose it among its look-alikes by the pieces on the board
    orders: list = field(default_factory=list)  # the move orders kept that lead to the best position and agree with
                                                # the highlight (moves is the first; at most PATHS per position)


@dataclass
class Alike:
    """One position that fits an ambiguous reading about as well as the best, and the plies there."""
    cost: float
    depth: int
    board: Board
    moves: list
    unsure: list
    replaceable: list
    visible: bool            # reached without a side passing (its plies can be named)
    orders: list = field(default_factory=list)  # the move orders kept that lead to it


def position_key(b: Board) -> tuple:
    """Placement, side to move, castling rights and an en passant square only where a pawn could take there."""
    ep = b.ep
    if ep is not None:
        f, pawn = ep % 8, "P" if b.turn == "w" else "p"
        srcs = (ep - 9, ep - 7) if b.turn == "w" else (ep + 7, ep + 9)
        if not any(0 <= s < 64 and abs(s % 8 - f) == 1 and b.squares[s] == pawn for s in srcs):
            ep = None
    return "".join(b.squares), b.turn, b.castling, ep


def picture_key(b: Board) -> tuple:
    """What a picture of the board can tell apart: the position without its castling rights (a king or rook that
    went out and came back looks the same)."""
    squares, turn, _, ep = position_key(b)
    return squares, turn, ep


def sans(start: Board, path) -> list:
    """The plies of a sequence from start in SAN, a pass as "(...)" (the side moved a piece out and back)."""
    b, out = start.copy(), []
    for m in path:
        if m is PASS:
            out.append("(...)")
            b.turn, b.ep = ("b" if b.turn == "w" else "w"), None
        else:
            out.append(b.san(m))
            b.push(m)
    return out


def replaced(path, orders) -> set:
    """Indices of the plies of path that some other sequence in orders does without (it has other plies there)."""
    out = set()
    for p in orders:
        rest = list(p)
        for i, m in enumerate(path):
            if m in rest:
                rest.remove(m)
            else:
                out.add(i)
    return out


def wandering(start: Board, path) -> set:
    """Indices of the plies in which a piece goes round and comes back to a square it left: they leave no trace on
    the board, so they are a guess (another piece, or another square, would look the same)."""
    b = start.copy()
    where = {s: s for s in range(64) if b.squares[s] != "."}  # square -> the piece (its first square)
    trail: dict = {}
    for i, m in enumerate(path):
        piece = where.pop(m.from_sq)
        where.pop(m.to_sq, None)
        if b._is_ep(m):
            where.pop(m.to_sq - 8 if b.turn == "w" else m.to_sq + 8, None)
        if b.squares[m.from_sq] in "Kk" and abs(m.to_sq - m.from_sq) == 2:
            rf, rt = (m.from_sq + 3, m.from_sq + 1) if m.to_sq > m.from_sq else (m.from_sq - 4, m.from_sq - 1)
            rook = where.pop(rf, None)
            if rook is not None:
                where[rt] = rook
        where[m.to_sq] = piece
        trail.setdefault(piece, []).append((i, m.from_sq, m.to_sq))
        b.push(m)
    out = set()
    for steps in trail.values():
        squares = [steps[0][1]] + [t for _, _, t in steps]
        for a in range(len(squares)):
            for c in range(a + 1, len(squares)):
                if squares[a] == squares[c]:
                    out.update(steps[k][0] for k in range(a, c))
    return out


def move_squares(board_after: Board, m) -> set:
    """The squares a move shows on a screen board: from and to, and the rook's two squares when the king castled."""
    out = {m.from_sq, m.to_sq}
    if board_after.squares[m.to_sq] in "Kk" and abs(m.to_sq - m.from_sq) == 2:
        out |= {m.from_sq + 3, m.from_sq + 1} if m.to_sq > m.from_sq else {m.from_sq - 4, m.from_sq - 1}
    return out


def shown(board_before: Board, m) -> set:
    """move_squares() from the board before the move."""
    out = {m.from_sq, m.to_sq}
    if board_before.squares[m.from_sq] in "Kk" and abs(m.to_sq - m.from_sq) == 2:
        out |= {m.from_sq + 3, m.from_sq + 1} if m.to_sq > m.from_sq else {m.from_sq - 4, m.from_sq - 1}
    return out


def _aligned(a: int, b: int) -> bool:
    fa, ra, fb, rb = a % 8, a // 8, b % 8, b // 8
    return fa == fb or ra == rb or abs(fa - fb) == abs(ra - rb)


def _piece_moves(b: Board, sq: int) -> list:
    """The pseudo-legal moves of the side to move's piece on sq (as Board._pseudo makes them)."""
    s = b.squares
    p = s[sq]
    u, white = p.upper(), p.isupper()
    mine = str.isupper if white else str.islower
    out: list = []
    if u == "P":
        b._pawn(sq, white, out)
    elif u in "NK":
        for t in (KNIGHT if u == "N" else KING)[sq]:
            if s[t] == "." or not mine(s[t]):
                out.append(Move(sq, t))
        if u == "K":
            b._castles(sq, white, out)
    else:
        for ray in ORTHO[sq] if u == "R" else DIAG[sq] if u == "B" else ORTHO[sq] + DIAG[sq]:
            for t in ray:
                if s[t] == ".":
                    out.append(Move(sq, t))
                else:
                    if not mine(s[t]):
                        out.append(Move(sq, t))
                    break
    return out


def pseudo_touching(b: Board, squares) -> list:
    """The pseudo-legal moves of the side to move that start or end on one of the squares, the same moves as
    Board._pseudo() keeps after that filter, sorted (from, to, promotion)."""
    s = b.squares
    white = b.turn == "w"
    mine = str.isupper if white else str.islower
    N, K, B, R, Q, P = "NKBRQP" if white else "nkbrqp"
    out: list = []
    for sq in squares:
        if s[sq] != "." and mine(s[sq]):
            out += _piece_moves(b, sq)
    for t in squares:
        target = s[t]
        if target != "." and mine(target):
            continue
        out += [Move(f, t) for f in KNIGHT[t] if s[f] == N]
        out += [Move(f, t) for f in KING[t] if s[f] == K]
        for rays, movers in ((ORTHO[t], (R, Q)), (DIAG[t], (B, Q))):
            for ray in rays:
                for f in ray:
                    if s[f] != ".":
                        if s[f] in movers:
                            out.append(Move(f, t))
                        break
        last, step = (7, 8) if white else (0, -8)
        if target == ".":
            f = t - step
            if 0 <= f < 64 and s[f] == P:
                _pawn_add(f, t, last, out)
            if t // 8 == (3 if white else 4) and s[t - step] == "." and s[t - 2 * step] == P:
                out.append(Move(t - 2 * step, t))
        if target != "." or t == b.ep:
            for f in (t - step - 1, t - step + 1):
                if 0 <= f < 64 and abs(f % 8 - t % 8) == 1 and s[f] == P:
                    _pawn_add(f, t, last, out)
    if K in s:
        ks = s.index(K)
        if ks not in squares:
            castles: list = []
            b._castles(ks, white, castles)
            out += [m for m in castles if m.to_sq in squares]
    return sorted(set(out), key=lambda m: (m.from_sq, m.to_sq, m.promo or ""))


def _moves_touching(b: Board, squares: set, promotion: str) -> list:
    """The legal moves (promotions to `promotion` only) that start or end on one of the squares. A move is tried
    on the board only where it could leave the own king in check: a king move, any move while in check, en passant,
    or a piece on a line with its king (it may be pinned)."""
    own = b.turn
    enemy, king = ("b", "K") if own == "w" else ("w", "k")
    ks = b.squares.index(king)
    check = b.is_attacked(ks, enemy)
    out = []
    for m in pseudo_touching(b, squares):
        if m.promo in (None, promotion):
            if not check and m.from_sq != ks and not _aligned(m.from_sq, ks) and not b._is_ep(m):
                out.append(m)
                continue
            u = b.push(m)
            if not b.is_attacked(b.squares.index(king), enemy):
                out.append(m)
            b.pop(u)
    return out


def changed_squares(start: Board, reading) -> set:
    """The squares where the reading does not confidently show what the known position has, and the highlight."""
    out = set(reading.highlight)
    for s in range(64):
        p, q, w = start.squares[s], reading.occ[s], reading.white[s]
        if p == ".":
            if q > -SURE:
                out.add(s)
        elif q < SURE or (w < SURE if p.isupper() else w > -SURE):
            out.add(s)
    return out


def catch_up(start: Board, reading, last_move=None, max_plies: int = MAX_PLIES, promotion: str = "q",
             deadline: float | None = None, abort=None) -> CatchUp:
    """The plies from `start` (last_move: the move that led to it, or None) to the position the reading shows.
    deadline is a time.perf_counter() value; past it, or once abort() is true, the search stops with status
    timeout."""
    t0 = time.perf_counter()
    occ, white, hl = reading.occ, reading.white, set(reading.highlight)
    # the cost of each state of each square: empty, a white piece, a black piece. The colour counts on the highlighted
    # squares too: the piece there tells which side moved last (a board that tints over the piece makes it unsure,
    # and then the search waits rather than guess)
    ce = [max(0.0, float(occ[s])) for s in range(64)]
    cw = [max(0.0, -float(occ[s])) + max(0.0, float(occ[s])) * max(0.0, -float(white[s])) for s in range(64)]
    cb = [max(0.0, -float(occ[s])) + max(0.0, float(occ[s])) * max(0.0, float(white[s])) for s in range(64)]
    sure_w = [int(occ[s] >= SURE and white[s] >= SURE) for s in range(64)]
    sure_b = [int(occ[s] >= SURE and white[s] <= -SURE) for s in range(64)]
    sure_e = [int(occ[s] <= -SURE) for s in range(64)]
    changed = changed_squares(start, reading)
    # what each square surely shows: "." empty, "w" / "b" a piece of that colour, "o" a piece of either, "" not sure
    want = ["." if occ[s] <= -SURE else ("w" if sure_w[s] else "b" if sure_b[s] else "o") if occ[s] >= SURE else ""
            for s in range(64)]
    # whose turn it is: settled by a clear highlight with the colour of the piece on it read; else a side may have
    # passed (moved a piece out and back) and the search lets it
    settled = bool(hl) and any(occ[s] >= SURE and abs(white[s]) >= SURE for s in hl)

    def square(p: str, s: int):
        """A square's cost and its part of the counts that feasible() reads: (cost, white piece wanted there,
        black piece wanted there, white piece to leave, black piece to leave, wrong)."""
        w = want[s]
        if p == ".":
            return ce[s], sure_w[s], sure_b[s], 0, 0, int(w in ("w", "b", "o"))
        if p.isupper():
            return cw[s], 0, sure_b[s], sure_e[s], 0, int(w in (".", "b"))
        return cb[s], sure_w[s], 0, 0, sure_e[s], int(w in (".", "w"))

    def score(b: Board) -> list:
        out = [0.0, 0, 0, 0, 0, 0]
        for s, p in enumerate(b.squares):
            for i, v in enumerate(square(p, s)):
                out[i] += v
        return out

    def castles(b: Board, rights: str) -> int:
        """2 if a castling still allowed with these rights touches a square that is wrong now, else 1. (A castling
        that only touches right squares cannot bring the position nearer: what it puts wrong must be put right.)"""
        for r in rights:
            if r in b.castling and any(square(b.squares[s], s)[5] for s in CASTLE_SQUARES[r]):
                return 2
        return 1

    def feasible(b: Board, counts, left: int, pending: str) -> bool:
        """Can `left` more plies put white and black pieces where the reading surely shows them, empty the squares
        it surely shows empty, and change every square that is wrong? (A ply places at most one piece of its side,
        two when castling, and empties at most one square of its side, two when castling, or one of the other side
        by en passant; it changes two squares, a castling four, an en passant capture three. A side that passed once
        must pass once more: that ply changes nothing.)"""
        _, want_w, want_b, leave_w, leave_b, wrong = counts
        wa = (left + 1) // 2 if b.turn == "w" else left // 2
        ba = left - wa
        if pending:
            wa, ba = (wa - 1, ba) if pending == "w" else (wa, ba - 1)
            if min(wa, ba) < 0:
                return False
        wk = castles(b, "KQ") if b.castling != "-" else 1
        bk = castles(b, "kq") if b.castling != "-" else 1
        if want_w > wa * wk or want_b > ba * bk or leave_w > wa * wk + ba or leave_b > ba * bk + wa:
            return False
        ep = 1 if b.ep is not None and position_key(b)[3] is not None else 0
        return wrong <= 2 * (wa + ba) + 2 * (wk - 1) + 2 * (bk - 1) + ep

    def explains(b: Board, m) -> bool:
        if not hl:
            return True
        return m is not None and hl <= move_squares(b, m)

    def rate(node) -> None:
        """A node's cost, and the move orders that agree with the highlight (all of them without one)."""
        b, depth, paths, lasts = node[:4]
        if depth == 0:
            good = [()] if explains(b, last_move) else []
        else:
            good = [p for m in lasts if explains(b, m) for p in lasts[m]]
        node[4] = node[6][0] + (0.0 if good else HIGHLIGHT_COST)
        node[5] = good or paths

    # the squares a last ply that shows the highlight can change besides it (an en passant victim, a castling rook)
    last_extra = set(hl) | {s + d for s in hl for d in (-8, 8) if 0 <= s + d < 64}
    last_extra |= {s for r, sq in CASTLE_SQUARES.items() if hl and hl <= set(sq) for s in sq}
    soft = {s for s in changed if want[s] in ("", "o")}  # a ply between such squares puts nothing wrong

    def look_alike_plies(b: Board, touched, left: int, passes: str) -> list:
        """Beyond the first depth where a position fits only a position that fits matters: the plies that can still
        lead to one in `left` plies (this one included). The last ply must show the highlight (without one: put
        every wrong square right), and a ply must touch a wrong square that the plies after it cannot all put right.
        A pass where the side may pass and nothing has to be put right now."""
        wrong = [s for s in changed | touched if square(b.squares[s], s)[5]]
        can_pass = not settled and passes in ("", b.turn) and not b.in_check()  # (a side in check cannot go out)
        if left == 1:
            if hl:
                return [m for m in _moves_touching(b, hl, promotion) if hl <= shown(b, m)]
            return _moves_touching(b, {wrong[0]} if wrong else soft, promotion) + ([PASS] if can_pass and not wrong
                                                                                   else [])
        if hl:
            wrong = [s for s in wrong if s not in last_extra]
        rest = left - 2 if hl else left - 1  # the plies after this one that can put these right
        room = 2 * rest + (2 * sum(any(r in b.castling for r in side) for side in ("KQ", "kq")) + 1 if rest else 0)
        if len(wrong) > room:
            return _moves_touching(b, {wrong[0]}, promotion)
        return _moves_touching(b, changed | touched, promotion) + ([PASS] if can_pass else [])

    def deepest(d: int) -> int:
        """The deepest level a look-alike of a position that fits at depth d can lie on: with the side to move
        settled, one with the same side to move (two plies deeper at a time)."""
        return d + 2 * ((max_plies - d) // 2) if settled else max_plies

    # (position key, passes) -> [board, depth, move orders (at most PATHS), {last move: move orders ending with it
    # (at most PATHS)}, cost, orders that agree with the highlight, counts, the squares its plies touched, passes];
    # passes: "" none, "w" / "b" that side passed once (its piece is still out: not a position), "x" one side passed
    # twice. Every order of a node has the node's depth (the shortest). A ply may start or end on a changed square or
    # on a square an earlier ply touched (a piece taken on a square and taken back there leaves the square looking
    # as it was). Every ply is tried up to the first depth where a position fits; beyond it the search looks for
    # look-alikes only (positions that fit), down to deepest(), with look_alike_plies(), passes included
    # A node is also told apart by whether its last move explains the highlight: 1. e4 e5 and 1. e3 e6 2. e4 e5 reach
    # one position, and only the deeper order ends with the highlighted e6-e5 (its node would else be dropped as the
    # position's deeper way)
    root = (position_key(start), "", bool(hl) and explains(start, last_move))
    info = {root: [start, 0, [()], {}, 0.0, [()], score(start), frozenset(), ""]}
    rate(info[root])
    first = 0 if info[root][4] <= COST_MAX else None  # the depth where a position fits first
    end = deepest(0) if first == 0 else max_plies     # the deepest level searched
    level, nodes, timeout, depth = [root], 0, False, 0
    while depth < end:
        nxt = []
        for key in level:
            b, _, paths, _, _, _, counts, touched, passes = info[key]
            if not feasible(b, counts, end - depth, passes if passes in ("w", "b") else ""):
                continue
            if first is None:
                plies = _moves_touching(b, changed | touched, promotion)
            else:
                plies = look_alike_plies(b, touched, end - depth, passes)
            for m in plies:
                nodes += 1
                if nodes >= NODES or (nodes % 64 == 0 and ((deadline is not None and time.perf_counter() > deadline)
                                                          or (abort is not None and abort()))):
                    timeout = True
                    break
                b2 = b.copy()
                if m is PASS:
                    b2.turn, b2.ep, changes = ("b" if b.turn == "w" else "w"), None, []
                    passes2 = "x" if passes else b.turn
                else:
                    (changes, _), passes2 = b2.push(m), passes
                k2 = (position_key(b2), passes2, bool(hl) and explains(b2, m))
                entry = info.get(k2)
                if entry is None:
                    after = list(counts)
                    for s, old in changes:  # only the squares the ply changed
                        for i, (new_v, old_v) in enumerate(zip(square(b2.squares[s], s), square(old, s))):
                            after[i] += new_v - old_v
                    orders = [p + (m,) for p in paths[:PATHS]]
                    info[k2] = [b2, depth + 1, orders, {m: list(orders)}, 0.0, [], after,
                                touched | {s for s, _ in changes}, passes2]
                    nxt.append(k2)
                elif entry[1] == depth + 1:
                    ending = entry[3].setdefault(m, [])
                    ending.extend(p + (m,) for p in paths[:PATHS - len(ending)])
                    if len(entry[2]) < PATHS:
                        entry[2].extend(p + (m,) for p in paths[:PATHS - len(entry[2])])
                    entry[7] = entry[7] | touched | {s for s, _ in changes}
            if timeout:
                break
        if timeout:
            break
        for k2 in nxt:
            rate(info[k2])
        depth += 1
        if first is None and any(info[k2][4] <= COST_MAX for k2 in nxt):
            first = depth
            # without a highlight a catch-up this long waits, whatever lies deeper
            end = first if not hl and first > BLIND_PLIES else deepest(first)
        level = nxt
    for node in info.values():
        if not node[5]:  # reached in a level that the time or node limit cut short
            rate(node)

    def candidate(node) -> bool:
        """Every position up to the first depth where one fits is a candidate. A deeper one only if it fits and is a
        look-alike that leaves a trace: the other side to move (a pass can change that, and nothing else), or plies
        in which no piece goes out and comes back (wandering(): no picture shows those, so they are not guessed)."""
        if first is None or node[1] <= first:
            return node[8] in ("", "x")  # (a side that passed once has its piece still out)
        if node[4] > COST_MAX or node[8] in ("w", "b"):
            return False
        if (node[1] - first) % 2:
            return True
        return node[8] == "" and any(not wandering(start, p) for p in node[5])

    # one candidate per picture: positions that differ only in castling rights look the same (as do the ways there
    # with and without a pass)
    groups: dict = {}
    for i, node in enumerate(info.values()):
        if candidate(node):
            groups.setdefault(picture_key(node[0]), []).append((node[4], node[1], i, node))
    ranked = sorted((min(members)[:3], members) for members in groups.values())

    def pick(members) -> tuple:
        """The plies to one picture's position: (cost, depth, node, plies, unsure, replaceable, visible, orders). The
        plies caught up never pass: the shortest way there without a pass, if there is one."""
        cost, depth = min(members)[:2]
        visible = [m for m in members if m[0] <= cost + 1e-9 and m[3][8] == ""]
        if visible:
            depth = min(m[1] for m in visible)
        tied = [m[3] for m in (visible or members) if m[0] <= cost + 1e-9 and m[1] == depth]
        # keep the most rights (the harmless guess)
        best = max(tied, key=lambda node: len(node[0].castling.strip("-")))
        orders = best[5] + [p for node in tied if node is not best for p in node[5]]
        path = orders[0]
        other = replaced(path, orders[1:])
        unsure = {i for i in range(len(path)) if any(p[i] != path[i] for p in orders[1:])} | other
        if PASS not in path:
            unsure |= wandering(start, path)
        return cost, depth, best, path, unsure, other, bool(visible), orders

    members = ranked[0][1]
    runner = min(ranked[1][1])[3] if len(ranked) > 1 else None
    cost, depth, best, path, unsure, other, visible, orders = pick(members)
    margin = runner[4] - cost if runner is not None else math.inf
    if timeout:
        status = "timeout"
    elif cost > COST_MAX:
        status = "none"
    elif not visible or margin < MARGIN - 1e-9 or (not hl and depth > BLIND_PLIES):
        status = "ambiguous"  # another position fits about as well, the side to move cannot be seen, or the position
        # is reached only by a side that passed (its plies cannot be named)
    else:
        status = "found"
    # every look-alike was searched for unless the time ran out or a catch-up without a highlight stopped at the
    # first depth where a position fits (then the other side to move was not looked for)
    complete = not timeout and not (not hl and first is not None and first > BLIND_PLIES)
    alike = []
    if status == "ambiguous" and complete:
        for (c, _, _), group in ranked:
            if c > COST_MAX + MARGIN:
                break
            gc, gd, node, gpath, gunsure, gother, gvisible, gorders = pick(group)
            alike.append(Alike(float(gc), gd, node[0], list(gpath), sorted(gunsure), sorted(gother), gvisible,
                               [list(p) for p in gorders]))
    return CatchUp(status, list(path), best[0], float(cost), float(margin), sorted(unsure),
                   list(runner[5][0]) if runner is not None else [], nodes, len(info), time.perf_counter() - t0,
                   tuple(sorted(changed)), sorted(other), alike, complete, orders=[list(p) for p in orders])


def settle(cu: CatchUp, squares):
    """An ambiguous catch-up told apart by the pieces on the board (squares: 64 letters by square, a1 first, every one
    read with confidence, as pieces.read gives them): the one look-alike whose pieces stand exactly so, as a found
    CatchUp. None when the pieces do not settle it: no look-alike or more than one has those pieces (another side to
    move, say), the one that has them is reached only by a side that passed, or not every look-alike was searched
    for. A look-alike whose highlight is not explained (it costs HIGHLIGHT_COST more) does not count."""
    if cu.status != "ambiguous" or not cu.complete:
        return None
    want = list(squares)
    same = [a for a in cu.alike if a.board.squares == want]
    if not same:
        return None
    best = min(same, key=lambda a: (a.cost, a.depth))
    if best.cost > COST_MAX or not best.visible or PASS in best.moves:
        return None
    if any(a is not best and a.cost < best.cost + MARGIN - 1e-9 for a in same):
        return None
    return CatchUp("found", list(best.moves), best.board, best.cost, math.inf, list(best.unsure), [], cu.nodes,
                   cu.positions, cu.seconds, cu.changed, list(best.replaceable), [], True, True,
                   orders=[list(p) for p in best.orders] or [list(best.moves)])
