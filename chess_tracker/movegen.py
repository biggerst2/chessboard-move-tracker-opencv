"""Own legal move generator: FEN, legal moves, SAN, perft and PGN. Pure Python, no numpy.

Square index sq = rank*8 + file, a1 = 0, h1 = 7, a8 = 56, h8 = 63.
"""
from __future__ import annotations

import datetime
from dataclasses import dataclass

FILES = "abcdefgh"
START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


def sq_name(sq: int) -> str:
    return FILES[sq % 8] + str(sq // 8 + 1)


def sq_index(name: str) -> int:
    return (int(name[1]) - 1) * 8 + FILES.index(name[0])


@dataclass(frozen=True)
class Move:
    from_sq: int
    to_sq: int
    promo: str | None = None

    def uci(self) -> str:
        return sq_name(self.from_sq) + sq_name(self.to_sq) + (self.promo or "")

    def __repr__(self) -> str:
        return f"Move({self.uci()})"


def _jumps(deltas):
    out = []
    for sq in range(64):
        f, r = sq % 8, sq // 8
        out.append(tuple((r + dr) * 8 + f + df for df, dr in deltas if 0 <= f + df < 8 and 0 <= r + dr < 8))
    return out


def _rays(deltas):
    out = []
    for sq in range(64):
        f, r = sq % 8, sq // 8
        rays = []
        for df, dr in deltas:
            ray, ff, rr = [], f + df, r + dr
            while 0 <= ff < 8 and 0 <= rr < 8:
                ray.append(rr * 8 + ff)
                ff += df
                rr += dr
            if ray:
                rays.append(tuple(ray))
        out.append(tuple(rays))
    return out


KNIGHT = _jumps([(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)])
KING = _jumps([(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)])
ORTHO = _rays([(1, 0), (-1, 0), (0, 1), (0, -1)])
DIAG = _rays([(1, 1), (1, -1), (-1, 1), (-1, -1)])
# right -> (king from, king to, rook from, rook to, must be empty, must not be attacked)
CASTLE = {
    "K": (4, 6, 7, 5, (5, 6), (4, 5, 6)),
    "Q": (4, 2, 0, 3, (1, 2, 3), (4, 3, 2)),
    "k": (60, 62, 63, 61, (61, 62), (60, 61, 62)),
    "q": (60, 58, 56, 59, (57, 58, 59), (60, 59, 58)),
}
RIGHTS_LOST = {4: "KQ", 0: "Q", 7: "K", 60: "kq", 56: "q", 63: "k"}


def _other(colour: str) -> str:
    return "b" if colour == "w" else "w"


class Board:
    def __init__(self, fen: str = START_FEN):
        parts = fen.split()
        squares = ["."] * 64
        for i, row in enumerate(parts[0].split("/")):
            f = 0
            for ch in row:
                if ch.isdigit():
                    f += int(ch)
                else:
                    squares[(7 - i) * 8 + f] = ch
                    f += 1
        self.squares = squares
        self.turn = parts[1] if len(parts) > 1 else "w"
        self.castling = parts[2] if len(parts) > 2 else "-"
        self.ep = sq_index(parts[3]) if len(parts) > 3 and parts[3] != "-" else None
        self.halfmove = int(parts[4]) if len(parts) > 4 else 0
        self.fullmove = int(parts[5]) if len(parts) > 5 else 1

    @classmethod
    def from_fen(cls, fen: str) -> "Board":
        return cls(fen)

    def copy(self) -> "Board":
        b = Board.__new__(Board)
        b.squares = self.squares[:]
        b.turn, b.castling, b.ep = self.turn, self.castling, self.ep
        b.halfmove, b.fullmove = self.halfmove, self.fullmove
        return b

    def fen(self) -> str:
        rows = []
        for rank in range(7, -1, -1):
            row, empty = "", 0
            for f in range(8):
                p = self.squares[rank * 8 + f]
                if p == ".":
                    empty += 1
                else:
                    row += (str(empty) if empty else "") + p
                    empty = 0
            rows.append(row + (str(empty) if empty else ""))
        ep = sq_name(self.ep) if self.ep is not None else "-"
        return f"{'/'.join(rows)} {self.turn} {self.castling} {ep} {self.halfmove} {self.fullmove}"

    def occupancy(self) -> list[bool]:
        return [p != "." for p in self.squares]

    # ---- attacks -------------------------------------------------------------------------
    def is_attacked(self, sq: int, by: str) -> bool:
        s = self.squares
        P, N, B, R, Q, K = "PNBRQK" if by == "w" else "pnbrqk"
        f, r = sq % 8, sq // 8
        if by == "w":
            if r > 0 and ((f > 0 and s[sq - 9] == P) or (f < 7 and s[sq - 7] == P)):
                return True
        elif r < 7 and ((f > 0 and s[sq + 7] == P) or (f < 7 and s[sq + 9] == P)):
            return True
        for t in KNIGHT[sq]:
            if s[t] == N:
                return True
        for t in KING[sq]:
            if s[t] == K:
                return True
        for ray in ORTHO[sq]:
            for t in ray:
                p = s[t]
                if p != ".":
                    if p == R or p == Q:
                        return True
                    break
        for ray in DIAG[sq]:
            for t in ray:
                p = s[t]
                if p != ".":
                    if p == B or p == Q:
                        return True
                    break
        return False

    def king_sq(self, colour: str) -> int:
        return self.squares.index("K" if colour == "w" else "k")

    def in_check(self) -> bool:
        return self.is_attacked(self.king_sq(self.turn), _other(self.turn))

    # ---- move generation ------------------------------------------------------------------
    def _pseudo(self) -> list[Move]:
        s = self.squares
        white = self.turn == "w"
        mine = str.isupper if white else str.islower
        out: list[Move] = []
        for sq in range(64):
            p = s[sq]
            if p == "." or not mine(p):
                continue
            u = p.upper()
            if u == "P":
                self._pawn(sq, white, out)
            elif u == "N" or u == "K":
                for t in (KNIGHT if u == "N" else KING)[sq]:
                    if s[t] == "." or not mine(s[t]):
                        out.append(Move(sq, t))
                if u == "K":
                    self._castles(sq, white, out)
            else:
                rays = ORTHO[sq] if u == "R" else DIAG[sq] if u == "B" else ORTHO[sq] + DIAG[sq]
                for ray in rays:
                    for t in ray:
                        q = s[t]
                        if q == ".":
                            out.append(Move(sq, t))
                        else:
                            if not mine(q):
                                out.append(Move(sq, t))
                            break
        return out

    def _pawn(self, sq: int, white: bool, out: list) -> None:
        s = self.squares
        step, start, last = (8, 1, 7) if white else (-8, 6, 0)
        theirs = str.islower if white else str.isupper
        t = sq + step
        if s[t] == ".":
            _pawn_add(sq, t, last, out)
            if sq // 8 == start and s[t + step] == ".":
                out.append(Move(sq, t + step))
        f = sq % 8
        for df in (-1, 1):
            if 0 <= f + df < 8:
                c = t + df
                if theirs(s[c]) or c == self.ep:
                    _pawn_add(sq, c, last, out)

    def _castles(self, sq: int, white: bool, out: list) -> None:
        if self.castling == "-":
            return
        s = self.squares
        rook, enemy = ("R", "b") if white else ("r", "w")
        for right in ("KQ" if white else "kq"):
            if right not in self.castling:
                continue
            kf, kt, rf, _rt, empty, safe = CASTLE[right]
            if sq != kf or s[rf] != rook or any(s[e] != "." for e in empty):
                continue
            if any(self.is_attacked(x, enemy) for x in safe):
                continue
            out.append(Move(kf, kt))

    def legal_moves(self) -> list[Move]:
        own = self.turn
        enemy = _other(own)
        king = "K" if own == "w" else "k"
        out = []
        for m in self._pseudo():
            u = self.push(m)
            if not self.is_attacked(self.squares.index(king), enemy):
                out.append(m)
            self.pop(u)
        return out

    def is_checkmate(self) -> bool:
        return self.in_check() and not self.legal_moves()

    def is_stalemate(self) -> bool:
        return not self.in_check() and not self.legal_moves()

    # ---- make / unmake --------------------------------------------------------------------
    def _is_ep(self, m: Move) -> bool:
        s = self.squares
        return s[m.from_sq] in "Pp" and m.to_sq == self.ep and s[m.to_sq] == "." and (m.to_sq - m.from_sq) % 8 != 0

    def push(self, m: Move):
        s = self.squares
        p = s[m.from_sq]
        u = p.upper()
        undo = [(m.from_sq, p), (m.to_sq, s[m.to_sq])]
        state = (self.castling, self.ep, self.halfmove, self.fullmove)
        capture = s[m.to_sq] != "."
        if self._is_ep(m):
            c = m.to_sq - 8 if p == "P" else m.to_sq + 8
            undo.append((c, s[c]))
            s[c] = "."
            capture = True
        s[m.to_sq] = (m.promo.upper() if p == "P" else m.promo) if m.promo else p
        s[m.from_sq] = "."
        if u == "K" and abs(m.to_sq - m.from_sq) == 2:
            rf, rt = (m.from_sq + 3, m.from_sq + 1) if m.to_sq > m.from_sq else (m.from_sq - 4, m.from_sq - 1)
            undo += [(rf, s[rf]), (rt, s[rt])]
            s[rt], s[rf] = s[rf], "."
        if self.castling != "-":
            c = self.castling
            for x in (m.from_sq, m.to_sq):
                for r in RIGHTS_LOST.get(x, ""):
                    c = c.replace(r, "")
            self.castling = c or "-"
        self.ep = (m.from_sq + m.to_sq) // 2 if u == "P" and abs(m.to_sq - m.from_sq) == 16 else None
        self.halfmove = 0 if (u == "P" or capture) else self.halfmove + 1
        if self.turn == "b":
            self.fullmove += 1
        self.turn = _other(self.turn)
        return undo, state

    def pop(self, undo) -> None:
        changes, (self.castling, self.ep, self.halfmove, self.fullmove) = undo
        s = self.squares
        for sq, p in reversed(changes):
            s[sq] = p
        self.turn = _other(self.turn)

    def changed_squares(self, m: Move) -> frozenset:
        out = {m.from_sq, m.to_sq}
        if self.squares[m.from_sq] in "Kk" and abs(m.to_sq - m.from_sq) == 2:
            out |= {m.from_sq + 3, m.from_sq + 1} if m.to_sq > m.from_sq else {m.from_sq - 4, m.from_sq - 1}
        elif self._is_ep(m):
            out.add(m.to_sq - 8 if self.squares[m.from_sq] == "P" else m.to_sq + 8)
        return frozenset(out)

    # ---- notation -------------------------------------------------------------------------
    def _san_base(self, m: Move, legal: list) -> str:
        s = self.squares
        p = s[m.from_sq]
        u = p.upper()
        if u == "K" and abs(m.to_sq - m.from_sq) == 2:
            return "O-O" if m.to_sq > m.from_sq else "O-O-O"
        to = sq_name(m.to_sq)
        if u == "P":
            cap = (m.to_sq - m.from_sq) % 8 != 0
            return (FILES[m.from_sq % 8] + "x" if cap else "") + to + ("=" + m.promo.upper() if m.promo else "")
        rivals = [o.from_sq for o in legal if o.to_sq == m.to_sq and o.from_sq != m.from_sq and s[o.from_sq] == p]
        dis = ""
        if rivals:
            f, r = m.from_sq % 8, m.from_sq // 8
            if all(x % 8 != f for x in rivals):
                dis = FILES[f]
            elif all(x // 8 != r for x in rivals):
                dis = str(r + 1)
            else:
                dis = sq_name(m.from_sq)
        return u + dis + ("x" if s[m.to_sq] != "." else "") + to

    def san(self, m: Move, legal: list | None = None) -> str:
        text = self._san_base(m, self.legal_moves() if legal is None else legal)
        u = self.push(m)
        if self.in_check():
            text += "+" if self.legal_moves() else "#"
        self.pop(u)
        return text

    def parse_san(self, text: str) -> Move:
        t = text.strip().replace("e.p.", "").rstrip("+#!? ").replace("0", "O")
        legal = self.legal_moves()
        bases = [(self._san_base(m, legal), m) for m in legal]
        for base, m in bases:
            if base == t:
                return m
        loose = [m for base, m in bases if base.replace("x", "").replace("=", "") == t.replace("x", "").replace("=", "")]
        if len(loose) == 1:
            return loose[0]
        raise ValueError(f"illegal or ambiguous SAN {text!r} in {self.fen()}")

    def parse_uci(self, text: str) -> Move:
        t = text.strip().lower()
        m = Move(sq_index(t[:2]), sq_index(t[2:4]), t[4] if len(t) > 4 else None)
        if m not in self.legal_moves():
            raise ValueError(f"illegal UCI {text!r} in {self.fen()}")
        return m

    def perft(self, depth: int) -> int:
        moves = self.legal_moves()
        if depth <= 1:
            return len(moves) if depth == 1 else 1
        n = 0
        for m in moves:
            u = self.push(m)
            n += self.perft(depth - 1)
            self.pop(u)
        return n


def _pawn_add(a: int, b: int, last: int, out: list) -> None:
    if b // 8 == last:
        out.extend(Move(a, b, p) for p in "qrbn")
    else:
        out.append(Move(a, b))


def game_result(board: Board) -> str:
    if not board.legal_moves():
        if board.in_check():
            return "0-1" if board.turn == "w" else "1-0"
        return "1/2-1/2"
    return "*"


def pgn(moves: list, result: str | None = None, start: Board | None = None, setup: bool = False) -> str:
    """The moves as a PGN. From `start` (default: the standard start position) the move numbers go on from the
    start's move number, and a start other than the standard one is given in SetUp and FEN tags (with setup, any
    start: a game followed from a position read in its middle names it even when it is the standard one)."""
    b = start.copy() if start is not None else Board()
    tokens = []
    for i, m in enumerate(moves):
        if b.turn == "w":
            tokens.append(f"{b.fullmove}.")
        elif i == 0:
            tokens.append(f"{b.fullmove}...")
        tokens.append(b.san(m))
        b.push(m)
    result = result or game_result(b)
    tokens.append(result)
    lines, line = [], ""
    for tok in tokens:
        if line and len(line) + 1 + len(tok) > 80:
            lines.append(line)
            line = tok
        else:
            line = f"{line} {tok}" if line else tok
    lines.append(line)
    date = datetime.date.today().strftime("%Y.%m.%d")
    head = [("Event", "?"), ("Site", "?"), ("Date", date), ("Round", "?"), ("White", "?"), ("Black", "?"),
            ("Result", result)]
    if start is not None and (setup or start.fen() != START_FEN):
        head += [("SetUp", "1"), ("FEN", start.fen())]
    return "\n".join(f'[{k} "{v}"]' for k, v in head) + "\n\n" + "\n".join(lines) + "\n"


def replay_san(tokens) -> list:
    """SAN tokens (move numbers allowed) -> list of Move from the start position."""
    b, out = Board(), []
    for tok in (tokens.split() if isinstance(tokens, str) else tokens):
        if tok.rstrip(".").isdigit() or tok in ("1-0", "0-1", "1/2-1/2", "*"):
            continue
        tok = tok.split(".")[-1]
        if not tok:
            continue
        m = b.parse_san(tok)
        out.append(m)
        b.push(m)
    return out
