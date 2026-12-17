"""Starting in the middle of a game: a position read square by square on the screen (pieces.read), or pasted as a
FEN, made into the position that the scanner follows from.

A board on a screen has White at the bottom or at the top. Which one comes from the pieces (place). An edge is
impossible when the position would be illegal with White there, or when the last move that the highlight shows could
not be played so (a pawn that went backwards, a castling from the wrong squares). When both edges are possible the
pieces vote, each vote a plain fact of a game in progress (votes): every file whose white pawns all stand below its
black pawns is one (read the other way round they would stand above them, and pawns on one file pass each other only
by a capture, one capture a file); the kings on their own two first ranks while MEN pieces and pawns or more besides
them are on the board are one (in an ending the kings walk out); at least two pawns on their first squares on files
without a pawn of the other colour, with none so on the other side's first squares, are one (the other way round they
would be passed pawns one step from promotion: a pawn race makes that). Pawns at home on a file with a pawn of the
other colour count with that file only: one fact from the same pawns is not two. An edge is taken only with VOTES
votes more than the other edge; otherwise White's edge is not clear and nothing is followed. Every vote can be faked
by a game that went the other way round (two passed pawns each on the same two files, on the seventh and the second
rank, make two), so an edge needs three: the other way round would take three captures by pawns past pawns, or two
and a pawn race, or two and the kings in each other's camp with the board still full (or one and both of these). A
game followed before an interruption gives its own edge (prior): it holds only when it is possible and the pieces
give it PRIOR_VOTES votes more than the other edge (the board may have been turned around meanwhile, and a pawnless
ending looks the same either way round).

The side to move comes from a clear last-move highlight: one of its two squares holds the piece that moved, so the
other side is to move, and the other square is empty (a castling may also be shown on the king's and the rook's
first squares). A position that is legal with one side to move only (the other side gives check) tells it too, and
so does every piece at home (White to move). Without these, a single legal move between two still readings (before)
tells who moved, but only when the caller watched the board between them (watched): three plies, a piece out and
back around the other side's move, leave the same two readings with the other side to move. The game is then
followed from the reading before, with the side that moved to move, and the move seen is its first ply (Found.before).
Castling is allowed where king and rook stand on their home squares (within the rights that can still exist), en
passant only after a pawn's double step that the highlight or the move shows, and the move number is unknown: the
position gets 0 1.

parse_fen() reads a pasted FEN and refuses one that is not a legal position."""
from __future__ import annotations

from dataclasses import dataclass

from .movegen import FILES, START_FEN, Board, Move, sq_name
from .tracker import Orientation

START_PLACEMENT = START_FEN.split()[0]
EDGES = ("bottom", "top")
FLIP = {"bottom": "top", "top": "bottom"}
MEN = 10            # pieces and pawns besides the kings on the board for the kings' places to vote
VOTES = 3           # votes an edge needs more than the other edge, when both edges are possible
PRIOR_VOTES = 2     # ... and the edge of the game followed before an interruption
# castling right -> (king's home, rook's home, king after castling, rook after castling, king, rook)
CASTLING = {"K": (4, 7, 6, 5, "K", "R"), "Q": (4, 0, 2, 3, "K", "R"),
            "k": (60, 63, 62, 61, "k", "r"), "q": (60, 56, 58, 59, "k", "r")}


@dataclass
class Found:
    """What a reading gives: the position to follow from, or why not."""
    board: Board | None = None     # the position: side to move, castling, en passant; the move number unknown (1)
    white_at: str = ""             # White's edge on the screen ("" when it is not clear)
    last_move: Move | None = None  # the move that led to it, when the highlight or the reading before showed it
    how: str = ""                  # how the side to move was seen: highlight, check, start or move
    code: str = ""                 # why not: illegal, orientation (White's edge not clear, or turned), side
    why: str = ""                  # ... in a few words for the log
    before: Board | None = None    # how move: the reading before with the side that moved to move (last_move from it
                                   # gives board): the game is followed from it, the move seen its first ply


def squares_of(cells, white_at: str) -> list:
    """64 letters in screen order (row * 8 + col, row 0 at the top) -> 64 letters by square, a1 first."""
    o = Orientation(white_at)
    return [cells[int(o.cell_of_sq[s])] for s in range(64)]


def placement(squares) -> str:
    """The FEN placement field of 64 letters by square ("." empty)."""
    rows = []
    for rank in range(7, -1, -1):
        row, empty = "", 0
        for f in range(8):
            p = squares[rank * 8 + f]
            if p == ".":
                empty += 1
            else:
                row += (str(empty) if empty else "") + p
                empty = 0
        rows.append(row + (str(empty) if empty else ""))
    return "/".join(rows)


def home_rights(squares, allowed: str = "KQkq") -> str:
    """The castling rights whose king and rook stand on their home squares, within `allowed` ("-" for none)."""
    out = "".join(r for r, (k, rk, _, _, king, rook) in CASTLING.items()
                  if r in allowed and squares[k] == king and squares[rk] == rook)
    return out or "-"


def problem(board: Board) -> str:
    """Why a position cannot occur in a game, or "" when it can: not one king of each colour, a pawn on the first or
    the last rank, more pieces than a side can have, the side not to move in check, castling rights without the king
    and the rook at home, or an en passant square without the pawn that just made a double step."""
    s = board.squares
    if s.count("K") != 1 or s.count("k") != 1:
        return "not one king of each colour"
    if any(p in "Pp" for p in s[:8] + s[56:]):
        return "a pawn on the first or the last rank"
    for name, (q, r, b, n, p) in (("white", "QRBNP"), ("black", "qrbnp")):
        pawns = s.count(p)
        extra = max(0, s.count(q) - 1) + sum(max(0, s.count(x) - 2) for x in (r, b, n))
        if sum(s.count(x) for x in (q, r, b, n, p)) > 15 or pawns > 8 or extra > 8 - pawns:
            return f"more {name} pieces than a side can have"
    them = "b" if board.turn == "w" else "w"
    if board.is_attacked(board.king_sq(them), board.turn):
        return "the side not to move is in check"
    for right in board.castling.replace("-", ""):
        k, rk, _, _, king, rook = CASTLING[right]
        if s[k] != king or s[rk] != rook:
            return "castling rights without the king and the rook at home"
    e = board.ep
    if e is not None:
        if board.turn == "w":
            ok = e // 8 == 5 and s[e - 8] == "p" and s[e] == "." and s[e + 8] == "."
        else:
            ok = e // 8 == 2 and s[e + 8] == "P" and s[e] == "." and s[e - 8] == "."
        if not ok:
            return "an en passant square without a pawn that just made a double step"
    return ""


def parse_fen(text: str) -> Board:
    """A pasted FEN -> its position. Raises ValueError with the reason when it is not the FEN of a legal position.
    The placement and the side to move are needed; castling, en passant and the move counters may be left out."""
    t = (text or "").strip().strip("\"'").strip()
    parts = t.split()
    if not 2 <= len(parts) <= 6:
        raise ValueError("a FEN has the placement, the side to move and up to four more fields")
    rows = parts[0].split("/")
    if len(rows) != 8:
        raise ValueError("the placement does not have 8 ranks")
    for row in rows:
        n = 0
        for ch in row:
            if ch in "12345678":
                n += int(ch)
            elif ch in "KQRBNPkqrbnp":
                n += 1
            else:
                raise ValueError(f"{ch!r} is not a piece")
        if n != 8:
            raise ValueError("a rank does not have 8 squares")
    turn = parts[1]
    if turn not in ("w", "b"):
        raise ValueError("the side to move is not w or b")
    castling = parts[2] if len(parts) > 2 else "-"
    if castling != "-" and (any(c not in "KQkq" for c in castling) or len(set(castling)) != len(castling)):
        raise ValueError("the castling field is not - or some of KQkq")
    castling = "".join(c for c in "KQkq" if c in castling) or "-"
    ep = parts[3] if len(parts) > 3 else "-"
    if ep != "-" and not (len(ep) == 2 and ep[0] in FILES and ep[1] in "36"):
        raise ValueError("the en passant field is not - or a square on the third or the sixth rank")
    try:
        half = int(parts[4]) if len(parts) > 4 else 0
        full = int(parts[5]) if len(parts) > 5 else 1
    except ValueError:
        raise ValueError("the move counters are not numbers") from None
    if half < 0 or full < 1:
        raise ValueError("the move counters are out of range")
    board = Board(f"{parts[0]} {turn} {castling} {ep} {half} {full}")
    why = problem(board)
    if why:
        raise ValueError(why)
    return board


def _could_move(p: str, frm: int, to: int, squares) -> bool:
    """Could the piece p, now on `to`, have come from `frm` in one move (squares: the position after the move)?"""
    df, dr = to % 8 - frm % 8, to // 8 - frm // 8
    white = p.isupper()
    fwd = 1 if white else -1
    u = p.upper()
    step = dr == fwd and abs(df) <= 1
    if u == "P":
        return step or (df == 0 and dr == 2 * fwd and frm // 8 == (1 if white else 6)
                        and squares[frm + 8 * fwd] == ".")
    if step and to // 8 == (7 if white else 0) and u != "K":
        return True  # a pawn that promoted to this piece
    if u == "N":
        return sorted((abs(df), abs(dr))) == [1, 2]
    if u == "K":
        return max(abs(df), abs(dr)) == 1
    straight, diagonal = df == 0 or dr == 0, abs(df) == abs(dr)
    if not ((u == "R" and straight) or (u == "B" and diagonal) or (u == "Q" and (straight or diagonal))):
        return False
    n = max(abs(df), abs(dr))
    d = (df // n if df else 0) + 8 * (dr // n if dr else 0)
    return all(squares[frm + k * d] == "." for k in range(1, n))


def shown_move(squares, highlight) -> tuple:
    """The move that a clear last-move highlight (its two squares) shows on these squares (the position after it):
    (the side that made it, the move, True); (None, None, True) when it shows no move; (side, move, False) when the
    move cannot have been played this way round (with White at the edge these squares were read with)."""
    hl = set(int(s) for s in highlight)
    if len(hl) != 2:
        return None, None, True
    for k, rk, kt, rt, king, rook in CASTLING.values():
        if (squares[kt] == king and squares[rt] == rook and squares[k] == "." and squares[rk] == "." and k in hl
                and hl <= {k, kt, rk, rt}):
            return ("w" if king == "K" else "b"), Move(k, kt), True
    occupied = [s for s in hl if squares[s] != "."]
    if len(occupied) != 1:
        return None, None, True
    to = occupied[0]
    frm = (hl - {to}).pop()
    p = squares[to]
    return ("w" if p.isupper() else "b"), Move(frm, to), _could_move(p, frm, to, squares)


def highlight_move(board: Board, highlight):
    """The last move that a clear highlight shows on a known position, if the side that made it is not the side to
    move now; else None."""
    mover, move, could = shown_move(board.squares, highlight)
    return move if mover is not None and could and mover != board.turn else None


def votes(squares) -> int:
    """How many plain facts of a game in progress hold with White at the edge these squares were read with (see the
    module's text): one for every file whose white pawns all stand below its black pawns, one for the kings on their
    own two first ranks with MEN men or more besides them, one for two or more lone pawns at home and none on the
    other side's first squares (a lone pawn: none of the other colour on its file)."""
    n, lone = 0, set()
    for f in range(8):
        wp = [r for r in range(8) if squares[r * 8 + f] == "P"]
        bp = [r for r in range(8) if squares[r * 8 + f] == "p"]
        if wp and bp:
            n += max(wp) < min(bp)
        else:
            lone.add(f)
    men = sum(p not in ".Kk" for p in squares)
    if "K" in squares and "k" in squares and men >= MEN:
        n += int(list(squares).index("K") // 8 <= 1 and list(squares).index("k") // 8 >= 6)
    home = (sum(squares[8 + f] == "P" for f in lone) + sum(squares[48 + f] == "p" for f in lone))
    away = (sum(squares[48 + f] == "P" for f in lone) + sum(squares[8 + f] == "p" for f in lone))
    return n + int(home >= 2 and away == 0)


def _position(squares, turn: str, rights: str, ep: str = "-") -> Board:
    return Board(f"{placement(squares)} {turn} {home_rights(squares, rights)} {ep} 0 1")


def _option(squares, highlight, rights: str) -> tuple:
    """White at the edge these squares were read with: (possible, why not, the position if the side to move is seen,
    the last move, how it was seen)."""
    mover, move, could = shown_move(squares, highlight)
    if not could:
        return False, "the highlighted move cannot be played this way round", None, None, ""
    if mover is not None:
        p = squares[move.to_sq]
        ep = sq_name((move.from_sq + move.to_sq) // 2) if p in "Pp" and abs(move.to_sq - move.from_sq) == 16 else "-"
        board = _position(squares, "b" if mover == "w" else "w", rights, ep)
        why = problem(board)
        return not why, why, (None if why else board), move, "highlight"
    boards = [_position(squares, t, rights) for t in "wb"]
    whys = [problem(b) for b in boards]
    if all(whys):
        return False, whys[0], None, None, ""
    if any(whys):  # legal with one side to move only: the other side gives check
        return True, "", boards[whys.index("")], None, "check"
    if placement(squares) == START_PLACEMENT and not whys[0]:
        # every piece at home: White is to move (Black's pieces can only come home in an even number of plies, and
        # White's too)
        return True, "", boards[0], None, "start"
    return True, "", None, None, ""


def _edge(possible: list, cells, prior) -> tuple:
    """White's edge among the possible ones: (edge or None, why not)."""
    if prior is not None:
        if prior not in EDGES or prior not in possible:
            return None, "the position is not legal with White at the edge of the game followed"
        other = FLIP[prior]
        mine, theirs = votes(squares_of(cells, prior)), votes(squares_of(cells, other)) if other in possible else 0
        if theirs > mine:
            return None, "the pieces stand as if the board were turned around"
        if mine < theirs + PRIOR_VOTES:
            # too few votes for the game's edge: the board may have been turned around meanwhile
            return None, (f"the pieces do not show that White is still at the edge of the game followed (votes for "
                          f"it {mine}, for the other edge {theirs})")
        return prior, ""
    if len(possible) == 1:
        return possible[0], ""
    v = {wa: votes(squares_of(cells, wa)) for wa in EDGES}
    for wa in EDGES:
        if v[wa] >= v[FLIP[wa]] + VOTES:
            return wa, ""
    return None, f"White's edge is not clear (votes for the bottom {v['bottom']}, for the top {v['top']})"


def place(cells, highlight=(), prior=None, rights: str = "KQkq", before=None, watched: bool = False) -> Found:
    """A board read square by square -> the position to follow from. cells: 64 letters in screen order, every one
    sure; highlight: the two screen cells of a clear last-move highlight, or (); prior: White's edge of a game followed
    before, else None; rights: the castling rights that can still exist; before: the cells of an earlier still reading
    of the same board that did not tell whose turn it was; watched: the caller saw the board between the two readings,
    so that at most the plies of one move of the board came between them (a single legal move then is one ply: three
    plies in a row before the board is still are not followed). Without watched, before tells nothing."""
    opts = {}
    for wa in EDGES:
        o = Orientation(wa)
        opts[wa] = _option(squares_of(cells, wa), [int(o.sq_of_cell[int(c)]) for c in highlight], rights)
    possible = [wa for wa in EDGES if opts[wa][0]]
    if not possible:
        return Found(code="illegal", why=opts["bottom"][1] or opts["top"][1])
    wa, why = _edge(possible, cells, prior)
    if wa is None:
        return Found(code="orientation", why=why)
    _, _, board, move, how = opts[wa]
    if board is not None:
        return Found(board, wa, move, how)
    why = "no clear last-move highlight shows whose turn it is"
    if before is not None and watched:
        found = between(squares_of(before, wa), squares_of(cells, wa), rights)
        if len(found) == 1:
            side, move, board = found[0]
            return Found(board, wa, move, "move", before=_position(squares_of(before, wa), side, rights))
        why += ", and no single legal move leads from the reading before to this one"
    return Found(white_at=wa, code="side", why=why)


def between(before, after, rights: str = "KQkq") -> list:
    """The single legal moves that lead from one placement to the other (64 letters by square each), for either side
    to move: [(side, move, the position after it)]. Castling is allowed where king and rook stand at home before,
    within rights; an en passant capture is not known (no square is set before)."""
    changed = {s for s in range(64) if before[s] != after[s]}
    if not 2 <= len(changed) <= 4:
        return []
    want, out = list(after), []
    for side in "wb":
        b = _position(before, side, rights)
        if problem(b):
            continue
        for m in b.legal_moves():
            if m.from_sq not in changed:
                continue
            undo = b.push(m)
            if b.squares == want:
                done = b.copy()
                done.halfmove, done.fullmove = 0, 1
                out.append((side, m, done))
            b.pop(undo)
    return out
