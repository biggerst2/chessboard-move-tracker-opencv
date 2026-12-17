"""Post-game analysis with Stockfish. Every position of a saved PGN is searched once, at depth 25 by default, and two
new files are written next to the game; the game's own file is never touched:

    parti_<stamp>_analys.pgn  the moves with ?!, ? or ?? after a bad move and a short comment after every move: the
                              evaluation after it (from White, in pawns; #3 is a mate in 3) and, after a bad move, the
                              better move in SAN with its evaluation
    parti_<stamp>_analys.txt  a short summary per side in plain Swedish

(_analys_2, _analys_3, ... when a game is analysed again: an earlier analysis is never overwritten either.)

The engine is used only to analyse a game AFTER it is finished. While a game is being followed on this computer a
flag is up (a named Windows mutex, LIVE_FLAG): an analysis does not start while it is up and stops when it goes up,
and following a game first waits a moment for the analyses' engines (ENGINE_FLAG) to end.

Moves are judged exactly as brown_board does (lila, modules/analyse, Advice.scala), from the values before and after the
move, both from the mover:
  - both centipawns (CpAdvice): each is kept within +-1000 cp (Cp.ceiled) and turned into the winning chances
        wc = 2 / (1 + exp(-0.00368208 * cp)) - 1, from -1 to 1;
    a drop of 0.1 or more is an inaccuracy (?!), 0.2 or more a mistake (?), 0.3 or more a blunder (??), which is 5,
    10 and 15 points of win% = 50 + 50 * wc;
  - a mate created (MateAdvice: no mate before, a mate against the mover after): an inaccuracy when he was below
    -999 cp before, a mistake below -700 cp, a blunder otherwise;
  - a mate lost (his own mate before, no mate or a mate against him after): an inaccuracy when more than 999 cp are
    left, a mistake when more than 700 cp are, a blunder otherwise (a mate against him counts as 0 cp);
  - a mate of his own that only gets longer, a mate found, and a move with a mate against him before: not judged.
A move that is the engine's best move is never judged. The win% in the summary is brown_board's too, a mate counting as
1000 cp, and its worst moves come gravest judgement first. The centipawn loss is the drop of the evaluation from the
mover, with both evaluations kept within +-1000 cp (a mate counts as 1000); its mean per side is the average
centipawn loss.

The positions are searched in the order of the game, each with the moves played so far (the engine sees
repetitions), and the hash is kept from one position to the next. The evaluation before a move is the position's own
(its best move's), the one after it is the next position's, so every position is searched once; a position where the
game is over (mate or stalemate) is not searched. Progress is reported per ply. A stop, a live game, or an engine
that dies or hangs ends the analysis early: what was analysed is saved and marked as partial."""
from __future__ import annotations

import contextlib
import math
import os
import queue
import re
import sys
import threading
import time
from dataclasses import dataclass, field

from .engine import CONFIG, DEPTH, MATE, Engine, EngineError, load_settings
from .movegen import START_FEN, Board

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GAMES = os.path.join(ROOT, "partier")   # where the scanner saves the games (scanner.FOLDER)
K = 0.00368208          # brown_board's winning-chances curve
JUDGEMENTS = ((0.3, "blunder"), (0.2, "mistake"), (0.1, "inaccuracy"))  # a drop of the winning chances of at least
MATE_JUDGEMENTS = ((999, "inaccuracy"), (700, "mistake"))  # a mate created or lost with more cp than this; else blunder
RANK = {"": 0, "inaccuracy": 1, "mistake": 2, "blunder": 3}
NAG = {"inaccuracy": "?!", "mistake": "?", "blunder": "??"}
WORD = {"inaccuracy": "Inexakthet", "mistake": "Misstag", "blunder": "Blunder"}
WITH_ARTICLE = {"inaccuracy": "en inexakthet", "mistake": "ett misstag", "blunder": "en blunder"}
COUNTS = (("inaccuracy", "en inexakthet", "inexaktheter"), ("mistake", "ett misstag", "misstag"),
          ("blunder", "en blunder", "blundrar"))
CP_CAP = 1000           # brown_board's Cp.ceiled: evaluations within +-1000 cp for the curve and the centipawn loss
LIVE_FLAG = "Local\\chess_tracker_live_game"   # up while a game is followed live (the window's På, the run command)
ENGINE_FLAG = "Local\\chess_tracker_engine"    # up while an analysis has its engine running
LIVE_EVERY = 0.25       # s between two looks at the live-game flag during an analysis
ENGINE_WAIT = 5.0       # s that a live game waits for analyses elsewhere to end their engines
SYNCHRONIZE = 0x00100000
TEXT = {
    "progress": "Analyserar drag {n} av {m}",
    "starting": "Startar analysen av {name}.",
    "engine_slow": "Schackmotorn startar långsamt eftersom datorn är upptagen. Analysen väntar på den.",
    "stopping": "Stoppar analysen.",
    "scanner_on": "Skannern är på. Analysen körs bara när skannern är av.",
    "no_game": "Det finns inget sparat parti att analysera.",
    "no_moves": "Partiet har inga drag att analysera.",
    "done": "Analysen är klar. Den är sparad i {name}.",
    "partial": "Analysen är ofullständig. Det som hann analyseras är sparat i {name}.",
    "nothing": "Analysen stoppades innan något drag var analyserat.",
}
TAG = re.compile(r'^\s*\[\s*([A-Za-z0-9_]+)\s+"((?:[^"\\]|\\.)*)"\s*\]\s*$')
TOKEN = re.compile(r"\{[^}]*\}?|;[^\n]*|\(|\)|\$\d+|[^\s{}();$]+")
NUMBER = re.compile(r"^\d+\.+")
RESULTS = ("1-0", "0-1", "1/2-1/2", "*")


class AnalysisError(Exception):
    """The game cannot be analysed (no file, no moves, a live game on). The text is a short Swedish sentence."""


@dataclass
class Game:
    headers: list            # (tag, value) in the file's order
    start: Board
    moves: list              # movegen.Move from start
    result: str = "*"


@dataclass
class Judged:
    """One move whose position before and after are both known."""
    ply: int                 # 1 = the game's first move
    number: str              # "12." or "12..."
    san: str
    side: str                # "w" or "b", the mover
    before: int              # value of the position before the move (its best move's), from the mover
    after: int               # value of the position after the move, from the mover
    best: str                # the engine's best move in SAN, "" when it is the move played
    drop: float              # the mover's win% lost by the move, as brown_board counts it (within +-1000 cp)
    loss: int                # the mover's centipawns lost by the move
    judgement: str = ""      # "", "inaccuracy", "mistake" or "blunder"


@dataclass
class Report:
    source: str              # the game's PGN
    total: int               # moves in the game
    depth: int
    engine: str = ""
    plies: list = field(default_factory=list)   # Judged, the game's first moves in order
    stopped: bool = False    # by a stop or a live game
    live: bool = False       # ... by a live game on this computer
    error: str = ""          # the engine died or hung
    save_error: str = ""
    seconds: float = 0.0
    pgn_out: str = ""
    txt_out: str = ""
    summary: str = ""

    @property
    def partial(self) -> bool:
        return self.stopped or bool(self.error) or len(self.plies) < self.total


# ---- evaluations --------------------------------------------------------------------------------------------
def is_mate(value: int) -> bool:
    """A value (Score.value) that is a mate, not centipawns."""
    return abs(value) >= MATE // 2


def centipawns(value: int) -> int:
    """A value within +-CP_CAP, as brown_board's Cp.ceiled: a mate counts as CP_CAP."""
    return max(-CP_CAP, min(CP_CAP, value))


def winning_chances(value: int) -> float:
    """BrownBoard's winning chances (-1..1) of the side a value is from, of the value within +-CP_CAP."""
    return max(-1.0, min(1.0, 2 / (1 + math.exp(-K * centipawns(value))) - 1))


def win_percent(value: int) -> float:
    """The winning chance (0..100) of the side a value is from, as brown_board counts it: 50 + 50 * winning_chances."""
    return 50 + 50 * winning_chances(value)


def judge_drop(delta: float) -> str:
    """A drop of the mover's winning chances -> "blunder" (0.3 or more), "mistake" (0.2), "inaccuracy" (0.1) or ""."""
    for least, name in JUDGEMENTS:
        if delta >= least:
            return name
    return ""


def judge(before: int, after: int) -> str:
    """BrownBoard's judgement of a move from the values before and after it, both from the mover: "blunder", "mistake",
    "inaccuracy" or "". Both centipawns: by the drop of the winning chances (CpAdvice). With a mate (MateAdvice): a
    mate created against the mover by how far down he was before it, his own mate lost by what he keeps after it (0
    when he is mated instead); more than 999 cp is an inaccuracy, more than 700 a mistake, less a blunder. A mate of
    his own that only gets longer, a mate found, or a mate against him before the move is not judged."""
    if not is_mate(before) and not is_mate(after):
        return judge_drop(winning_chances(before) - winning_chances(after))
    if not is_mate(before) and after < 0:                                       # a mate created
        margin = -before
    elif before > 0 and is_mate(before) and not (is_mate(after) and after > 0):  # his mate lost
        margin = 0 if is_mate(after) else after
    else:
        return ""
    for least, name in MATE_JUDGEMENTS:
        if margin > least:
            return name
    return "blunder"


def eval_text(value: int) -> str:
    """A value from White as a comment shows it: +0.35, -1.20, 0.00, #3 (White mates in 3), #-2 (Black mates in 2)."""
    if abs(value) >= MATE // 2:
        n = MATE - abs(value)
        return f"#{n}" if value > 0 else f"#-{n}"
    return "0.00" if value == 0 else f"{value / 100:+.2f}"


# ---- reading a game -----------------------------------------------------------------------------------------
def parse_pgn(text: str) -> Game:
    """The first game in a PGN text. A start other than the standard one comes from the FEN tag (SetUp 1).
    Comments, variations, NAGs, move numbers and !? after a move are skipped."""
    headers, body, in_moves = [], [], False
    for line in text.splitlines():
        if line.startswith("%"):
            continue
        m = TAG.match(line)
        if m:
            if in_moves:
                break  # the next game's tags
            headers.append((m.group(1), re.sub(r"\\(.)", r"\1", m.group(2))))
            continue
        if line.strip():
            in_moves = True
        body.append(line)
    tags = dict(headers)
    fen = tags.get("FEN", "").strip()
    try:
        start = Board(fen) if fen and tags.get("SetUp", "1").strip() != "0" else Board()
        start.legal_moves()
    except (ValueError, IndexError) as exc:
        raise AnalysisError("Partiets FEN går inte att läsa.") from exc
    b, moves, depth, result = start.copy(), [], 0, tags.get("Result", "*")
    for tok in TOKEN.findall("\n".join(body)):
        if tok[0] in "{;$":
            continue
        if tok == "(":
            depth += 1
            continue
        if tok == ")":
            depth = max(0, depth - 1)
            continue
        if depth:
            continue
        if tok in RESULTS:
            result = tok
            break
        san = NUMBER.sub("", tok)
        if not san or not set(san) - set("!?+-=/"):
            continue  # a move number, or an annotation on its own
        try:
            m = b.parse_san(san)
        except (ValueError, IndexError) as exc:
            raise AnalysisError(f"Draget {tok} efter {len(moves)} halvdrag går inte att läsa.") from exc
        moves.append(m)
        b.push(m)
    return Game(headers, start, moves, result)


def read_game(path: str) -> Game:
    try:
        with open(path, encoding="utf-8-sig", errors="replace") as f:
            return parse_pgn(f.read())
    except OSError as exc:
        raise AnalysisError(f"Partiet {path} kunde inte läsas.") from exc


def newest_game(folder: str = GAMES) -> str | None:
    """The newest saved game in folder that has a move: parti_*.pgn, not an analysis, the last written first."""
    try:
        names = os.listdir(folder)
    except OSError:
        return None
    found = []
    for name in names:
        if name.startswith("parti_") and name.lower().endswith(".pgn") and "_analys" not in name:
            path = os.path.join(folder, name)
            try:
                found.append((os.path.getmtime(path), name, path))
            except OSError:
                continue
    for _, _, path in sorted(found, reverse=True):
        try:
            if read_game(path).moves:
                return path
        except AnalysisError:
            continue
    return None


# ---- judging and writing ------------------------------------------------------------------------------------
def san_of(board: Board, uci: str) -> str:
    try:
        return board.san(board.parse_uci(uci))
    except (ValueError, IndexError):
        return uci


def judge_moves(game: Game, boards: list, values: list, bests: list) -> list:
    """Judged for every move from the start whose positions before and after both have a value."""
    out = []
    for i, m in enumerate(game.moves, 1):
        if values[i - 1] is None or values[i] is None:
            break
        b = boards[i - 1]
        before, after = values[i - 1], -values[i]
        best = bests[i - 1]
        if best is None or best == m.uci():
            drop, loss, best_san, judgement = 0.0, 0, "", ""
        else:
            drop = max(0.0, win_percent(before) - win_percent(after))
            loss = max(0, centipawns(before) - centipawns(after))
            best_san, judgement = san_of(b, best), judge(before, after)
        number = f"{b.fullmove}." if b.turn == "w" else f"{b.fullmove}..."
        out.append(Judged(i, number, b.san(m), b.turn, before, after, best_san, drop, loss, judgement))
    return out


def comment(j: Judged, after: Board) -> str:
    """The comment after a judged move: the evaluation after it from White, and after a bad move the better one."""
    if not after.legal_moves():
        text = "Matt." if after.in_check() else "Patt."
    else:
        text = eval_text(j.after if j.side == "w" else -j.after)
    if j.judgement:
        best = eval_text(j.before if j.side == "w" else -j.before)
        text += f" {WORD[j.judgement]}. Bättre var {j.best} med {best}."
    return text


def _first(n: int) -> str:
    return "Bara det första draget är analyserat." if n == 1 else f"Bara de första {n} dragen är analyserade."


def _escape(v: str) -> str:
    return v.replace("\\", "\\\\").replace('"', '\\"')


def _wrap(tokens: list, width: int = 80) -> str:
    lines, line = [], ""
    for tok in tokens:
        if line and len(line) + 1 + len(tok) > width:
            lines.append(line)
            line = tok
        else:
            line = f"{line} {tok}" if line else tok
    lines.append(line)
    return "\n".join(lines)


def annotated_pgn(game: Game, report: Report) -> str:
    """The game again, every move kept, with ?!, ? or ?? after a bad move and a comment after every judged move. The
    tags are the game's own (SetUp and FEN kept) and an Annotator tag; a partial analysis says so first."""
    judged = {j.ply: j for j in report.plies}
    tags = [(k, v) for k, v in game.headers if k != "Annotator"]
    if not tags:
        tags = [("Event", "?"), ("Site", "?"), ("Date", "????.??.??"), ("Round", "?"), ("White", "?"),
                ("Black", "?")]
    names = {k for k, _ in tags}
    if "Result" not in names:
        tags.append(("Result", game.result))
    if game.start.fen() != START_FEN and "FEN" not in names:
        tags += [("SetUp", "1"), ("FEN", game.start.fen())]
    tags.append(("Annotator", f"{report.engine} djup {report.depth}" + (" ofullständig" if report.partial else "")))
    tokens = ["{Ofullständig analys. " + _first(len(report.plies)) + "}"] if report.partial else []
    b = game.start.copy()
    number = True
    for i, m in enumerate(game.moves, 1):
        if b.turn == "w":
            tokens.append(f"{b.fullmove}.")
        elif number:
            tokens.append(f"{b.fullmove}...")
        j = judged.get(i)
        tokens.append(b.san(m) + (NAG[j.judgement] if j is not None and j.judgement else ""))
        b.push(m)
        text = comment(j, b) if j is not None else ""
        if text:
            tokens.append("{" + text + "}")
        number = bool(text)
    tokens.append(game.result)
    return "\n".join(f'[{k} "{_escape(v)}"]' for k, v in tags) + "\n\n" + _wrap(tokens) + "\n"


def _took(seconds: float) -> str:
    s = int(round(seconds))
    if s < 120:
        return f"Analysen tog {s} sekund{'' if s == 1 else 'er'}."
    return f"Analysen tog {int(round(seconds / 60))} minuter."


def _cp(n: int) -> str:
    return f"{n} centibonde" if n == 1 else f"{n} centibönder"


def _points(drop: float) -> str:
    n = int(round(drop))
    return f"{n} procentenhet" if n == 1 else f"{n} procentenheter"


def _mate_text(j) -> list:
    """What a move judged by the mate rules did, in short sentences (one number each): it gave the opponent a forced
    mate, or it let the mover's own forced mate slip. [] for a move judged by the winning chances."""
    if not j.judgement or not (is_mate(j.before) or is_mate(j.after)):
        return []
    if not is_mate(j.before) and j.after < 0:
        return ["Draget gav motståndaren en tvingad matt.",
                f"Motståndaren kunde sedan göra matt på {MATE - abs(j.after)} drag."]
    out = ["Draget släppte en tvingad matt.", f"Före draget fanns matt på {MATE - abs(j.before)} drag."]
    if is_mate(j.after):
        out.append("Sedan kunde motståndaren göra matt i stället.")
    return out


def summary(report: Report, name: str) -> str:
    """The short summary per side in plain Swedish: inaccuracies, mistakes, blunders, the average centipawn loss and
    the three worst moves with the better move, the gravest judgement first and then the largest win% drop."""
    what = "ställningarna" if report.partial else "varje ställning"
    lines = [f"Analys av {name}.", f"{report.engine} analyserade {what} på djup {report.depth}."]
    if report.partial:
        lines.append("Analysen är ofullständig.")
        if report.error:
            lines.append(report.error)
        elif report.live:
            lines.append("Den stoppades när skannern startades.")
        elif report.stopped:
            lines.append("Den stoppades innan den var klar.")
        lines += [_first(len(report.plies)), f"Partiet har {report.total} drag."]
    lines.append(_took(report.seconds))
    for side, word in (("w", "Vit"), ("b", "Svart")):
        mine = [j for j in report.plies if j.side == side]
        lines += ["", word]
        if not mine:
            lines.append(f"{word} har inga analyserade drag.")
            continue
        for kind, one, many in COUNTS:
            c = sum(1 for j in mine if j.judgement == kind)
            lines.append(f"{word} gjorde {one if c == 1 else f'inga {many}' if c == 0 else f'{c} {many}'}.")
        lines.append(f"{word} förlorade i snitt {_cp(round(sum(j.loss for j in mine) / len(mine)))} per drag.")
        worst = sorted((j for j in mine if j.best and (j.loss > 0 or j.judgement)),
                       key=lambda j: (-RANK[j.judgement], -j.drop, -j.loss, j.ply))[:3]
        if not worst:
            lines.append(f"Inget av {word}s drag förlorade något.")
        for rank, j in zip(("Sämsta", "Näst sämsta", "Tredje sämsta"), worst):
            parts = [f"{rank} draget var {j.number} {j.san}."]
            if j.judgement:
                parts.append(f"Det var {WITH_ARTICLE[j.judgement]}.")
            # a move judged by the mate rules says what it did with the mate; a drop or a cost that rounds to 0 (a
            # mate lost with the win kept, a mate given when already lost) is not said
            parts += _mate_text(j)
            if int(round(j.drop)) > 0:
                parts.append(f"Vinstchansen föll med {_points(j.drop)}.")
            if j.loss > 0:
                parts.append(f"Det kostade {_cp(j.loss)}.")
            parts.append(f"Bättre var {j.best}.")
            lines.append(" ".join(parts))
    return "\n".join(lines) + "\n"


def out_paths(pgn_path: str, n: int = 1) -> tuple:
    """parti_X.pgn -> parti_X_analys.pgn and .txt (n 2, 3, ...: parti_X_analys_2.pgn and .txt)."""
    base = os.path.splitext(pgn_path)[0] + ("_analys" if n == 1 else f"_analys_{n}")
    return base + ".pgn", base + ".txt"


def _write_new(path: str, text: str) -> None:
    with open(path, "x", encoding="utf-8", newline="\n") as f:
        f.write(text)


def save(game: Game, report: Report) -> None:
    """Write the annotated PGN and the summary as two new files; an existing file is never overwritten."""
    text = annotated_pgn(game, report)
    n = 0
    while True:
        n += 1
        pgn_out, txt_out = out_paths(report.source, n)
        if os.path.exists(pgn_out) or os.path.exists(txt_out):
            continue
        try:
            _write_new(pgn_out, text)
        except FileExistsError:
            continue
        try:
            _write_new(txt_out, report.summary)
        except FileExistsError:
            os.remove(pgn_out)  # our own file of a moment ago: the pair goes to the next free name
            continue
        report.pgn_out, report.txt_out = pgn_out, txt_out
        return


# ---- live games on this computer ----------------------------------------------------------------------------
_K32: list = []


def _kernel32():
    if not _K32:
        k = None
        if sys.platform == "win32":
            try:
                import ctypes
                from ctypes import wintypes
                k = ctypes.WinDLL("kernel32", use_last_error=True)
                k.CreateMutexW.restype = wintypes.HANDLE
                k.CreateMutexW.argtypes = (wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR)
                k.OpenMutexW.restype = wintypes.HANDLE
                k.OpenMutexW.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR)
                k.CloseHandle.restype = wintypes.BOOL
                k.CloseHandle.argtypes = (wintypes.HANDLE,)
            except (ImportError, OSError, AttributeError):
                k = None
        _K32.append(k)
    return _K32[0]


class Flag:
    """A name that every program on this computer can see while it is up: a named Windows mutex, held open while up
    and gone with the program that holds it (no stale state after a crash). Elsewhere it does nothing."""

    def __init__(self, name: str):
        self.name, self.handle = name, None

    def up(self) -> "Flag":
        k = _kernel32()
        if self.handle is None and k is not None:
            self.handle = k.CreateMutexW(None, False, self.name) or None
        return self

    def down(self) -> None:
        k = _kernel32()
        if self.handle is not None and k is not None:
            k.CloseHandle(self.handle)
        self.handle = None

    def __enter__(self) -> "Flag":
        return self.up()

    def __exit__(self, *exc) -> None:
        self.down()


def flag_up(name: str) -> bool:
    k = _kernel32()
    if k is None:
        return False
    h = k.OpenMutexW(SYNCHRONIZE, False, name)
    if not h:
        return False
    k.CloseHandle(h)
    return True


def live_game_running() -> bool:
    """A game is followed live somewhere on this computer (a window's scanner is on, or the run command)."""
    return flag_up(LIVE_FLAG)


def wait_for_engines(timeout: float = ENGINE_WAIT) -> bool:
    """Wait until no analysis on this computer has its engine running; False if one still has after timeout s."""
    end = time.monotonic() + timeout
    while flag_up(ENGINE_FLAG):
        if time.monotonic() >= end:
            return False
        time.sleep(0.05)
    return True


@contextlib.contextmanager
def live_game(timeout: float = ENGINE_WAIT):
    """Around a game followed live: the flag is up, and analyses already running get up to timeout s to stop."""
    flag = Flag(LIVE_FLAG).up()
    try:
        wait_for_engines(timeout)
        yield flag
    finally:
        flag.down()


class Halt:
    """is_set() once the stop event is set or a game is followed live on this computer (live True)."""

    def __init__(self, event):
        self.event = event
        self.live = False
        self._next = 0.0

    def is_set(self) -> bool:
        if self.event.is_set():
            return True
        now = time.monotonic()
        if now >= self._next:
            self._next = now + LIVE_EVERY
            self.live = live_game_running()
        return self.live


# ---- the analysis -------------------------------------------------------------------------------------------
def analyse_file(path: str, engine: Engine, depth: int = DEPTH, progress=None, stop=None,
                 write: bool = True, status=None) -> Report:
    """Analyse the game in `path` with `engine`, which is started here and closed at the end. progress(n, m) comes
    before each search ("drag n av m"); stop is a threading.Event. An engine slow to start (a busy disk) is waited
    for up to its start_timeout, and status(text) says so meanwhile (TEXT["engine_slow"], once). Raises
    AnalysisError when the game cannot be read, has no moves or a game is followed live, and EngineError when the
    engine cannot start (a stop during the start ends the analysis as stopped instead); an engine that dies or hangs
    later ends the analysis early (Report.error). The files are written unless write is False or no move was
    judged."""
    game = read_game(path)
    n = len(game.moves)
    if n == 0:
        raise AnalysisError(TEXT["no_moves"])
    if live_game_running():
        raise AnalysisError(TEXT["scanner_on"])
    halt = Halt(stop if stop is not None else threading.Event())
    boards = [game.start.copy()]
    for m in game.moves:
        b = boards[-1].copy()
        b.push(m)
        boards.append(b)
    ucis = [m.uci() for m in game.moves]
    values, bests = [None] * (n + 1), [None] * (n + 1)
    report = Report(source=os.path.abspath(path), total=n, depth=int(depth))
    t0 = time.monotonic()
    if halt.is_set():
        report.stopped = True
    else:
        flag = Flag(ENGINE_FLAG).up()
        told = []

        def waiting(seconds: float) -> None:
            if status is not None and not told:
                told.append(seconds)
                status(TEXT["engine_slow"])

        try:
            try:
                engine.start(waiting=waiting, stop=halt)
            except EngineError:
                if not halt.is_set():
                    raise
                report.stopped = True
            if not report.stopped:
                report.engine = engine.name or os.path.splitext(os.path.basename(engine.path))[0]
                engine.new_game()
            try:
                for i, b in enumerate(boards if not report.stopped else []):
                    if not b.legal_moves():  # the game is over: no search
                        values[i] = -MATE if b.in_check() else 0
                        continue
                    if progress is not None:
                        progress(min(i + 1, n), n)
                    if halt.is_set():
                        report.stopped = True
                        break
                    r = engine.analyse(game.start, depth, halt, moves=ucis[:i])
                    if r.stopped or r.score is None:
                        report.stopped = True
                        break
                    values[i], bests[i] = r.score.value(), r.best
            except EngineError as exc:
                if halt.is_set():
                    report.stopped = True
                else:
                    report.error = str(exc)
        finally:
            engine.close()
            flag.down()
    report.live = report.stopped and halt.live and not halt.event.is_set()
    report.seconds = time.monotonic() - t0
    report.plies = judge_moves(game, boards, values, bests)
    report.summary = summary(report, os.path.basename(path))
    if write and report.plies:
        try:
            save(game, report)
        except OSError as exc:
            report.save_error = f"Analysen kunde inte sparas. {exc}"
    return report


def done_text(report: Report) -> str:
    """The one status line after an analysis: where it is saved, or why nothing is."""
    if report.save_error:
        return report.save_error
    if not report.txt_out:
        return report.error or TEXT["nothing"]
    names = f"{os.path.basename(report.pgn_out)} och {os.path.basename(report.txt_out)}"
    if not report.partial:
        return TEXT["done"].format(name=names)
    return (report.error + " " if report.error else "") + TEXT["partial"].format(name=names)


class Job:
    """One analysis in a thread of its own, for the window. The thread never touches the window (a Tk object used or
    collected outside Tk's thread aborts the program): it only puts ("progress", n, m), ("status", text) (the engine is
    slow to start), ("done", Report) or ("failed", text) on `messages`. stop() asks it to end, and what was analysed is saved, marked as partial;
    kill() ends the engine program at once. Without an engine or a depth they come from engine.json and the
    defaults."""

    def __init__(self, pgn_path: str, engine: Engine | None = None, depth: int | None = None,
                 config: str | None = CONFIG):
        self.path, self.engine, self.depth, self.config = pgn_path, engine, depth, config
        self.messages: queue.Queue = queue.Queue()
        self.stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, name="analysis", daemon=True)

    def start(self) -> "Job":
        self._thread.start()
        return self

    @property
    def alive(self) -> bool:
        return self._thread.is_alive()

    def stop(self) -> None:
        self.stop_event.set()

    def join(self, timeout: float | None = None) -> bool:
        """True once the thread has ended."""
        if self._thread.ident is not None:
            self._thread.join(timeout)
        return not self._thread.is_alive()

    def kill(self) -> None:
        self.stop_event.set()
        engine = self.engine
        if engine is not None:
            engine.kill()

    def _progress(self, n: int, m: int) -> None:
        self.messages.put(("progress", n, m))

    def _status(self, text: str) -> None:
        self.messages.put(("status", text))

    def _run(self) -> None:
        try:
            depth = self.depth
            if self.engine is None or depth is None:
                s = load_settings(self.config)
                depth = depth or s["depth"]
                if self.engine is None:
                    self.engine = Engine(s["path"], s["threads"], s["hash_mb"])
            report = analyse_file(self.path, self.engine, depth, progress=self._progress, stop=self.stop_event,
                                  status=self._status)
            self.messages.put(("done", report))
        except (AnalysisError, EngineError, OSError) as exc:
            self.messages.put(("failed", str(exc)))
        except Exception as exc:  # noqa: BLE001 - the window says what went wrong instead of a silent thread
            self.messages.put(("failed", f"Analysen misslyckades. {type(exc).__name__}: {exc}"))


# ---- the command line ---------------------------------------------------------------------------------------
def _print_progress(n: int, m: int) -> None:
    print(TEXT["progress"].format(n=n, m=m), flush=True)


def _wait(thread: threading.Thread) -> None:
    while thread.is_alive():
        thread.join(0.2)  # short joins: Ctrl+C reaches the main thread between them


def cli(args) -> int:
    """python -m chess_tracker analyse [PGN] [--depth N] [--engine PATH] [--threads N] [--hash MB]: the newest saved
    game when no PGN is given. Prints the progress per ply and the summary. Ctrl+C stops the analysis and saves what
    was analysed. Exit code 0 when complete, 3 when stopped early, 2 when a game is followed live, 1 on errors."""
    try:
        s = load_settings(CONFIG if args.config is None else args.config)
    except EngineError as exc:
        print(exc)
        return 1
    path = args.pgn or newest_game(GAMES)
    if not path:
        print(TEXT["no_game"])
        return 1
    if not os.path.isfile(path):
        print(f"Hittar inget parti i {path}.")
        return 1
    if live_game_running():
        print(TEXT["scanner_on"])
        return 2
    depth, threads, hash_mb = args.depth or s["depth"], args.threads or s["threads"], args.hash_mb or s["hash_mb"]
    engine = Engine(args.engine or s["path"], threads, hash_mb)
    print(f"Analyserar {path}.", flush=True)
    threads_text = f"{threads} tråd" if threads == 1 else f"{threads} trådar"
    print(f"Djupet är {depth}. Motorn använder {threads_text}. Hashen är {hash_mb} MB.", flush=True)
    stop, box = threading.Event(), {}

    def work() -> None:
        try:
            box["report"] = analyse_file(path, engine, depth, progress=_print_progress, stop=stop,
                                         status=lambda text: print(text, flush=True))
        except (AnalysisError, EngineError, OSError) as exc:
            box["error"] = str(exc)
        except Exception as exc:  # noqa: BLE001
            box["error"] = f"Analysen misslyckades. {type(exc).__name__}: {exc}"

    worker = threading.Thread(target=work, name="analysis", daemon=True)
    worker.start()
    try:
        _wait(worker)
    except KeyboardInterrupt:
        print(TEXT["stopping"], flush=True)
        stop.set()
        try:
            _wait(worker)
        except KeyboardInterrupt:
            engine.kill()
            worker.join(10)
    if "error" in box:
        print(box["error"])
        return 2 if box["error"] == TEXT["scanner_on"] else 1
    report = box.get("report")
    if report is None:
        print("Analysen avbröts.")
        return 1
    print(flush=True)
    print(report.summary.rstrip("\n"))
    print()
    print(done_text(report), flush=True)
    if not report.partial:
        return 0
    return 1 if report.error or not report.txt_out else 3
