"""A small UCI client for a chess engine, Stockfish 19 in engine\\sf19 by default. It is used only to analyse a game
after it is finished (analysis.py): nothing here runs while a game is being followed, and nothing here draws.

Engine(path, threads, hash_mb).start() starts the program and checks that it speaks UCI. analyse(position, depth,
stop_event) searches one position and returns its score from the side to move (centipawns or mate), the best move and
the principal variation. Every wait has a timeout: an engine that dies gives an EngineError with its exit code at
once, and one that stops answering is found by isready pings during a search and killed. The text of every
EngineError is a short Swedish sentence for the window and the command line.

The engine program is a console program started without a console window, in a process group of its own (Ctrl+C in a
console stops the analysis, not the engine) and at below-normal priority (the computer stays responsive). A path that
ends in .py is run with this Python (the tests' fake engine).

load_settings() reads engine.json next to the program when it exists, for example
    {"path": "engine/sf19/stockfish/stockfish-windows-x86-64-universal.exe", "threads": 10, "hash_mb": 256,
     "depth": 25}
Every key is optional and a relative path is taken from the file's folder. --engine PATH and the other command-line
options go before it."""
from __future__ import annotations

import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field

from .resources import engine_dir

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# The Stockfish program, resolved through engine_dir() so it is found both from source and in a PyInstaller build.
# ROOT is kept so engine.json is still read next to the package when run from source.
DEFAULT_PATH = os.path.join(engine_dir(), "sf19", "stockfish", "stockfish-windows-x86-64-universal.exe")
CONFIG = os.path.join(ROOT, "engine.json")
DEPTH = 25              # the default search depth per position
HASH_MB = 256
MATE = 100000           # Score.value of a mate: MATE - n for a mate in n, -MATE + n when mated in n
START_TIMEOUT = 300.0   # s for uciok after uci: from a busy hard disk the 100 MB program took 99 to 120 s to answer
                        # (2026-11-07, other programs loading the disk; 0.3 to 2.4 s when the disk is free)
SLOW_START = 5.0        # s without uciok before the waiting is told (start(waiting=...)), and again every this many s
READY_TIMEOUT = 30.0    # s for readyok after isready (a big hash is allocated and cleared first)
PING_EVERY = 20.0       # s of silence in a search before isready is sent ...
PING_TIMEOUT = 15.0     # ... and readyok must come within this, or the engine counts as hung and is killed
STOP_TIMEOUT = 10.0     # s for bestmove after stop
QUIT_TIMEOUT = 3.0      # s for the program to end after quit, and for a killed program to be gone
POLL = 0.05             # s between two looks at the stop event while the engine thinks
UCI_MOVE = re.compile(r"[a-h][1-8][a-h][1-8][qrbn]?$")


class EngineError(RuntimeError):
    """The engine is missing, died or does not answer. The text is a short Swedish sentence."""


def default_threads() -> int:
    """The CPU count minus 2 (the computer stays usable), at least 1."""
    return max(1, (os.cpu_count() or 1) - 2)


@dataclass(frozen=True)
class Score:
    """A score from the side to move: cp centipawns, or mate in `mate` moves (negative: the side to move is mated in
    that many; 0: the side to move is checkmated, as UCI says it)."""
    cp: int | None = None
    mate: int | None = None

    def value(self) -> int:
        """One number from the side to move: the centipawns, or +-MATE corrected by the distance to the mate."""
        if self.mate is None:
            return int(self.cp or 0)
        return MATE - self.mate if self.mate > 0 else -MATE - self.mate

    def __str__(self) -> str:
        return f"mate {self.mate}" if self.mate is not None else f"cp {self.cp}"


@dataclass
class Info:
    """One parsed info line that has a score (multipv 1)."""
    depth: int
    score: Score
    bound: str = ""     # "", "lowerbound" or "upperbound"
    pv: list = field(default_factory=list)


@dataclass
class Result:
    """The answer to one go: the score from the side to move, the best move (UCI, None without a legal move), the
    principal variation (UCI) and the depth of the score. stopped: stop was sent before bestmove came."""
    score: Score | None
    best: str | None
    pv: list
    depth: int
    stopped: bool = False


def parse_info(line: str) -> Info | None:
    """An info line with a score -> Info; None for every other line (info string, currmove, multipv 2, ...)."""
    t = line.split()
    if len(t) < 2 or t[0] != "info" or t[1] == "string":
        return None
    depth, multipv, score, bound, pv = 0, 1, None, "", []
    i = 1
    try:
        while i < len(t):
            key = t[i]
            if key == "string":
                break
            if key == "depth":
                depth, i = int(t[i + 1]), i + 2
            elif key == "multipv":
                multipv, i = int(t[i + 1]), i + 2
            elif key == "score":
                kind, number = t[i + 1], int(t[i + 2])
                if kind not in ("cp", "mate"):
                    return None
                score = Score(cp=number) if kind == "cp" else Score(mate=number)
                i += 3
                while i < len(t) and t[i] in ("lowerbound", "upperbound"):
                    bound, i = t[i], i + 1
            elif key == "pv":
                i += 1
                while i < len(t) and UCI_MOVE.match(t[i]):
                    pv.append(t[i])
                    i += 1
            else:
                i += 1
    except (IndexError, ValueError):
        return None
    if score is None or multipv != 1:
        return None
    return Info(depth, score, bound, pv)


class Engine:
    """One engine program. start() it, analyse() positions, close() it (also as a with block). kill() may be called
    from another thread: the engine ends at once and a waiting analyse() raises EngineError."""

    def __init__(self, path: str | None = None, threads: int | None = None, hash_mb: int | None = HASH_MB, *,
                 start_timeout: float = START_TIMEOUT, ready_timeout: float = READY_TIMEOUT,
                 ping_every: float = PING_EVERY, ping_timeout: float = PING_TIMEOUT,
                 stop_timeout: float = STOP_TIMEOUT, quit_timeout: float = QUIT_TIMEOUT):
        self.path = os.path.abspath(path or DEFAULT_PATH)
        self.threads = default_threads() if threads is None else threads
        self.hash_mb = hash_mb
        self.start_timeout, self.ready_timeout = start_timeout, ready_timeout
        self.ping_every, self.ping_timeout = ping_every, ping_timeout
        self.stop_timeout, self.quit_timeout = stop_timeout, quit_timeout
        self.name = ""                  # from "id name"
        self.proc: subprocess.Popen | None = None
        self._lines: queue.Queue = queue.Queue()
        self._reader: threading.Thread | None = None
        self._eof = False
        self._killed = False            # kill() was called: a closed pipe is no surprise

    def __enter__(self) -> "Engine":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.close()

    def command(self) -> list:
        return [sys.executable, self.path] if self.path.lower().endswith(".py") else [self.path]

    # ---- start and end ------------------------------------------------------------------------------------
    def start(self, waiting=None, stop=None) -> "Engine":
        """Start the program and check that it speaks UCI. A program that is slow to load (a busy disk) is waited for
        up to start_timeout s: waiting(seconds) is called after SLOW_START s without its answer and again every
        SLOW_START s. stop (anything with is_set()) set meanwhile ends the program and raises EngineError. A program
        that dies, or does not answer within start_timeout, raises EngineError as before."""
        if self.proc is not None:
            return self
        if self._killed:
            raise EngineError("Schackmotorn stoppades.")
        if not os.path.isfile(self.path):
            raise EngineError(f"Hittar ingen schackmotor i {self.path}.")
        flags = 0
        if sys.platform == "win32":
            flags = (subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
                     | subprocess.BELOW_NORMAL_PRIORITY_CLASS)
        try:
            self.proc = subprocess.Popen(self.command(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace",
                                         bufsize=1, cwd=os.path.dirname(self.path), creationflags=flags)
        except OSError as exc:
            raise EngineError(f"Schackmotorn kunde inte startas. {exc.strerror or exc}") from exc
        self._reader = threading.Thread(target=self._read, args=(self.proc.stdout, self._lines), daemon=True,
                                        name="engine-reader")
        self._reader.start()
        try:
            self._send("uci")
            for line in self._until("uciok", self.start_timeout, "uci", waiting=waiting, stop=stop):
                if line.startswith("id name "):
                    self.name = line[len("id name "):].strip()
            if self.threads:
                self._send(f"setoption name Threads value {int(self.threads)}")
            if self.hash_mb:
                self._send(f"setoption name Hash value {int(self.hash_mb)}")
            self.sync(self.ready_timeout)
        except BaseException:
            self.kill()
            self.close()
            raise
        return self

    def close(self) -> None:
        """quit, then kill if the program has not ended within quit_timeout. Safe to call more than once."""
        p = self.proc
        if p is None:
            return
        if p.poll() is None:
            try:
                p.stdin.write("quit\n")
                p.stdin.flush()
            except (OSError, ValueError):
                pass
            try:
                p.wait(self.quit_timeout)
            except subprocess.TimeoutExpired:
                self.kill()
        if self._reader is not None:
            self._reader.join(self.quit_timeout)
        for f in (p.stdin, p.stdout):
            try:
                f.close()
            except (OSError, ValueError):
                pass

    def kill(self) -> None:
        """End the program at once (any thread)."""
        self._killed = True
        p = self.proc
        if p is not None and p.poll() is None:
            try:
                p.kill()
            except OSError:
                pass
            try:
                p.wait(self.quit_timeout)
            except subprocess.TimeoutExpired:
                pass

    @property
    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    # ---- talking ------------------------------------------------------------------------------------------
    @staticmethod
    def _read(pipe, lines: queue.Queue) -> None:
        try:
            for line in pipe:
                lines.put(line.rstrip("\r\n"))
        except (OSError, ValueError):
            pass
        finally:
            lines.put(None)

    def _send(self, text: str) -> None:
        p = self.proc
        if p is None:
            raise EngineError("Schackmotorn är inte startad.")
        try:
            p.stdin.write(text + "\n")
            p.stdin.flush()
        except (OSError, ValueError) as exc:
            raise self._dead() from exc

    def _dead(self) -> EngineError:
        """The program's output ended or its input broke: its exit code, if it comes within a second."""
        code = None
        if self.proc is not None:
            try:
                code = self.proc.wait(1.0)
            except subprocess.TimeoutExpired:
                pass
        if self._killed:
            return EngineError("Schackmotorn stoppades.")
        self.kill()
        if code is None:
            return EngineError("Schackmotorn slutade svara.")
        return EngineError(f"Schackmotorn stängdes oväntat. Felkod {code}.")

    def _line(self, timeout: float) -> str | None:
        """The next line, or None if none came within timeout. EngineError once the program's output has ended."""
        if self._eof:
            raise self._dead()
        try:
            line = self._lines.get(timeout=max(0.0, timeout))
        except queue.Empty:
            return None
        if line is None:
            self._eof = True
            raise self._dead()
        return line

    def _until(self, word: str, timeout: float, what: str, waiting=None, stop=None):
        """Every line up to and with the first that is `word` or starts with `word` and a space; EngineError (and the
        program killed) if it does not come within timeout s. With waiting or stop (start()), the wait is in steps of
        SLOW_START s at most: waiting(seconds) after each step without the word, and stop set ends it."""
        t0 = time.monotonic()
        end = t0 + timeout
        tell = t0 + SLOW_START
        while True:
            now = time.monotonic()
            left = end - now
            if left <= 0:
                self.kill()
                raise EngineError(f"Schackmotorn svarade inte på {what} inom {timeout:g} sekunder.")
            if stop is not None and stop.is_set():
                self.kill()
                raise EngineError("Schackmotorn stoppades.")
            if waiting is not None and now >= tell:
                tell = now + SLOW_START
                waiting(now - t0)
            step = left
            if stop is not None:
                step = min(step, POLL * 4)
            if waiting is not None:
                step = min(step, max(tell - now, 0.01))
            line = self._line(step)
            if line is None:
                continue
            yield line
            if line == word or line.startswith(word + " "):
                return

    def sync(self, timeout: float | None = None) -> None:
        self._send("isready")
        for _ in self._until("readyok", self.ready_timeout if timeout is None else timeout, "isready"):
            pass

    def new_game(self) -> None:
        """ucinewgame: a new game clears the hash (it is kept between the positions of one game)."""
        self._send("ucinewgame")
        self.sync()

    def analyse(self, position, depth: int | None = None, stop_event=None, moves=(), *,
                movetime_ms: int | None = None) -> Result:
        """Search a position (a movegen.Board or a FEN), after `moves` (UCI) played from it. The score is from the
        side to move after the moves. With movetime_ms the search is by time ("go movetime N"); otherwise it is by
        depth ("go depth N", the default DEPTH when depth is None too). stop_event (anything with is_set())
        set during the search sends stop: the result then has stopped True. No line for ping_every s sends isready; no
        readyok within ping_timeout, or no bestmove within stop_timeout after stop, kills the engine and raises
        EngineError."""
        fen = position.fen() if hasattr(position, "fen") else " ".join(str(position).split())
        self._send(f"position fen {fen}" + (" moves " + " ".join(moves) if moves else ""))
        if movetime_ms is not None:
            self._send(f"go movetime {int(movetime_ms)}")
        else:
            self._send(f"go depth {int(depth if depth is not None else DEPTH)}")
        exact = bound = None
        stopped_at = pinged_at = None
        heard = time.monotonic()
        while True:
            now = time.monotonic()
            if stopped_at is None and stop_event is not None and stop_event.is_set():
                self._send("stop")
                stopped_at = now
            if stopped_at is not None and now - stopped_at > self.stop_timeout:
                self.kill()
                raise EngineError("Schackmotorn stannade inte när den skulle.")
            if pinged_at is not None and now - pinged_at > self.ping_timeout:
                self.kill()
                raise EngineError("Schackmotorn svarar inte.")
            if pinged_at is None and now - heard > self.ping_every:
                self._send("isready")
                pinged_at = now
            line = self._line(POLL)
            if line is None:
                continue
            heard = time.monotonic()
            if line == "readyok":
                pinged_at = None
            elif line.startswith("info"):
                info = parse_info(line)
                if info is not None:
                    if info.bound:
                        bound = info
                    else:
                        exact = info
            elif line.startswith("bestmove"):
                if pinged_at is not None:  # the readyok of the last ping is still to come: not for the next sync
                    for _ in self._until("readyok", self.ping_timeout, "isready"):
                        pass
                return self._result(line, exact or bound, stopped_at is not None)

    @staticmethod
    def _result(line: str, info: Info | None, stopped: bool) -> Result:
        words = line.split()
        best = words[1] if len(words) > 1 and UCI_MOVE.match(words[1]) else None
        if info is None:
            if stopped:
                return Result(None, best, [best] if best else [], 0, True)
            raise EngineError("Schackmotorn gav ingen värdering.")
        pv = list(info.pv)
        if best is not None and (not pv or pv[0] != best):
            pv = [best]
        return Result(info.score, best, pv, info.depth, stopped)


def load_settings(path: str | None = CONFIG) -> dict:
    """{"path", "threads", "hash_mb", "depth"}: the defaults, with engine.json over them when it exists."""
    s = {"path": DEFAULT_PATH, "threads": default_threads(), "hash_mb": HASH_MB, "depth": DEPTH}
    if not path or not os.path.isfile(path):
        return s
    name = os.path.basename(path)
    try:
        with open(path, encoding="utf-8-sig") as f:
            data = json.load(f)
    except (OSError, ValueError) as exc:
        raise EngineError(f"Filen {name} kunde inte läsas. {exc}") from exc
    if not isinstance(data, dict):
        raise EngineError(f"Filen {name} ska innehålla ett JSON-objekt.")
    if data.get("path"):
        s["path"] = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(path)), str(data["path"])))
    for key in ("threads", "hash_mb", "depth"):
        if data.get(key) is None:
            continue
        try:
            v = int(data[key])
        except (TypeError, ValueError):
            v = 0
        if v < 1 or isinstance(data[key], bool):
            raise EngineError(f"{key} i {name} ska vara ett heltal från 1 och uppåt.")
        s[key] = v
    return s
