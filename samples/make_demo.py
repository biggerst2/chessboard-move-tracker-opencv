"""Make samples/demo.png: a synthetic camera frame next to the warped board, last tracked move marked."""
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from chess_tracker.movegen import replay_san  # noqa: E402
from chess_tracker.synth import OPERA_SAN, FrameMaker, game_frames  # noqa: E402
from chess_tracker.tracker import MoveTracker, TrackerConfig  # noqa: E402


def cell_quad(tracker, sq, size):
    row, col = divmod(int(tracker.orientation.cell_of_sq[sq]), 8)
    c = size / 8
    return np.float32([[col * c, row * c], [(col + 1) * c, row * c], [(col + 1) * c, (row + 1) * c],
                       [col * c, (row + 1) * c]])


def main(out=os.path.join(HERE, "demo.png")):
    moves = replay_san(OPERA_SAN)
    maker = FrameMaker("camera", 1)
    tracker = MoveTracker(maker.corners, TrackerConfig(stable_frames=3, near_edge="bottom"))
    last_event, frame = None, None
    for frame, _ in game_frames(moves, "camera", 1, maker=maker):
        for e in tracker.update(frame):
            if e.kind == "move":
                last_event = e
    size = 360
    dst = np.float32([[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]])
    H = cv2.getPerspectiveTransform(np.float32(maker.corners), dst)
    board = cv2.warpPerspective(frame, H, (size, size))
    view = frame.copy()
    cv2.polylines(view, [np.int32(maker.corners)], True, (0, 200, 255), 1, cv2.LINE_AA)
    m = tracker.moves[-1]
    for sq, col in ((m.from_sq, (255, 160, 0)), (m.to_sq, (0, 0, 255))):
        q = cell_quad(tracker, sq, size)
        cv2.polylines(board, [np.int32(q)], True, col, 3, cv2.LINE_AA)
        back = cv2.perspectiveTransform(q[None], np.linalg.inv(H))[0]
        cv2.polylines(view, [np.int32(back)], True, col, 2, cv2.LINE_AA)
    a, b = (cell_quad(tracker, s, size).mean(axis=0) for s in (m.from_sq, m.to_sq))
    cv2.arrowedLine(board, tuple(int(v) for v in a), tuple(int(v) for v in b), (0, 0, 255), 3, cv2.LINE_AA,
                    tipLength=0.08)
    text = f"last tracked move: ply {last_event.ply}, {last_event.san} ({last_event.uci})"
    canvas = np.hstack([view, np.full((360, 8, 3), 255, np.uint8), board])
    strip = np.full((30, canvas.shape[1], 3), 255, np.uint8)
    cv2.putText(strip, "synthetic camera frame", (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (60, 60, 60), 1, cv2.LINE_AA)
    cv2.putText(strip, text, (view.shape[1] + 16, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 200), 1, cv2.LINE_AA)
    canvas = np.vstack([canvas, strip])
    from PIL import Image
    img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)).quantize(colors=128, method=Image.MEDIANCUT)
    img.save(out, optimize=True)
    print(out, os.path.getsize(out), "bytes;", text)


if __name__ == "__main__":
    main()
