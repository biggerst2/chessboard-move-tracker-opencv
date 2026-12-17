"""Frame sources yielding BGR uint8 frames: an image folder, a screen region, a camera."""
from __future__ import annotations

import glob
import os
import time

import cv2
import numpy as np


class FolderSource:
    """Images in a folder sorted by file name; yields (frame, name)."""

    def __init__(self, path: str, patterns=("*.png", "*.jpg", "*.jpeg")):
        files = set()
        for p in patterns:
            files.update(glob.glob(os.path.join(path, p)))
        self.files = sorted(files, key=lambda f: os.path.basename(f))

    def __iter__(self):
        for f in self.files:
            img = cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_COLOR)
            if img is not None:
                yield img, os.path.basename(f)

    def close(self):
        pass


class _Paced:
    def __init__(self, fps: float):
        self.period = 1.0 / max(fps, 0.1)
        self.next = time.monotonic()

    def wait(self):
        now = time.monotonic()
        if self.next > now:
            time.sleep(self.next - now)
        self.next = max(self.next + self.period, time.monotonic())


class ScreenSource:
    """A screen region (x, y, w, h) or the whole screen, grabbed with PIL.ImageGrab at about fps frames/s."""

    def __init__(self, region=None, fps: float = 10):
        self.bbox = None if region is None else (region[0], region[1], region[0] + region[2], region[1] + region[3])
        self.pace = _Paced(fps)

    def grab(self) -> np.ndarray:
        from PIL import ImageGrab
        rgb = np.asarray(ImageGrab.grab(bbox=self.bbox).convert("RGB"))
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    def __iter__(self):
        while True:
            self.pace.wait()
            yield self.grab()

    def close(self):
        pass


class CameraSource:
    """A camera through cv2.VideoCapture."""

    def __init__(self, index: int = 0, fps: float = 10):
        self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            raise RuntimeError(f"camera {index} could not be opened")
        self.pace = _Paced(fps)

    def grab(self) -> np.ndarray:
        ok, frame = self.cap.read()
        if not ok:
            raise RuntimeError("camera read failed")
        return frame

    def __iter__(self):
        while True:
            self.pace.wait()
            ok, frame = self.cap.read()
            if not ok:
                return
            yield frame

    def close(self):
        self.cap.release()
