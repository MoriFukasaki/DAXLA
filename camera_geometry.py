"""Shared timestamp reader and exact render-motion interpolation; no encoder dependencies."""
import cv2
import numpy as np

class ClockReader:
    """Select the nearest source PTS for each 30 fps output timestamp."""
    def __init__(self, cap):
        self.cap = cap
        self.previous = self._next()
        if self.previous is None:
            raise RuntimeError('Source has no decodable first frame')
        self.following = self._next()

    def _next(self):
        ok, frame = self.cap.read()
        return (self.cap.get(cv2.CAP_PROP_POS_MSEC), frame) if ok else None

    def at(self, time_ms):
        while self.following is not None and self.following[0] <= time_ms:
            self.previous = self.following
            self.following = self._next()
        if self.following is not None and abs(self.following[0]-time_ms) < abs(self.previous[0]-time_ms):
            return self.following[1]
        return self.previous[1]


def stabilization(record,t):
    a,b,tx,ty=[np.interp(t,record['times'],record['motion'][:,k]) for k in range(4)];return np.array([[a,-b,tx],[b,a,ty],[0,0,1.]])


