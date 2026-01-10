import numpy as np
from collections import deque


def iou(bb_test, bb_gt):
    xx1 = np.maximum(bb_test[0], bb_gt[0])
    yy1 = np.maximum(bb_test[1], bb_gt[1])
    xx2 = np.minimum(bb_test[2], bb_gt[2])
    yy2 = np.minimum(bb_test[3], bb_gt[3])
    w = np.maximum(0., xx2 - xx1)
    h = np.maximum(0., yy2 - yy1)
    wh = w * h
    o = wh / ((bb_test[2] - bb_test[0]) * (bb_test[3] - bb_test[1])
              + (bb_gt[2] - bb_gt[0]) * (bb_gt[3] - bb_gt[1]) - wh)
    return o


class KalmanBoxTracker:
    count = 0

    def __init__(self, bbox):
        self.id = KalmanBoxTracker.count
        KalmanBoxTracker.count += 1
        self.bbox = bbox
        self.hits = 1
        self.no_losses = 0

    def update(self, bbox):
        self.bbox = bbox
        self.hits += 1
        self.no_losses = 0

    def predict(self):
        self.no_losses += 1
        return self.bbox


class Sort:
    def __init__(self, max_age=5, min_hits=1, iou_threshold=0.3):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.trackers = []

    def update(self, dets):
        if len(self.trackers) == 0:
            for d in dets:
                self.trackers.append(KalmanBoxTracker(d))
        else:
            assigned = set()

            for t in self.trackers:
                best_iou = 0
                best_d = None

                for d in range(len(dets)):
                    if d in assigned:
                        continue
                    iou_score = iou(t.bbox, dets[d])
                    if iou_score > best_iou:
                        best_iou = iou_score
                        best_d = d

                if best_iou >= self.iou_threshold:
                    t.update(dets[best_d])
                    assigned.add(best_d)
                else:
                    t.predict()

            for d in range(len(dets)):
                if d not in assigned:
                    self.trackers.append(KalmanBoxTracker(dets[d]))

        alive = []
        for t in self.trackers:
            if t.no_losses <= self.max_age:
                alive.append(t)

        self.trackers = alive

        results = []
        for t in self.trackers:
            x1, y1, x2, y2 = t.bbox
            results.append([x1, y1, x2, y2, t.id])

        return np.array(results)
