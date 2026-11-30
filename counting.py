from collections import Counter, defaultdict
import cv2

GREEN, RED = (80, 200, 80), (60, 60, 230)
FONT = cv2.FONT_HERSHEY_SIMPLEX


class BottleCounter:
    def __init__(self, names, min_frames=5):
        self.names = names
        self.bad_ids = {i for i, n in names.items() if "deform" in n.lower()}
        self.min_frames = min_frames
        self.votes = defaultdict(list)
        self.confs = defaultdict(list)
        self.first_cls = {}

    def update(self, tid, cls, conf):
        self.votes[tid].append(cls)
        self.confs[tid].append(conf)
        self.first_cls.setdefault(tid, cls)

    def label_of(self, tid):
        return Counter(self.votes[tid]).most_common(1)[0][0]

    def counts(self):
        """ majority vote + minimum frames."""
        good = bad = 0
        for tid, v in self.votes.items():
            if len(v) < self.min_frames:
                continue
            if self.label_of(tid) in self.bad_ids:
                bad += 1
            else:
                good += 1
        return good, bad

    def naive_counts(self):
        """Original approach: first-frame class, no filtering."""
        bad = sum(1 for c in self.first_cls.values() if c in self.bad_ids)
        return len(self.first_cls) - bad, bad

    def rows(self):
        out = []
        for tid, v in self.votes.items():
            if len(v) < self.min_frames:
                continue
            out.append({"track_id": tid,
                        "class": self.names[self.label_of(tid)],
                        "frames_seen": len(v),
                        "mean_conf": round(sum(self.confs[tid]) / len(v), 3)})
        return out


def annotate(result, counter):
    frame = result.orig_img.copy()
    b = result.boxes
    if b is None or len(b) == 0:
        return frame
    xyxy = b.xyxy.cpu().numpy().astype(int)
    cls = b.cls.cpu().numpy().astype(int)
    conf = b.conf.cpu().numpy()
    ids = (b.id.cpu().numpy().astype(int) if b.id is not None
           else [None] * len(xyxy))
    for (x1, y1, x2, y2), c, p, tid in zip(xyxy, cls, conf, ids):
        c = int(c)
        if tid is not None:
            counter.update(int(tid), c, float(p))
            c = counter.label_of(int(tid))      # stable, voted label
        color = RED if c in counter.bad_ids else GREEN
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
        text = f"{counter.names[c]} #{tid} {p:.2f}"
        (tw, th), _ = cv2.getTextSize(text, FONT, 0.6, 2)
        cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw + 8, y1), color, -1)
        cv2.putText(frame, text, (x1 + 4, y1 - 6), FONT, 0.6,
                    (255, 255, 255), 2, cv2.LINE_AA)
    return frame


def draw_dashboard(frame, good, bad):
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 70), (25, 25, 25), -1)
    frame = cv2.addWeighted(overlay, 0.75, frame, 0.25, 0)
    s = max(0.7, w / 1600)
    cv2.putText(frame, f"GOOD: {good}", (20, 46), FONT, s, GREEN, 2, cv2.LINE_AA)
    cv2.putText(frame, f"DEFORMED: {bad}", (int(w * 0.33), 46), FONT, s, RED, 2, cv2.LINE_AA)
    cv2.putText(frame, f"TOTAL: {good + bad}", (int(w * 0.66), 46), FONT, s,
                (255, 255, 255), 2, cv2.LINE_AA)
    return frame
