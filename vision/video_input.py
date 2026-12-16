"""File-input layouts and timestamp sampling. No game or AT assumptions."""
import math
import cv2


class Cadence:
    def __init__(self, start, hz):
        if not math.isfinite(start) or not math.isfinite(hz) or start<0 or hz<=0:
            raise ValueError('nonnegative start and positive sample rate required')
        self.start=start
        self.hz=hz
        self.due=start
        # MKV's integer-millisecond PTS may have rounded down.
        self.eps=min(.00075,.20/hz)

    def take(self,t):
        if t+self.eps < self.due:return False
        self.due=self.start+(math.floor((t-self.start+self.eps)*self.hz)+1)/self.hz
        return True


def screens(frame):
    h, w = frame.shape[:2]
    if w*384 == h*256:
        image = cv2.resize(frame, (256,384), interpolation=cv2.INTER_AREA)
        return image[:192], image[192:]
    if w*9 == h*16:
        frame = frame[:round(w*3/8)]
    elif w*3 != h*8:
        raise ValueError("expected side-by-side, 16:9 stream or stacked DS screens")
    image = cv2.resize(frame, (512,192), interpolation=cv2.INTER_AREA)
    return image[:, :256], image[:, 256:]


def frames(path, start, seconds, sample):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened() or start < 0 or sample <= 0 or seconds <= 0:
        raise ValueError("check video, start, duration and sample rate")
    try:
        if start and not cap.set(cv2.CAP_PROP_POS_MSEC, start*1000):
            raise ValueError('cannot seek')
        last = -1
        cadence=Cadence(start,sample)
        while cap.grab():
            t = cap.get(cv2.CAP_PROP_POS_MSEC)/1000
            if not math.isfinite(t) or t <= last:
                raise ValueError('missing/nonmonotone PTS; remux input with real timestamps')
            last = t
            if t >= start + seconds:
                break
            if not cadence.take(t):
                continue
            ok, frame = cap.retrieve()
            if not ok:
                raise ValueError('decode failure')
            yield t, *screens(frame)
    finally:
        cap.release()

