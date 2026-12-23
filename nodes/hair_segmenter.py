"""MediaPipe Hair Segmenter for still images, with an empty temporal input."""

from functools import lru_cache
from threading import Lock

import cv2
import numpy as np

from .assets import ensure


class HairSegmenter:
    def __init__(self, path):
        from ai_edge_litert.interpreter import Interpreter

        self.lock = Lock()
        self.model = Interpreter(model_path=str(path), num_threads=2)
        self.model.allocate_tensors()
        self.input = self.model.get_input_details()[0]["index"]
        self.output = self.model.get_output_details()[0]["index"]

    def predict(self, crop):
        data = np.zeros((1, 512, 512, 4), np.float32)
        data[0, :, :, :3] = crop[:, :, ::-1] / np.float32(255)
        with self.lock:
            self.model.set_tensor(self.input, data)
            self.model.invoke()
            logits = self.model.get_tensor(self.output)[0]
        return 1 / (1 + np.exp(np.clip(logits[..., 0] - logits[..., 1], -40, 40)))


@lru_cache(maxsize=1)
def _load(path, mtime):
    return HairSegmenter(path)


def load(root):
    try:
        path = ensure(root, "face_parsing/hair_segmenter.tflite")
        model = _load(path, path.stat().st_mtime_ns)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        print(
            f"[RV] Hair Segmenter unavailable ({exc}). Using BiSeNet. Check ai-edge-litert and hair_segmenter.tflite."
        )
        return None
    print("[RV] MediaPipe Hair Segmenter + BiSeNet face protection")
    return model


def extend(model, frame, head):
    # Cover the shoulders, including loose ends well below the original face ROI.
    h, w = frame.shape[:2]
    d = head.distance
    anchor = head.center + [head.roi[1].start, head.roi[0].start]
    side = min(round(10 * d), max(h, w))
    left, top = np.clip(
        np.rint(anchor - [side / 2, side * 0.29]),
        0,
        [max(0, w - side), max(0, h - side)],
    ).astype(int)
    right, bottom = min(left + side, w), min(top + side, h)
    # Include all of the original face guard, even for a clipped forehead.
    left, top = min(left, head.roi[1].start), min(top, head.roi[0].start)
    right, bottom = max(right, head.roi[1].stop), max(bottom, head.roi[0].stop)
    roi = np.s_[top:bottom, left:right]
    size = (right - left, bottom - top)
    factor = 512 / max(size)
    mat = np.float32([[factor, 0, 0], [0, factor, 0]])
    crop = cv2.warpAffine(frame[roi], mat, (512, 512), borderMode=cv2.BORDER_REPLICATE)
    prob = model.predict(crop)
    prob[round(size[1] * factor) :, :] = 0
    prob[:, round(size[0] * factor) :] = 0
    inner = np.s_[
        head.roi[0].start - top : head.roi[0].stop - top,
        head.roi[1].start - left : head.roi[1].stop - left,
    ]
    guard = np.zeros(size[::-1], np.float32)
    guard[inner] = head.protected
    seed = np.zeros_like(guard)
    seed[inner] = head.mask
    seeds = cv2.warpAffine(seed, mat, (512, 512)) > 0.45
    # Only accept components rooted in the selected person's hair.
    _, ids = cv2.connectedComponents((prob > 0.18).astype(np.uint8))
    count = np.bincount(ids[seeds], minlength=int(ids.max()) + 1)
    count[0] = 0
    selected = count[ids] > 12
    if np.count_nonzero(selected & seeds) < max(40, seeds.sum() * 0.28):
        return head
    matte = np.clip((prob - 0.18) / 0.67, 0, 1) * selected
    mask = cv2.warpAffine(
        matte, mat, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    )
    # Keep facial features protected. Allow confident hair predictions over clothing.
    yy = np.arange(size[1])[:, None] + top - anchor[1]
    guard[(yy > 1.45 * d) & (mask > 0.6)] = 0
    head.center = anchor - [left, top]
    head.roi = roi
    head.mask = mask
    head.protected = guard
    return head
