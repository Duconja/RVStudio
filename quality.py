import cv2
import numpy as np
from .expressions import Network


def boost(swapper, img, face, source, points, size):
    if not hasattr(swapper, "emap") or swapper.input_size[0] != 128:
        raise ValueError("Pixel Boost requires ReActor INSwapper 128.")
    factor = size // 128
    matrix, _ = cv2.estimateAffinePartial2D(np.float32(face.kps), points * factor)
    if matrix is None:
        return img
    crop = cv2.warpAffine(img, matrix, (size, size))
    dst = np.empty_like(crop)
    vec = source.normed_embedding.reshape(1, -1) @ swapper.emap
    vec = (vec / max(np.linalg.norm(vec), 1e-9)).astype(np.float32)
    for y in range(factor):
        for x in range(factor):
            blob = cv2.dnn.blobFromImage(
                crop[y::factor, x::factor], 1.0 / 255, (128, 128), swapRB=True
            )
            pred = swapper.session.run(
                swapper.output_names,
                {swapper.input_names[0]: blob, swapper.input_names[1]: vec},
            )[0]
            dst[y::factor, x::factor] = np.clip(
                pred[0].transpose(1, 2, 0)[:, :, ::-1] * 255, 0, 255
            )
    return cv2.warpAffine(
        dst,
        cv2.invertAffineTransform(matrix),
        (img.shape[1], img.shape[0]),
        dst=img,
        borderMode=cv2.BORDER_TRANSPARENT,
    )


class Restore:
    def __init__(self, root, choice):
        name = choice.lower().replace(" ", "")
        self.auto = name == "adaptive"
        self.net = None
        if name == "off":
            return
        files = [
            f
            for d in ("facerestore_models", "face_restore", "rvstudio")
            for f in (root / d).glob("*.onnx")
        ]
        choices = ["gfpgan", "gpen512", "codeformer"] if self.auto else [name]
        for option in choices:
            for f in files:
                stem = (
                    f.stem.lower().replace("_", "").replace("-", "").replace("bfr", "")
                )
                if option in stem:
                    self.net = Network(f)
                    return
        if not self.auto:
            raise FileNotFoundError(
                f"Install {choice} ONNX in models/facerestore_models"
            )
        print("[RV] Adaptive uses local detail enhancement. No compatible ONNX found.")

    def __call__(self, frame, kps, strength):
        if not strength:
            return frame
        span = np.linalg.norm(kps[1] - kps[0])
        if self.auto and span < 36:
            return frame
        side = self.net.inp.shape[-1] if self.net else 512
        side = side if isinstance(side, int) else 512
        points = np.float32(
            [
                [192.98, 239.95],
                [318.9, 240.19],
                [256.63, 314.02],
                [201.26, 371.41],
                [313.09, 371.15],
            ]
        ) * (side / 512)
        m, _ = cv2.estimateAffinePartial2D(np.float32(kps), points)
        if m is None:
            return frame
        crop = cv2.warpAffine(frame, m, (side, side))
        if (
            self.auto
            and cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_32F).var()
            > 180
        ):
            return frame
        if self.net:
            model = self.net.model
            blob = cv2.dnn.blobFromImage(
                crop, 1 / 127.5, (side, side), (127.5,) * 3, swapRB=True
            )
            args = {self.net.inp.name: blob}
            for i in model.get_inputs()[1:]:
                args[i.name] = np.full(
                    [n if isinstance(n, int) else 1 for n in i.shape],
                    0.65,
                    np.float64 if "double" in i.type else np.float32,
                )
            x = model.run(self.net.outputs, args)[0][0].transpose(1, 2, 0)[:, :, ::-1]
            result = np.clip((x + 1) * 127.5, 0, 255).astype(np.uint8)
        else:
            result = cv2.addWeighted(
                crop, 1.5, cv2.GaussianBlur(crop, (0, 0), 1.6), -0.5, 0
            )
        mixed = cv2.addWeighted(crop, 1 - strength, result, strength, 0)
        return cv2.warpAffine(
            mixed,
            cv2.invertAffineTransform(m),
            (frame.shape[1], frame.shape[0]),
            dst=frame.copy(),
            borderMode=cv2.BORDER_TRANSPARENT,
        )


def finish(source, result, alpha, config):
    color = float(config.get("color", 0))
    texture = float(config.get("texture", 0))
    if not color and not texture:
        return result
    original = source.astype(np.float32)
    if color:
        small = cv2.resize(alpha, (128, 128)) > 0.7
        if small.sum() > 40:
            a = cv2.resize(original, (128, 128))[small]
            b = cv2.resize(result, (128, 128))[small]
            gain = np.clip(a.std(0) / (b.std(0) + 0.001), 0.8, 1.2)
            result += color * ((result - b.mean(0)) * gain + a.mean(0) - result).clip(
                -35, 35
            )
    if texture:
        fine = original - cv2.GaussianBlur(original, (0, 0), 1.35)
        result += texture * fine.clip(-12, 12)
    return result
