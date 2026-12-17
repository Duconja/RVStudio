"""LivePortrait expression transfer using the original modules (MIT, lp/LICENSE)."""

import threading
from functools import lru_cache
from .accelerator import Transfers
import numpy as np
import torch
from .assets import ensure, LP
from .lp.appearance_feature_extractor import AppearanceFeatureExtractor
from .lp.motion_extractor import MotionExtractor
from .lp.warping_network import WarpingNetwork
from .lp.spade_generator import SPADEDecoder
from .lp.stitching_retargeting_network import StitchingRetargetingNetwork
from .lp.camera import get_rotation_matrix, headpose_pred_to_degree


class Portrait:
    def __init__(self, root):
        self.transfer = Transfers()
        self.lock = threading.Lock()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        weights = {k.split("/")[-1].split(".")[0]: ensure(root, k) for k in LP}

        def load(name, model):
            params = torch.load(weights[name], map_location="cpu", weights_only=True)
            if name == "stitching_retargeting_module":
                params = params["retarget_shoulder"]
            model.load_state_dict(
                {k.removeprefix("module."): v for k, v in params.items()}, strict=True
            )
            return model.eval().requires_grad_(False).to(self.device)

        self.f = load(
            "appearance_feature_extractor",
            AppearanceFeatureExtractor(3, 64, 2, 512, 32, 16, 6),
        )
        self.m = load("motion_extractor", MotionExtractor(num_kp=21))
        self.w = load(
            "warping_module",
            WarpingNetwork(
                21,
                64,
                512,
                2,
                32,
                True,
                dict(
                    block_expansion=32,
                    max_features=1024,
                    num_blocks=5,
                    reshape_depth=16,
                    compress=4,
                ),
            ),
        )
        self.g = load(
            "spade_generator",
            SPADEDecoder(
                upscale=2, max_features=512, block_expansion=64, num_down_blocks=2
            ),
        )
        self.s = load(
            "stitching_retargeting_module",
            StitchingRetargetingNetwork(126, [128, 128, 64], 65),
        )
        print(
            "[RV] LivePortrait",
            self.device,
            "FP16 autocast" if self.device.type == "cuda" else "FP32",
        )

    def __call__(self, original, swapped, strength):
        return self.generate([original], [swapped], strength)[0]

    def batch(self, originals, swaps, strength, runner):
        def run(pairs):
            a, b = zip(*pairs)
            return self.generate(a, b, strength)

        return runner.map("portrait", list(zip(originals, swaps)), run)

    @torch.inference_mode()
    def generate(self, originals, swaps, strength):
        n = len(swaps)
        with (
            self.lock,
            torch.autocast(
                "cuda", dtype=torch.float16, enabled=self.device.type == "cuda"
            ),
        ):
            images = np.stack([*swaps, *originals])[:, :, :, ::-1]
            pair = (
                self.transfer.upload(images, self.device).float().permute(0, 3, 1, 2)
                / 255.0
            )
            info = {k: v.float() for k, v in self.m(pair).items()}
            angles = [
                headpose_pred_to_degree(info[k][:n]) for k in ("pitch", "yaw", "roll")
            ]
            rotation = get_rotation_matrix(*angles)
            base = info["kp"][:n].reshape(n, 21, 3) @ rotation
            scale = info["scale"][:n].reshape(n, 1, 1)
            translation = info["t"][:n].reshape(n, 1, 3).clone()
            translation[..., 2] = 0
            exp = info["exp"].reshape(2 * n, 21, 3)
            source = exp[:n]
            target = source.clone()
            idx = [1, 2, 6, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]
            target[:, idx] = exp[n:, idx]
            target[:, 3:5, 1] = exp[n:, 3:5, 1]
            target[:, [5, 8], 2] = exp[n:, [5, 8], 2]
            target[:, 9, 1:] = exp[n:, 9, 1:]
            xs = scale * (base + source) + translation
            xd = scale * (base + torch.lerp(source, target, strength)) + translation
            correction = self.s(
                torch.cat([xs.flatten(1), xd.flatten(1)], dim=1)
            ).float()
            xd += correction[:, :63].reshape(n, 21, 3)
            xd[..., :2] += correction[:, 63:].reshape(n, 1, 2)
            feature = self.f(pair[:n])
            warped = self.w(feature, xd, xs)["out"]
            rgb = self.g(warped).float()
            small = torch.nn.functional.avg_pool2d(rgb, 2)
            # Defer scalar read until the existing download barrier.
            valid = torch.isfinite(small).all()
            result = self.transfer.download(
                small.mul_(255).clamp_(0, 255).byte().flip(1).permute(0, 2, 3, 1)
            )
            if not valid:
                raise RuntimeError("LivePortrait generated non-finite values.")
            return result


@lru_cache(maxsize=1)
def cached(root, device, version, compile_model):
    model = Portrait(root)
    if compile_model and model.device.type == "cuda" and hasattr(torch, "compile"):
        model.g = torch.compile(model.g)
        model.w = torch.compile(model.w)
    return model


def get_portrait(root, compile_model=False):
    device = torch.cuda.current_device() if torch.cuda.is_available() else "cpu"
    version = tuple(ensure(root, k).stat().st_mtime_ns for k in LP)
    if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] < 1024**3:
        cached.cache_clear()
        torch.cuda.empty_cache()
    return cached(root, device, version, compile_model)
