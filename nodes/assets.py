"""Pinned downloads, performed only when the selected mode requires a missing file."""
import hashlib
import json
import os
import tempfile
import urllib.request
from functools import lru_cache
from pathlib import Path

LP = json.loads(Path(__file__).with_name("weights.json").read_text())
BIS = "2218b6183c26ca5c83303232d682a536c670c13ea9695f716c777d1f244eefe9"
FF = "https://github.com/facefusion/facefusion-assets/releases/download/models-3.1.0/"
HF = "https://huggingface.co/"
MANIFEST = {
    "face_parsing/modnet.onnx": ("07c308cf0fc7e6e8b2065a12ed7fc07e1de8febb7dc7839d7b7f15dd66584df9", HF+"Xenova/modnet/resolve/fa2fa546052fba4c08921230a26cc69a333fca12/onnx/model.onnx"),
    "face_parsing/hair_segmenter.tflite": ("2628cf3ce5f695f604cbea2841e00befcaa3624bf80caf3664bef2656d59bf84", "https://storage.googleapis.com/mediapipe-models/image_segmenter/hair_segmenter/float32/1/hair_segmenter.tflite"),
    "face_parsing/bisenet_resnet_18.onnx": (BIS, FF+"bisenet_resnet_18.onnx"),
    "face_parsing/xseg_1.onnx": ("c4d1498b8a03b5fe2a3a5d2ef2a0402ab03bd51edaf5b2d8d5fb764702a97dd3", FF+"xseg_1.onnx"),
    "rvstudio/mesh.onnx": ("7d6e82dee82a1dca5fbddb282b3cc74571833a530de317fc22ae325c3358beeb", HF+"senty-au/face_landmarks_detector-ONNX/resolve/main/onnx/model.onnx"),
    **{k:(v, HF+"KlingTeam/LivePortrait/resolve/main/"+k) for k,v in LP.items()}
}


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


@lru_cache(maxsize=24)
def verified(path, mtime, size, expected):
    if digest(path)!=expected:
        raise ValueError(f"RV Studio: unexpected SHA256 for {path}. Move it aside or check the model version.")
    return path


def ensure(root, key):
    expected, url = MANIFEST[key]
    path=root/key
    if path.is_file():
        st=path.stat()
        return verified(path,st.st_mtime_ns,st.st_size,expected)
    if os.getenv("RV_OFFLINE")=="1":
        raise FileNotFoundError(f"RV_OFFLINE=1. Install {url} at {path}")
    path.parent.mkdir(parents=True,exist_ok=True)
    print("[RV] Downloading",url,"to",path,flush=True)
    temp=None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
            temp=Path(f.name)
            with urllib.request.urlopen(url,timeout=90) as stream:
                for block in iter(lambda:stream.read(1024*1024),b""):
                    f.write(block)
        if digest(temp)!=expected:
            raise ValueError("SHA256 mismatch")
        if not path.exists():
            temp.replace(path)
        else:
            return verified(path,path.stat().st_mtime_ns,path.stat().st_size,expected)
    except Exception as exc:
        raise RuntimeError(f"RV Studio download failed. Install {url} at {path}. {exc}") from exc
    finally:
        if temp is not None: temp.unlink(missing_ok=True)
    return path


def bisenet(root):
    if os.getenv("RV_PARSER"):
        return Path(os.environ["RV_PARSER"]).resolve(strict=True)
    for name in ("bisenet_resnet_18.onnx","bisenet_resnet18.onnx","resnet18.onnx"):
        path=root/"face_parsing"/name
        if path.is_file():return path
    return ensure(root,"face_parsing/bisenet_resnet_18.onnx")


if __name__=="__main__":
    import sys
    root=Path(__file__).resolve().parents[3]/"models"
    print("Models:",root)
    for key in MANIFEST:
        if key in LP and "--liveportrait" not in sys.argv:continue
        if key.endswith("bisenet_resnet_18.onnx"):print(bisenet(root))
        else: print(ensure(root,key))
