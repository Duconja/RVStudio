import os
from functools import lru_cache
import cv2
import numpy as np
from .assets import bisenet, ensure, BIS, digest


@lru_cache(maxsize=6)
def session(path,mtime,cuda):
    import onnxruntime as ort
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=2
    opts.inter_op_num_threads=1
    providers=["CPUExecutionProvider"]
    if cuda and "CUDAExecutionProvider" in ort.get_available_providers():
        providers.insert(0,"CUDAExecutionProvider")
    try:
        model=ort.InferenceSession(str(path),sess_options=opts,providers=providers)
    except Exception:
        if len(providers)==1:raise
        model=ort.InferenceSession(str(path),sess_options=opts,providers=["CPUExecutionProvider"])
    return model


class Network:
    def __init__(self,path,cuda=True):
        self.model=session(path,path.stat().st_mtime_ns,cuda and os.getenv("RV_MASK_CPU")!="1")
        self.inp=self.model.get_inputs()[0]
        print("[RV]",path.name,self.model.get_providers()[0])

    def run(self,x):
        return self.model.run(None,{self.inp.name:np.ascontiguousarray(x,dtype=np.float32)})


def blur(x,sigma):
    return cv2.GaussianBlur(x,(0,0),sigma)


class Masks:
    def __init__(self, root, hybrid, opt):
        self.opt = opt
        path = bisenet(root)
        self.version = digest(path)
        self.net = Network(path)
        self.xseg = (
            Network(ensure(root, "face_parsing/xseg_1.onnx")) if hybrid else None
        )
        layout = os.getenv("RV_LABELS", "standard").lower()
        if layout not in ("standard", "legacy"):
            raise ValueError("RV_LABELS must be standard or legacy")
        if self.version == BIS:
            layout = "standard"
        else:
            print("[RV] Unverified BiSeNet layout. Check the label map in README.")
        print("[RV] BiSeNet labels:", layout)
        self.standard = layout == "standard"
        self.keep = (
            [1, 2, 3, 4, 5, 10, 11, 12, 13]
            if self.standard
            else [1, 2, 4, 5, 6, 7, 10, 11, 12]
        )
        self.inner = 11 if self.standard else 10
        self.size = tuple(
            n if isinstance(n, int) and n > 0 else 512
            for n in self.net.inp.shape[2:][::-1]
        )
        self.kernel = np.ones((3, 3), np.uint8)

    def parse(self, crop, mouth_only=False):
        rgb = cv2.resize(crop, self.size)[:, :, ::-1].astype(np.float32) / 255
        rgb -= np.float32([0.485, 0.456, 0.406])
        rgb /= np.float32([0.229, 0.224, 0.225])
        out = self.net.run(rgb.transpose(2, 0, 1)[None])[0]
        if out.ndim != 4 or out.shape[1] != 19:
            raise ValueError(f"Expected BiSeNet [1,19,H,W], received {out.shape}")
        logits = out[0].astype(np.float32, copy=False)

        def resize(x):
            return cv2.resize(x, (256, 256), interpolation=cv2.INTER_AREA)

        if self.opt["soft"]:
            # Accept both logits and exports with an embedded softmax.
            if (
                logits.min() < 0
                or logits.max() > 1
                or not np.allclose(logits.sum(0), 1, atol=0.001)
            ):
                logits = np.exp(logits - logits.max(0))
                logits /= logits.sum(0)

            def region(ids):
                return resize(sum(logits[i] for i in ids)).clip(0,1)
        else:
            labels = logits.argmax(0).astype(np.uint8)

            def region(ids):
                return resize(np.isin(labels, ids).astype(np.float32))

        lips = region([self.inner, self.inner + 1, self.inner + 2])
        # Restrict false mouth detections to the lower aligned face.
        lips[:116] = 0
        if mouth_only:
            return lips
        skin = region(self.keep)
        if self.opt["soft"]:
            skin = np.clip((skin - 0.08) / 0.82, 0, 1)
        alpha = cv2.erode(skin, self.kernel)
        edge = self.opt["edge"]
        if edge:
            distance = cv2.distanceTransform(
                (alpha > 0.45).astype(np.uint8), cv2.DIST_L2, 3
            )
            alpha = blur(alpha, 1.0) * np.clip((distance + 0.5) / edge, 0, 1)
        return alpha, blur(region([self.inner]), 1.5), blur(region([4, 5]), 1.5), lips

    def __call__(self, crop):
        alpha, inner, eyes, lips = self.parse(crop)
        if self.xseg:
            visibility = self.xseg.run(crop[None].astype(np.float32) / 255)[0].squeeze()
            if visibility.shape != (256, 256):
                raise ValueError("Expected XSeg 256x256")
            visible = np.clip(
                (visibility - (0.30 + 0.2 * self.opt["sensitivity"])) / 0.45, 0, 1
            )
            visibility = np.minimum(visible, blur(cv2.erode(visible, self.kernel), 2.0))
            alpha *= visibility
        else:
            visibility = np.ones_like(alpha)
        # Fade at the crop boundary, also when a face extends outside the image.
        edge = np.minimum(np.arange(256), np.arange(255, -1, -1)).astype(np.float32)
        alpha *= np.clip(np.minimum(edge[:, None], edge[None, :]) / 10, 0, 1)
        return alpha.clip(0, 1), inner, eyes, visibility, lips


# Corresponding MediaPipe mesh points, sampled around lids, brows and lips.
GROUPS=([33,160,158,133,153,144],[362,385,387,263,373,380],
        [70,63,105,66,107],[336,296,334,293,300],
        [61,40,37,0,267,270,291,321,314,17,84,91,13,14,78,308])
XY=np.stack(np.meshgrid(np.arange(256),np.arange(256)),axis=-1).astype(np.float32)


class Balanced:
    def __init__(self,root):
        self.mesh=Network(ensure(root,"rvstudio/mesh.onnx"),False)

    def points(self,crop):
        pts,confidence,*_=self.mesh.run(crop[None,:,:,::-1].astype(np.float32)/255)
        xy=pts.reshape(478,3)[:,:2]
        if confidence.item()<0 or not np.isfinite(xy).all():return None
        return xy

    def __call__(self,original,swapped,strength):
        a,b=self.points(original),self.points(swapped)
        if a is None or b is None:return swapped
        # Separate nearby upper/lower contours with small kernels. Anchor the
        # displacement locally so differences in identity do not move the head.
        field=np.zeros((256,256,3),np.float32)
        for group in GROUPS:
            shifts=b[group]-a[group]
            if np.max(np.linalg.norm(shifts,axis=1))>24:continue
            shifts-=.45*shifts.mean(0)
            for pt,shift in zip(a[group],shifts):
                x,y=np.rint(pt).astype(int)
                if 0<=x<256 and 0<=y<256:
                    field[y,x,:2]+=shift.clip(-10,10)
                    field[y,x,2]+=1
        smooth=blur(field,4.0)
        offsets=smooth[:,:,:2]/(smooth[:,:,2:]+.0018)
        mapping=XY+offsets*strength
        return cv2.remap(swapped,mapping,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
