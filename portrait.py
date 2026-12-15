"""LivePortrait expression transfer using the original modules (MIT, lp/LICENSE)."""
import threading
import cv2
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
    def __init__(self,root):
        self.lock=threading.Lock()
        self.device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
        weights={k.split("/")[-1].split(".")[0]:ensure(root,k) for k in LP}
        def load(name,model):
            params=torch.load(weights[name],map_location="cpu",weights_only=True)
            if name=="stitching_retargeting_module":params=params["retarget_shoulder"]
            model.load_state_dict({k.removeprefix("module."):v for k,v in params.items()},strict=True)
            return model.eval().requires_grad_(False).to(self.device)
        self.f=load("appearance_feature_extractor",AppearanceFeatureExtractor(3,64,2,512,32,16,6))
        self.m=load("motion_extractor",MotionExtractor(num_kp=21))
        self.w=load("warping_module",WarpingNetwork(21,64,512,2,32,True,
                 dict(block_expansion=32,max_features=1024,num_blocks=5,reshape_depth=16,compress=4)))
        self.g=load("spade_generator",SPADEDecoder(upscale=2,max_features=512,block_expansion=64,num_down_blocks=2))
        self.s=load("stitching_retargeting_module",StitchingRetargetingNetwork(126,[128,128,64],65))
        print("[RV] LivePortrait",self.device,"FP16 autocast" if self.device.type=="cuda" else "FP32")

    @torch.inference_mode()
    def __call__(self,original,swapped,strength):
        # Limit peak memory to one generation even if ReActor runs parallel frames.
        with self.lock, torch.autocast("cuda",dtype=torch.float16,enabled=self.device.type=="cuda"):
            images=np.stack([swapped,original])[:,:,:,::-1].copy()
            pair=torch.from_numpy(images).to(self.device,dtype=torch.float32).permute(0,3,1,2)/255.
            info={k:v.float() for k,v in self.m(pair).items()}
            angles=[headpose_pred_to_degree(info[k][:1]) for k in ("pitch","yaw","roll")]
            rotation=get_rotation_matrix(*angles)
            base=info["kp"][:1].reshape(1,21,3)@rotation
            scale=info["scale"][:1].reshape(1,1,1)
            translation=info["t"][:1].reshape(1,1,3).clone()
            translation[...,2]=0
            exp=info["exp"].reshape(2,21,3)
            source=exp[:1]
            target=source.clone()
            idx=[1,2,6,11,12,13,14,15,16,17,18,19,20]
            target[:,idx]=exp[1:,idx]
            target[:,3:5,1]=exp[1:,3:5,1]
            target[:,[5,8],2]=exp[1:,[5,8],2]
            target[:,9,1:]=exp[1:,9,1:]
            xs=scale*(base+source)+translation
            xd=scale*(base+torch.lerp(source,target,strength))+translation
            correction=self.s(torch.cat([xs.flatten(1),xd.flatten(1)],dim=1)).float()
            xd+=correction[:,:63].reshape(1,21,3)
            xd[...,:2]+=correction[:,63:].reshape(1,1,2)
            feature=self.f(pair[:1])
            warped=self.w(feature,xd,xs)["out"]
            rgb=self.g(warped)[0].float().permute(1,2,0).cpu().numpy()
            if not np.isfinite(rgb).all():raise RuntimeError("LivePortrait generated non-finite values.")
            bgr=cv2.resize(rgb,(256,256),interpolation=cv2.INTER_AREA)[:,:,::-1]
            return np.clip(bgr*255,0,255).astype(np.uint8)
