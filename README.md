# RV Studio v2 for ComfyUI

Twelve ComfyUI nodes for camera effects, photo and video face swapping, and building ReActor face models. Browse clips, preview expressions with LivePortrait, inspect occlusion masks, and batch export H.264 or H.265 video.

[Download the node pack](https://github.com/Duconja/RVStudio/archive/refs/heads/main.zip) · [Studio FX workflow](examples/RVStudio-Camera-Realism.json) · [Phone Camera FX workflow](examples/RVStudio-Phone-Camera-FX.json) · [Identity Builder workflow](examples/RVStudio-Identity-Builder.json) · [Photo workflow](examples/RVStudio-Image-Face-Swap.json) · [Video workflow](examples/RVStudio-Video-Face-Swap.json) · [Video references workflow](examples/RVStudio-Video-References.json) · [Installation](#installation)

## What's included

| Node | What it does |
| --- | --- |
| **[Studio FX](#studio-fx)** | Finish photos and image batches with 12 camera and film effects. Choose a look and adjust one strength slider. |
| **[Phone Camera FX](#phone-camera-fx)** | Simulate ten phone, webcam and sharing effects with one strength slider. |
| **[Identity Builder](docs/identity-builder.md)** | Create one standard ReActor face model from a clip or photos. Automatically compare blends and reference weights. |
| **[Image FaceSwap Add-ons](#image-faceswap-add-ons)** | Match hair colour, volume and the outer face contour using a reference photo. |
| **Load Image Gallery** | Pick full-resolution target photos, choose a face and queue local or server selections. |
| **ReActor Image FaceSwap** | Transfer an identity to one face per photo and return the original, final RGB image and applied mask. |
| **Extract Video References** | Save 1–100 evenly spaced video frames and send them directly to Image FaceSwap. |
| **Load Video** | Browse thumbnails, preview clips on hover, set IN and OUT points, and select a face to follow. |
| **ReActor FaceSwap** | Swap a face using a reference image or ReActor face model. Preview one frame or a short clip before processing the full selection. |
| **Preview & Save** | Compare the original and processed video with a split view, inspect masks, and export MP4 with audio. |
| **Video Gallery** | Browse and play videos independently without running a workflow. |
| **Image Gallery** | Browse image thumbnails and open the selected image in a resizable panel. |

The video example connects Load Image and Save Image to FaceSwap. Both galleries sit independently on the right. The video sockets use the pack's own `RV_VIDEO` type.

## Image FaceSwap Add-ons

[Open the hair transfer workflow](examples/RVStudio-Hair-Transfer.json) or connect **RV • Image FaceSwap Add-ons** to the optional `additional_settings` input of **RV • ReActor Image FaceSwap**. Connect a clear photo showing the full hairstyle to `reference_image`. If a ReActor face model is also connected, it supplies identity and the photo supplies hair and contour measurements. Without a photo, Head Morph uses embedded geometry from new RV Identity Builder models. Classic models fall back to a standard swap. Hair Color and Hair Volume require a photo and are skipped without one.

- **Hair Color** shifts the existing hair towards the reference tone while preserving variations in lighting.
- **Hair Volume** compares crown height and side width relative to eye spacing. Small adjustments remain linear. Larger increases taper toward 18% of eye spacing per side and 14% at the crown. The existing reduction limits are unchanged. It cannot create a new hairstyle or lengthen hair.
- **Head Morph (experimental)** adjusts the temples, cheek outline, jaw, chin and visible hairline before ReActor runs. It measures width, height and relative depth at 15 paired contour landmarks on the 478-point MediaPipe mesh. It projects them into the target pose and limits local deformation around fixed features. Hairline changes use up to five visible boundaries above the eyebrows. It keeps the eyes anchored, moves the lips together and adjusts the nose position to follow the lower face. Cheek widening is softly limited, with stronger protection when either mouth is open. Narrowing is unchanged. A second mesh pass checks cheek expansion and the nose-to-mouth and lower-lip-to-chin distances before the swap. If the proportions drift too far, it retries at 55% strength and skips the morph if the check fails again. It skips unreliable poses and requires at least three matching hairline samples for forehead adjustment.

All three switches default to off. The example enables only the two hair effects. Disconnecting the add-on or turning all three off preserves the original pipeline. The video node is unchanged.

Head Morph uses the existing RV Studio mesh, BiSeNet and optional Hair Segmenter. It estimates relative depth from one view. It cannot reconstruct hidden bone geometry, replace a hairstyle or recover covered skin. Extreme perspective, hands, bangs, earrings and busy backgrounds can cause errors. The console reports the peak local displacement in pixels and the number of hairline controls. The output mask includes the deformed region.

Hair adjustments use BiSeNet for reference measurements and face protection. MediaPipe Hair Segmenter refines the target mask down to the shoulders. Reinstall requirements on Windows x64 (Python 3.11–3.14). On other supported platforms install `ai-edge-litert==2.5.0` in the ComfyUI environment. Restart ComfyUI. The first active hair adjustment downloads [Hair Segmenter](https://storage.googleapis.com/mediapipe-models/image_segmenter/hair_segmenter/float32/1/hair_segmenter.tflite) to `models/face_parsing/hair_segmenter.tflite`. If the runtime or model is unavailable, RV uses BiSeNet alone.

Hair Color and Hair Volume automatically download [MODNet](https://huggingface.co/Xenova/modnet) (about 25 MiB) to `models/face_parsing/modnet.onnx` on first use. Two CPU passes estimate portrait opacity between strands, then an edge-aware filter limits the hair mask at image resolution. This uses the existing ONNX Runtime installation. No new controls are required. Head Morph alone does not load MODNet. If the model is unavailable, RV logs a warning and uses the semantic mask. Fine gaps against other foreground objects or clothing can still be difficult to separate.

The first reference photo is analyzed once per batch. Similar outlines may produce little change. If BiSeNet cannot isolate hair, the face swap still runs. Cropped hair, hats, groups, loose strands and extreme angles can reduce accuracy. Strong volume changes can distort nearby background details. The output mask includes the adjusted hair region.

## Phone Camera FX

[Open the sample workflow](examples/RVStudio-Phone-Camera-FX.json) and choose a photo. Or insert `RV • Phone Camera FX` after your last resize or face restoration and connect the result to Save Image. The example writes to `output/Phone/`.

Start at **Casual Phone, 0.50**. Choose **Off** or strength **0** for an exact bypass. The slider moves in steps of **0.05** up to **1.00** for heavy degradation. These presets are artistic simulations. The names describe the look and do not imply calibration to specific phones or apps.

| Effect | What changes |
| --- | --- |
| Casual Phone | Mild lens softness, sensor noise, denoising and digital sharpening |
| Budget Android | Coarser detail, cooler colour and stronger edge sharpening |
| Old iPhone | Warmer highlights, vignette and moderate detail loss |
| Front Camera | Brighter exposure, softening in warm skin tones and slight lens distortion |
| Low Light Phone | Reduced exposure, coloured shadow noise and hand movement |
| Phone Flash | Bright central light and cooler, darker edges |
| Social Media | Two JPEG passes with downsampling and edge sharpening |
| Messenger | Smaller internal image and stronger compression artifacts |
| Digital Zoom | Loss of fine texture with pronounced edge halos, keeping the same framing |
| Cheap Webcam | Desaturated colour, soft resolution, lens distortion and block artifacts |

The node resizes internally and encodes a real JPEG in memory. It returns an `IMAGE` at the original size, including the alpha channel when present. No intermediate files, extra models or downloads are needed. Sensor noise repeats for the same image at the same batch position. The two sharing profiles only simulate processing and compression. No images leave your computer.

## Studio FX

Previously named **Camera Realism**. The internal `RVCameraRealism` ID stays the same so existing graphs continue to load. A saved custom title may still show the old name.

Connect `Load Image → RV • Studio FX → Save Image` or insert the node after the final resize or face restoration. The [example workflow](examples/RVStudio-Camera-Realism.json) saves to `output/Camera/`.

Start with **DSLR at 0.50**. Strength runs from 0 to 1 in steps of 0.05. At 1.00 the look is deliberately exaggerated. **Off** or **0** passes the original image through unchanged.

| Effect | Look at 0.50 |
| --- | --- |
| DSLR | Fine sensor noise, crisp details and a gentle vignette |
| Phone | Sharper edges, richer colour and lifted shadows |
| Phone HDR | Stronger local tone mapping and detail contrast |
| Digital Compact | Cooler colours, visible sensor noise and colour fringing near the edges |
| Direct Flash | Brighter centre, cooler light and darker corners |
| High ISO | Coarse colour noise in the shadows and softer details |
| 35mm Film | Warm highlights, fine grain and a gentle glow around bright areas |
| 16mm Film | Larger grain, softer detail and stronger edge falloff |
| Instant Film | Faded blacks, warm colour and soft edges |
| Cinema | Cool shadows, warm highlights and a restrained glow |
| B&W Film | Monochrome at 0.50 and above, with silver grain and deeper contrast |
| Grain Only | Luminance grain without colour grading, sharpening or lens effects |

Studio FX processes standard `IMAGE` tensors on CPU, one image at a time. It preserves dimensions and alpha. The grain pattern varies by batch position and repeats on reruns, so you can compare strengths. It requires no additional models or downloads. Use an image batch for frames. The node does not accept an `RV_VIDEO` socket.

## Documentation

- [Identity Builder](docs/identity-builder.md) covers one-click model creation, multi-select and validation.
- [Photo and video workflows](docs/workflows.md) covers gallery selection, previews, reference frames and export.
- [FaceSwap settings and performance](docs/settings.md) covers presets, face detection, masks, batching and diagnostics.
- [Model setup](docs/models.md) lists optional downloads, model paths and offline installation.

## Installation

Start with a working [ComfyUI-ReActor](https://github.com/Gourieff/ComfyUI-ReActor) installation. Test a single image in ReActor first. RV Studio uses its OpenCV, ONNX Runtime, buffalo_l models, and `models/insightface/inswapper_128.onnx`. The supported ReActor layout includes `scripts/reactor_swapper.py`, `reactor_core/inswap.py`, `getAnalysisModel`, and `getFaceSwapModel`. LivePortrait requires PyTorch with support for `weights_only=True`.

Close ComfyUI before updating. If you previously installed a ZIP, move the old RVStudio folder outside `custom_nodes` to avoid duplicate nodes.

### Windows with a virtual environment

From the ComfyUI root folder, run the following commands in Command Prompt.

```cmd
git clone https://github.com/Duconja/RVStudio.git custom_nodes\RVStudio
venv\Scripts\python.exe -m pip install -r custom_nodes\RVStudio\requirements.txt
```

If you use another environment, run the pip command with the Python executable that starts ComfyUI. Avoid installing a second ONNX Runtime package over a working ReActor setup.

### Windows Portable or ZIP installation

1. Extract the ZIP and rename the extracted folder (for example, `RVStudio-main`) to `RVStudio`.
2. Check that `ComfyUI/custom_nodes/RVStudio/__init__.py` and `web/studio.js` are in the same package.
3. For Windows Portable, run [install_windows_portable.bat](scripts/install_windows_portable.bat). Otherwise install the requirements using your ComfyUI Python environment.

Restart ComfyUI, refresh the browser with **Ctrl+F5**, and drag [RVStudio-Video-Face-Swap.json](examples/RVStudio-Video-Face-Swap.json) onto the canvas. For future Git updates, run `git -C custom_nodes/RVStudio pull --ff-only` from the ComfyUI root.

## Testing and credits

Run `python tests/smoke.py` from the RVStudio directory in your ComfyUI environment. The offline test uses synthetic video to check registration, workflow connections, frame selection, previews, audio, export, caching and Pixel Boost sample assembly.

Run `python tests/test_camera.py` for the camera profiles, strength range, bypass, batch behaviour and example workflow. Run `python tests/test_batch_console.py` to check console progress. Run `python tests/test_photos.py` for still image contracts, orientation, target choice and workflow links. Run `python tests/test_detection.py` for detection and overlay checks. Run `python tests/test_batch.py` for static ONNX conversion, Pixel Boost reconstruction, ordering, fallback and memory retry checks. This requires ONNX and PyTorch. Expression and mask models were tested on CPU. Video integration tests used a simulated ReActor swap. Gallery tests used ComfyUI frontend 1.61.20 with a simulated backend. A full Windows installation, RTX 3060 CUDA processing and NVENC have not been verified in that test environment.

LivePortrait modules in `nodes/lp/` come from [KwaiVGI/LivePortrait](https://github.com/KwaiVGI/LivePortrait/tree/main/src/modules) under the [MIT license](nodes/lp/LICENSE). [LivePortrait weights](https://huggingface.co/KlingTeam/LivePortrait), [MediaPipe ONNX](https://huggingface.co/senty-au/face_landmarks_detector-ONNX) and [BiSeNet and XSeg](https://github.com/facefusion/facefusion-assets/releases/tag/models-3.1.0) have their own terms. Model weights are downloaded separately. Use footage and likenesses you have permission to use.


### Responsible use and model terms

Use images and likenesses only with permission. Clearly label edited images. Do not impersonate people, falsify evidence, or present a synthetic face swap as an authentic photograph. Check the terms for every model used in your workflow before creating or distributing results.

This Head Morph implementation does not use or distribute MICA or FLAME. The [MICA license](https://github.com/Zielon/MICA/blob/master/LICENSE) separately prohibits fake, libelous, misleading or defamatory content except for its narrow peer-reviewed research exception. Personal or noncommercial use does not waive those restrictions. This notice does not grant rights to any third-party model.
