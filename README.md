# RV Studio v2 for ComfyUI

Nine ComfyUI nodes for ReActor photo and video face swapping. Browse clips, preview expressions with LivePortrait, inspect occlusion masks, and batch export H.264 or H.265 video.

[Download the node pack](https://github.com/Duconja/RVStudio/archive/refs/heads/main.zip) · [Identity Builder workflow](examples/RVStudio-Identity-Builder.json) · [Photo workflow](examples/RVStudio-Image-Face-Swap.json) · [Video workflow](examples/RVStudio-Video-Face-Swap.json) · [Video references workflow](examples/RVStudio-Video-References.json) · [Installation](#installation)

## What's included

| Node | What it does |
| --- | --- |
| **[Identity Builder](docs/identity-builder.md)** | Create one standard ReActor face model from a clip or photos. Automatically compare blends and reference weights. |
| **Load Image Gallery** | Pick full-resolution target photos, choose a face and queue local or server selections. |
| **ReActor Image FaceSwap** | Transfer an identity to one face per photo and return the original, final RGB image and applied mask. |
| **Extract Video References** | Save 1–100 evenly spaced video frames and send them directly to Image FaceSwap. |
| **Load Video** | Browse thumbnails, preview clips on hover, set IN and OUT points, and select a face to follow. |
| **ReActor FaceSwap** | Swap a face using a reference image or ReActor face model. Preview one frame or a short clip before processing the full selection. |
| **Preview & Save** | Compare the original and processed video with a split view, inspect masks, and export MP4 with audio. |
| **Video Gallery** | Browse and play videos independently without running a workflow. |
| **Image Gallery** | Browse image thumbnails and open the selected image in a resizable panel. |

The video example connects Load Image and Save Image to FaceSwap. Both galleries sit independently on the right. The video sockets use the pack's own `RV_VIDEO` type.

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

Run `python tests/test_batch_console.py` to check console progress. Run `python tests/test_photos.py` for still image contracts, orientation, target choice and workflow links. Run `python tests/test_detection.py` for detection and overlay checks. Run `python tests/test_batch.py` for static ONNX conversion, Pixel Boost reconstruction, ordering, fallback and memory retry checks. This requires ONNX and PyTorch. Expression and mask models were tested on CPU. Video integration tests used a simulated ReActor swap. Gallery tests used ComfyUI frontend 1.61.20 with a simulated backend. A full Windows installation, RTX 3060 CUDA processing and NVENC have not been verified in that test environment.

LivePortrait modules in `nodes/lp/` come from [KwaiVGI/LivePortrait](https://github.com/KwaiVGI/LivePortrait/tree/main/src/modules) under the [MIT license](nodes/lp/LICENSE). [LivePortrait weights](https://huggingface.co/KlingTeam/LivePortrait), [MediaPipe ONNX](https://huggingface.co/senty-au/face_landmarks_detector-ONNX) and [BiSeNet and XSeg](https://github.com/facefusion/facefusion-assets/releases/tag/models-3.1.0) have their own terms. Model weights are downloaded separately. Use footage and likenesses you have permission to use.
