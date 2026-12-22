# Model setup

[RV Studio](../README.md)

## Additional models

RV Studio downloads missing optional weights from GitHub and Hugging Face when the selected mode first needs them. It checks SHA-256 before saving. Your video and portrait are not sent to those services. Downloads may take time before frame progress begins. Set `RV_OFFLINE=1` before starting ComfyUI to disable downloads.

| Model | Location and approximate download |
| --- | --- |
| BiSeNet | Searches `models/face_parsing` for `bisenet_resnet_18.onnx`, `bisenet_resnet18.onnx` or `resnet18.onnx`. Downloads the reference model if missing, 53 MB. |
| XSeg | `models/face_parsing/xseg_1.onnx`, 71 MB for Hybrid. |
| MediaPipe mesh | `models/rvstudio/mesh.onnx`, 5 MB for Balanced. No separate MediaPipe Python installation is required. |
| LivePortrait | About 522 MB in `models/liveportrait/base_models` and `models/liveportrait/retargeting_models`. Use the original PyTorch weights listed in [weights.json](../nodes/weights.json). |

Set `REACTOR_PATH`, `RV_INSWAPPER` or `RV_PARSER` to override the ReActor folder, swap model or parser path. The standard 19-class parser uses skin 1, eyebrows 2–3, eyes 4–5, glasses 6, nose 10, mouth interior 11 and lips 12–13. Use `RV_LABELS=legacy` only if your model documents nose 2 and glasses 3. The known reference model always uses the standard layout. The console reports the active mask provider.

To download all additional models in advance from a standard ComfyUI installation, run the following command from the ComfyUI root. For custom model paths, use the node's automatic downloads instead.

```cmd
venv\Scripts\python.exe custom_nodes\RVStudio\nodes\assets.py --liveportrait
```
