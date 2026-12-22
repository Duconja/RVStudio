# RV Studio 1.10.1 for ComfyUI

Eight ComfyUI nodes for ReActor photo and video face swapping. Browse clips, preview expressions with LivePortrait, inspect occlusion masks, and batch export H.264 or H.265 video.

[Download the node pack](https://github.com/Duconja/RVStudio/archive/refs/heads/main.zip) · [Photo workflow](examples/RVStudio-Image-Face-Swap.json) · [Video workflow](examples/RVStudio-Video-Face-Swap.json) · [Video references workflow](examples/RVStudio-Video-References.json) · [Installation](#installation)

## What's included

| Node | What it does |
| --- | --- |
| **Load Image Gallery** | Pick full-resolution target photos, choose a face and queue local or server selections. |
| **ReActor Image FaceSwap** | Transfer an identity to one face per photo and return the original, final RGB image and applied mask. |
| **Extract Video References** | Save 1–100 evenly spaced video frames and send them directly to Image FaceSwap. |
| **Load Video** | Browse thumbnails, preview clips on hover, set IN and OUT points, and select a face to follow. |
| **ReActor FaceSwap** | Swap a face using a reference image or ReActor face model. Preview one frame or a short clip before processing the full selection. |
| **Preview & Save** | Compare the original and processed video with a split view, inspect masks, and export MP4 with audio. |
| **Video Gallery** | Browse and play videos independently without running a workflow. |
| **Image Gallery** | Browse image thumbnails and open the selected image in a resizable panel. |

The video example connects Load Image and Save Image to FaceSwap. Both galleries sit independently on the right. The video sockets use the pack's own `RV_VIDEO` type.

## Extract video references

For PNG files alone, connect **Load Video → Extract Video References** and run the graph. Each run creates `output/references/<clip>_<id>/original/` and a `frames.json` with zero-based frame numbers and times in seconds. The node samples the full video, independently of the video swap panel's IN and OUT controls.

For automatic swaps, open the [ready-to-run workflow](examples/RVStudio-Video-References.json), select a clip and a donor photo, set **count**, then use the main **Queue** button once. The workflow connects `for_faceswap` to `original_photo` and sends `final_image` to Save Image. The `swapped_prefix` link puts the results in the same run's `swapped/` folder. Images stay in order. A frame without a usable face passes through unchanged. The optional `images_to_save` output shares the same IMAGE batch, so connecting another saver creates an extra copy on disk.

**Advanced selection** is off by default. Turn it on to check the largest detected face for blur and extreme pose using ReActor landmarks. Starting at each sample, the node checks subsequent frames in order and stops at the first pass or the end of that interval. Center mode only searches the second half. If none pass, it keeps the best available candidate or the starting frame when no face is found. Check `selection` and `checked` in `frames.json` for the outcome and number of attempts. These checks are estimates. Long sections without faces can take longer to scan.

**Interval start** samples 0%, 10%, …, 90% for ten pictures. **Interval center** samples 5%, 15%, …, 95%. Very short videos yield at most one picture per available frame. The extractor indexes decoded timestamps before a second pass, so long clips take time to scan. CPU buffers of 256 MiB and above use temporary files until ComfyUI releases the tensors. Allow about 2.6 GB of temporary space for 100 full 720p targets, results and masks, plus room for the PNGs.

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

1. Extract the ZIP and rename `RVStudio-main` to `RVStudio`.
2. Check that `ComfyUI/custom_nodes/RVStudio/__init__.py` and `web130/studio.js` are in the same package.
3. For Windows Portable, run [install_windows_portable.bat](install_windows_portable.bat). Otherwise install the requirements using your ComfyUI Python environment.

Restart ComfyUI, refresh the browser with **Ctrl+F5**, and drag [RVStudio-Video-Face-Swap.json](examples/RVStudio-Video-Face-Swap.json) onto the canvas. For future Git updates, run `git -C custom_nodes/RVStudio pull --ff-only` from the ComfyUI root.

## Swap a photo

1. Drag [RVStudio-Image-Face-Swap.json](examples/RVStudio-Image-Face-Swap.json) into ComfyUI. In **Choose target photos**, click a thumbnail. Use the folder menu or **Local folder**. The active image scales with the node. **Open gallery** expands it.
2. Choose the identity in **Reference identity** (the built-in Load Image node). Alternatively disconnect it and attach a ReActor **FACE_MODEL** to **face_model**. The face model takes precedence. With a reference photo the largest detected face supplies the identity.
3. Leave **Quality** selected to begin. In a group photo, press **Pick face** and click inside the intended face. **Clear point** returns to the largest, leftmost or rightmost face rule. Choosing a new photo clears the point.
4. Use ComfyUI **Queue**. Compare the original, result and mask. The example saves the final PNG under `output/RVStudio`. Change the Save Image prefix to choose a different destination.

The photo node also accepts a standard ComfyUI IMAGE directly. Its three outputs are `original_photo` (IMAGE), `final_image` (IMAGE) and `swap_mask` (MASK). White means fully swapped, gray means blended and black preserves original pixels. An automatically selected target with no usable face returns the input and an empty mask. A missed manual point raises an error to avoid swapping a different person.

### Photo quality

**Quality** uses Enhanced crop detection, mesh alignment, Pixel Boost 256, Balanced expression transfer, Hybrid masking, full dual parsing and adaptive mouth protection. Color Match starts at 45%, Original Texture at 10% and Adaptive restoration strength at 30%. **Keep Restoration Resolution** carries compatible restored crops at their model resolution through the final paste in True Batch with Single Paste. It does not enlarge the original canvas.

**Ultra** uses Pixel Boost 384 and LivePortrait. Compare it with Quality on your source photo. Strong restoration, expression changes and texture transfer can change the apparent identity. Reduce these settings if the result looks overprocessed. All five presets allow manual overrides. Photographs use independent alignment and masks. Optical flow, temporal mask history and video decoding are omitted.

### Photo batches

- Select thumbnails with **Ctrl / Cmd + click** or **Shift + click**, or filter by name and use **Select visible**. Click **Queue selected** once. Each photo gets its own ComfyUI job, so portraits and landscapes can retain different dimensions. Each uses the Face Selection rule, ignoring the manual point. Choose **Batch · reference images** to queue combinations with multiple Load Image references.
- The gallery queues directly connected **Save Image** or **Preview Image** destinations, including the optional mask through **Mask to Image**. Connect `final_image` directly to one of these. Normal ComfyUI Queue can run custom downstream graphs.
- The terminal counts processed photos. On localhost or HTTPS, the browser can remember Save Image outputs after receiving the execution event. Queuing the same batch checks those files and skips existing results. Preview-only runs are not remembered. Use **Reset completed list** to repeat a batch, especially after replacing a model. This keeps saved files.
- Clicking a local photo or queueing a local selection imports the chosen files to `input/RVImports` on the server. Browser-only Image Gallery remains separate. Photo loading uses EXIF orientation, RGB and the first frame of animated files, up to 64 megapixels. Available formats depend on Pillow. Use images you have permission to process.

## Try a short clip

1. In **Load Video**, select a thumbnail and pause on a frame with a clear view of the face. Use **Set IN** and **Set OUT**, or drag either end of the green selection bar. These controls update the directly connected FaceSwap node.
2. Choose a portrait in **Load Image**. To use a saved identity instead, connect a ReActor `FACE_MODEL` to `face_model`. It takes priority when both inputs are connected.
3. Start with a three-second selection, source FPS, True Batch with Batch Size 4, **Balanced** expression mode, strength **0.8**, and **Hybrid** masking.
4. Click **Preview Frame** to check an expression or **Preview Clip** for 1–3 seconds of motion. Use the **Before / After** slider in the third node. The example saves the processed still as an RVPreview PNG. Clip previews stay in the temp folder.
5. Click **Run** to process and save the selected range. Each run creates a uniquely named output.

### Save a single preview frame

Connect the fourth FaceSwap output, `preview_image`, directly to the built-in **Save Image** node. The example already includes this connection. Pause Load Video on a frame and click **Preview Frame**. Save Image writes the processed RGB frame at its original dimensions, using the filename prefix you choose. The preview reuses the decoded frame and generates PNGs without starting a video encoder. The comparison slider and mask overlay do not affect the PNG. Click ↻ in Image Gallery to see new files in the selected server folder.

**Preview Clip**, batch export and normal runs skip this output. The first three sockets keep their existing order. Use `first_frame` for the first image of a normal video render. Disconnect Save Image to keep frame previews temporary. Preview jobs include only the connected RV pipeline and inputs, plus built-in Save Image or Preview Image nodes directly linked to `preview_image` for a frame test.

### Image Gallery

Choose **RV • Image Gallery** from RV Studio. Use ↑, the folder menu and ↻ to browse server folders, or **Local folder** to browse images on your computer without uploading them. Click a thumbnail to open it. Resize the node or use **Open gallery** for more space. The gallery starts in `output` and uses the same server roots as Video Gallery. These roots now also expose supported images to users of your ComfyUI server.

Supported formats include PNG, JPEG, WebP, GIF, BMP and AVIF, depending on browser and Pillow support. Server thumbnails are limited to 64 megapixel sources.

## Browse and select videos

- **Server folders** start at `input` and `output`. Click ↑ to move up a level or ↻ to reload. On Windows, set `set "RV_VIDEO_ROOTS=D:\Clips;E:\Videos"` before starting ComfyUI to add folders without copying files. Other users of the same server can access those folders.
- **Local folder** lets the browser list videos from your computer. In Load Video and the standalone gallery, clicking a clip copies that clip to `input/RVImports` on your ComfyUI server. Wait for **Ready**. In Video Gallery, local clips stay in the browser.
- **Load Video** supports search, sorting by name, date, duration or size, hover playback and adjustable thumbnail sizes. The star saves favorite server folders in your browser. Server lists refresh about every 7.5 seconds. Reselect a local folder to see changes on disk.
- Drag the bottom-right corner to resize either gallery and its player. **Open gallery** provides a larger view. If only text fields appear, check `/extensions` for `studio.js` and try `/rvstudio/gallery` on your ComfyUI server.
- Frame stepping uses the average source FPS. Timing is approximate for variable-frame-rate footage. Unsupported browser codecs may require a temporary H.264 preview copy.
- **Lock face** lets you click a face in the paused video. ReActor compares each detected face against that identity and leaves the frame unchanged if no match passes the threshold. Check the result after cuts. Locking requires a recognition model and takes priority over optical flow. With no lock, the largest face is selected in each frame and the target may change in group shots.

## FaceSwap controls

| Setting | Behavior |
| --- | --- |
| Start and duration | Times are in seconds. A duration of 0 processes the rest of the video. |
| FPS | 0 uses the average source FPS. Higher output rates repeat frames without motion interpolation. |
| Processing Mode | Legacy keeps independent frame workers. True Batch groups aligned faces and Pixel Boost tiles for compatible models. |
| Batch Size | 1–32 frames in True Batch or 1–8 workers in Legacy. The API field remains `parallel_frames` for compatibility. |
| Balanced | An ONNX MediaPipe model estimates 478 landmarks on both faces. Selected eyelid, eyebrow and lip contours guide local corrections. If the mesh cannot find a face, geometric correction is skipped. |
| LivePortrait | Transfers expression from the original frame while retaining appearance and pose from the swapped face. Uses CUDA FP16 autocast when available or slower CPU FP32. |
| Off | Uses the ReActor result with the selected mask. |
| Expression strength | 0 disables correction. Higher values transfer more expression and preserve more detail inside the mouth and around the eyes. Lower it if too much of the original identity returns. |
| Hybrid | Combines BiSeNet facial regions with XSeg visibility to reduce changes to objects covering the face. |
| Basic | Uses a fixed feathered ellipse. No semantic parsing, object detection or lip comparison. Use it to check timing and identity on unobstructed faces. |
| BiSeNet | Uses regional masking alone. Useful for comparisons or when XSeg is unavailable. |

**Face Detail & Color** includes restoration, blending strength, color matching and texture transfer. Put compatible GFPGAN, CodeFormer or GPEN BFR 512/1024 ONNX models in `models/facerestore_models`. The node expects RGB NCHW input and output in the range −1 to 1, with an optional fidelity parameter. Adaptive skips small or sharp faces and uses local sharpening if a compatible model is missing.

### Quality presets

Select a preset to reset **all processing controls**, including native widgets, hardware options and the last benchmark override. Changing a processing control switches Quality Preset to **Custom** and keeps the other values. The separate Stability Preset and its Reset button change only the protection group. Clip range, FPS, face selection, reference, preview length and export settings stay unchanged.

| Setting | Draft | Fast | Balanced | Quality | Ultra |
| --- | --- | --- | --- | --- | --- |
| Batch size | 8 | 8 | 4 | 2 | 2 |
| Pixel Boost | 128 | 128 | 128 | 256 | 384 |
| Detection | Legacy | Adaptive | Adaptive | Adaptive | Enhanced |
| Expression transfer | Off | Off | Balanced | Balanced | LivePortrait |
| Occlusion | Basic | BiSeNet | Hybrid | Hybrid | Hybrid |
| Dual parsing | Off | Off | Smart | Full | Full |
| Temporal mask | Off | Off | On | On | On |
| Restoration | Off | Off | Off | Adaptive | Adaptive |
| Color match | 0 | 0.30 | 0.45 | 0.50 | 0.70 |
| Original texture | 0 | 0 | 0.15 | 0.25 | 0.40 |

All five use True Batch, Single Paste, analysis caching, adaptive limits with 2048 MiB headroom and expression strength 0.8 when enabled. Ultra limits LivePortrait to one face per call. Draft disables mouth protection and soft parsing. Use Hybrid for hands, food or other objects crossing the face. Fast and Balanced can still use the detection mesh on uncertain faces.

The example starts on Balanced. Loading older workflows preserves saved settings and shows Custom when they differ from a complete profile. Re-select a preset to opt in. Pixel Boost uses 1, 4, 9 or 16 native INSwapper tiles at 128, 256, 384 or 512 and requires access to the ONNX session.

**Expression & Blending** controls adjust mouth and eye preservation, opacity, erosion and feathering. In Preview Frame, select Swapped, Original, Mask, Overlay or Occlusion. Occlusion shows XSeg obstacles inside the aligned face region and requires Hybrid mode.

To inspect the first processed frame separately, connect `first_mask` to **Convert Mask to Image → Preview Image**. White favors the swap and black preserves the original. A frame with no detected face gives a black mask. Thin objects, profiles and poor lighting can still cause artifacts. Use Preview Clip to assess motion. Preview Frame starts without history.

### Face Detection

Quality presets set Detection Mode. You can adjust it independently afterwards. Existing workflows without detection settings start in **Adaptive**. Choose **Legacy** under Face Detection to restore the previous detector behavior. Hover over each setting for help.

| Detection Mode | When it checks the original-resolution crop |
| --- | --- |
| Legacy | Never. Uses the original ReActor detection path. |
| Adaptive | Checks a detected face when the score is low or its five landmarks have unusual geometry. |
| Enhanced | Checks every detected face and bypasses optional optical flow tracking. Cached results can still be reused. |

Start with Detection Sensitivity 0.55, Crop Margin 45% on each side and Landmark Refinement 0.65. Increase sensitivity to check more frames. Set refinement to zero to compare crop detection alone. The mesh uses the existing MediaPipe ONNX asset. It may download on first use, when detection needs refinement. If it is unavailable the detector points are retained. Balanced expression transfer still requires its usual mesh model.

The crop check requires overlap with the selected face and nearby keypoints. Unreliable mesh points keep their detector locations. Face Lock Threshold applies only to locked identities. The optional tracking switch is off by default. The two new modes have no multi-scale search or tracking recovery. If initial detection fails, the frame passes through unchanged.

Pause on a difficult angle and select **Preview Frame**. In **Preview & Save** compare these views.

- **Detection** marks the initial points in orange and selected points in green.
- **Landmarks** shows the mesh used for detection or the five points if no detection mesh ran. Preview diagnostics are generated on demand from temporary frame data.
- **Alignment** shows the aligned input before Pixel Boost tiling.
- **Confidence** shows the selected detector score when available, the initial geometry risk estimate and the selected method. Risk is a heuristic, not a measured head angle.

For speed comparisons turn off Cache Analysis or use the hardware benchmark. Check `detection_checks`, `crop_selected`, `mesh_selected`, `crop_detection` and `detection_mesh` in diagnostics. **True Batch · Hardware** exposes GPU mask processing, GPU expression mesh and the LivePortrait batch limit. Manual changes override the last hardware tuning result.

### True Batch

The example selects **True Batch** and **Batch Size 4**. Existing 1.5 workflows default to Legacy. Start with a short clip and compare the two modes on the same scene. Keep **Smart dual parsing** off for the closest match to full lip protection.

- A preparation thread decodes, tracks, detects and aligns faces. A second thread runs inference while the consumer finishes earlier frames and feeds the encoder in order. Detection processes individual faces. Single-input restoration models with a dynamic batch axis can process two faces after validation. Fixed and multi-input restoration models process one face per call. Repeat timestamps reuse the result. The queue limits the number of large decoded frames in memory.
- Each face contributes 1, 4, 9 or 16 tiles at Pixel Boost 128, 256, 384 or 512. The swap stage shares the normalized source identity across tiles and frames. Model batch sizes are upper bounds. For example, eight frames at 384 create 72 tiles, which may run as 32 + 32 + 8.
- For a fixed single-image INSwapper graph, RV Studio attempts a private dynamic ONNX session in memory using the ONNX package from ReActor. Original files are unchanged. Two different inputs are checked against individual predictions. If conversion or validation fails, look for **original batch 1** in the console. Compatible downstream models still batch. The dynamic session may require additional host and GPU memory.
- BiSeNet requests just its primary output. CUDA I/O binding can keep the swap and segmentation outputs on the GPU for reduction. Pinned host buffers and an upload stream are reused. Explicit synchronization protects ONNX and host reads. Unsupported bindings fall back to regular ONNX calls. Minor pixel differences are possible from rounding and GPU precision.
- LivePortrait reuses one model set across jobs and downsamples to 256 px before returning byte images. CUDA autocast is automatic. Optional `RV_COMPILE=1` enables experimental PyTorch compilation for the generator and warper on compatible CUDA systems. Leave this unset on systems without a working compiler.
- Memory heuristics cap individual stages. Recoverable allocation failures retry smaller groups before any temporal changes are committed. A single item can still exceed available memory. Reduce Batch Size or switch to Legacy if necessary.
- **Smart dual parsing** in True Batch skips some secondary lip checks based on mouth opening, visibility and image differences, with periodic checks. This optional shortcut can miss displaced lips. Keep full parsing for challenging occlusions.

### Performance controls in 1.8

- **Single Paste** processes the aligned face and composites the result once with compatible True Batch models. Disable it to compare classic blending. Crop interpolation and edges can differ. Legacy and wrapper-only swap models use classic compositing.
- **Adaptive restoration** checks the eye distance in source pixels before aligning for restoration. It then measures Laplacian variance in a small face crop at 128 px. Raise the sharpness threshold to restore more faces. Zero disables either check. Restoration strength zero skips model loading.
- **CUDA Restoration I/O** transfers byte crops for compatible single-input, fixed batch-one float models. Other models use the standard ONNX path. Static restoration graphs keep their native batch limit.
- **VRAM Reserve** sets a scheduling target. The node checks available memory as inference progresses and can shrink individual batches. Switching models releases inactive CUDA session caches. A single model can still run out of memory.
- **Cache Analysis** stores original parsing, visibility, generated lips and landmarks separately. Tuning edge softness or sensitivity reuses compatible model results. Full dual parsing groups original and generated crops when possible. Smart mode checks originals first.
- **Preview Frame** saves the original, result and a temporary NPZ sidecar. The other seven PNGs are created when selected. Keep the sidecar with the preview until finished.

### Checking batch execution

Check `batch_histogram.swap` for the number of tiles per successful call. A `frame_group` of four can still produce four calls of one tile each. The first swap check uses a face crop and its rotation when distinguishable, otherwise two synthetic probes. No probe images are logged. Each output must be finite and match its reference shape. Per sample, absolute error in 8-bit levels must stay within 0.15 on average, 1 at the 99th percentile and 2 at the maximum. Failure returns to single calls.

- `features.swap_validation` reports the result. `swap_error_8bit` records the worst sample for each metric when measured. Successful cached checks need no new probe.
- `restore_faces` and `restore_skips` track work after adaptive filtering. Timings separate preparation, inference, paste, color, texture and final blending.
- Large x128 masks use frequency-domain Gaussian filtering. Minor rounding differences are possible. Re-run the hardware benchmark to update the tuning profile.

### Optional offline INSwapper test

Close ComfyUI to free memory. On Windows, run **test_inswapper.bat** from this folder. It looks for the ComfyUI venv, then Portable Python, then Python on PATH. You can also drag a local ONNX file onto the BAT or use the ComfyUI Python environment directly.

```sh
python inswapper_probe.py
python inswapper_probe.py "path/to/inswapper_128.onnx" --max-batch 4
```

The test uses the same ONNX packages as True Batch. It compares original single calls with temporary dynamic and fixed ONNX sessions for batches 2, 4, 8 and 16. On CPU, start with `--max-batch 2`. Each candidate must pass the pixel check before timing. Results in `inswapper_report.json` include SHA-256, graph structure, numerical errors, median milliseconds per tile over three runs and available device memory samples. The report is replaced on each run. Check any runtime error text for local paths before sharing.

The test uses synthetic data and ordinary ONNX Runtime calls with host transfers. It excludes image compositing, masks and restoration. Noise probes may be more sensitive than the normal face-based check. It never uploads data, changes the original model, saves extra weights or changes the workflow. Use the in-node benchmark for end-to-end decisions.

### Hardware benchmark

Pause on a visible face and open **Performance → Run Hardware Benchmark**. Keep Load → Swap → Preview & Save connected. The test uses up to 16 decoded frames and submits a temporary preview without saving a PNG or exporting a video. It may take several minutes on CPU. Each candidate runs twice after warm-up with analysis caching disabled. The ranking uses median processing time and excludes setup, initial decoding and encoding. The winner then renders a temporary clip at source FPS to measure the complete pipeline including encoding. This clip is discarded.

The test compares Legacy with two workers and True Batch sizes 2, 4, 8 and 16 that fit the sample. On CUDA it also tests CPU mask postprocessing, GPU mesh inference for Balanced, or LivePortrait limits of 1, 2 and 4 where the batch allows. The best measured mode and size are applied to the node. Save the workflow to keep them. Extra settings are stored in the RV Studio cache by hardware and configuration. Hover over the benchmark result for individual trials. Short clips and competing workloads can affect rankings.

The console reports model providers, limits and retries. In Performance, `batch_swap` counts grouped calls (including retries) and `swap_items` counts completed tiles. The validation calls are separate. The face count and output FPS are per video frame.

### Performance diagnostics

Open **Preview & Save → Performance → Download diagnostics** after a benchmark or render. Save each report before starting another run. For comparisons use the same video, time range, reference, output FPS and encoder. Compare cold and warm cache runs separately. Changing mask settings can reuse cached detections.

- `benchmark.trials` contains both processing runs per candidate. `benchmark.end_to_end` contains the verification render.
- `render.render_fps` includes setup through encoder flush. `render.output_copy_ms` measures the separate copy to the output folder on a saved render.
- `ms_per_call` and `ms_per_output_frame` use different denominators. The 95th percentile covers up to the last 1,024 calls per stage. Timings are wall-clock measurements and may overlap across workers. Avoid adding them together or interpreting them as GPU kernel times.
- Check `batch_histogram`, `providers`, `features` and `counts` for actual batch sizes, execution providers, fallback and cache behavior. CUDA memory samples cover the whole device and can miss short peaks.

### Stability & Protection

The second node has a separate stability preset. It leaves expression mode, Pixel Boost, restoration and the existing mask settings alone. Existing workflows default to Balanced. Edit any setting after selecting a preset. Reset restores only the selected stability settings.

| Preset | Dual parsing | Temporal strength | Mouth margin | Sensitivity | Edge softness |
|---|---|---|---|---|---|
| Fast | Off | Off | 3 px | 0.60 | 2 px |
| Balanced | On | 0.55 | 5 px | 0.75 | 4 px |
| Quality | On | 0.70 | 7 px | 0.85 | 6 px |

- **Adaptive** protects the mouth when an obstacle or a mismatch between lip contours is detected. **Preserve Original** always protects the mouth and may reveal some original identity. **Normal** skips this extra protection and its second parser pass. The existing mouth preservation slider still controls expression detail.
- **Dual face parsing** compares the original and corrected mouth regions. Higher sensitivity increases protection. Use Hybrid for XSeg object detection. Fast with BiSeNet alone has fewer cues for detecting obstacles.
- **Temporal mask** moves the last mask with optical flow and smooths it in frame order. Stronger history can delay the return of the swap after an object moves away. A missed face resets history. No RGB frames are averaged.
- **Soft segmentation** uses class probabilities. Edge softness controls the inward fade in the aligned 256 px crop. All three presets enable soft segmentation and Adaptive mouth protection.

## Performance and batch processing

- The analysis cache stores original detections and masks separately from corrected lip masks keyed by the processed crop. Its keys include frame or crop content and analysis settings. The SQLite database is limited to about 2 GiB. Thumbnails and metadata are stored separately under `ComfyUI/user/rvstudio_cache` or `RV_CACHE_DIR`. These files can contain sensitive imagery and facial data. Close ComfyUI before removing the cache directory. Disabling analysis caching leaves existing data on disk.
- Optional optical flow tracking predicts positions for up to four frames between detections. It is off by default. **Limit by Free VRAM** uses a heuristic. If memory runs low, reduce parallel frames to 1 or start ComfyUI with `RV_MASK_CPU=1`. Legacy serializes LivePortrait generation. True Batch groups expression transfers subject to memory limits.
- **NVIDIA Video Decode** enables PyAV CUDA decoding. If opening the stream fails, the node retries on CPU. Disable it if your driver fails during playback.
- In **Load Video**, use **Ctrl + click** to pick clips on the server or in **Local folder**. Use **Shift + click** to extend a selection. Click **Queue selected** once. Local selections are copied to the ComfyUI server under `input/RVImports` before queueing. Unselected clips stay local unless opened individually. The original files are unchanged. Each video runs as a separate ComfyUI job. All selected videos share the time range. Face locking is cleared for multi-video jobs.
- In the ComfyUI terminal, **Batch Progress** shows jobs in the current run, excluding previously completed jobs skipped during queueing. At each render and save, the list shows up to ten nearby jobs. The progress bar for the current video shows the job number, filename, frames and time remaining. A job counts as completed after saving. Failed renders and saves count toward overall progress and have a separate failure count. Jobs cancelled outside these nodes may still appear as waiting.
- For multiple identities, open **Batch** in FaceSwap and choose images from the root of `input`. Use the standard Load Image node with the FACE_MODEL socket disconnected. **Queue references** processes the current video. **Queue selected** combines selected videos and references.
- To resume a batch, repeat the selection. On localhost or HTTPS, the browser remembers completed jobs and checks that saved files still exist. A partially rendered video starts over. Use **Reset completed list** after replacing a reference under the same name or to repeat a batch. It leaves saved files intact.

## Export

Select H.264 or H.265, then Auto, NVENC or CPU. Quality ranges from 1 to 40. Lower numbers give higher quality. The server probes NVENC and falls back to CPU if unavailable. Use one directly connected Save node per Swap node so the encoder settings can be applied in a single pass. Connecting Load directly to Save copies the source file.

Processed MP4 files include the first audio track as AAC when available. Automatic names include the prefix, source video, available reference name and a unique suffix. Disable `auto_name` for a prefix and suffix only. Optional JSON sidecars include the relative video path and reference name. Review them before sharing.

The Save node provides loop playback, fullscreen and synchronized comparison. **Output** opens the output folder on a local ComfyUI server with a desktop. **Performance** reports FPS, elapsed time, average stage times and cache hits. Stage timings overlap. The composite time includes masking and expression work. Encoder feed measures writes to FFmpeg. Reported VRAM usage covers the whole GPU at the end of processing.

## Additional models

RV Studio downloads missing optional weights from GitHub and Hugging Face when the selected mode first needs them. It checks SHA-256 before saving. Your video and portrait are not sent to those services. Downloads may take time before frame progress begins. Set `RV_OFFLINE=1` before starting ComfyUI to disable downloads.

| Model | Location and approximate download |
| --- | --- |
| BiSeNet | Searches `models/face_parsing` for `bisenet_resnet_18.onnx`, `bisenet_resnet18.onnx` or `resnet18.onnx`. Downloads the reference model if missing, 53 MB. |
| XSeg | `models/face_parsing/xseg_1.onnx`, 71 MB for Hybrid. |
| MediaPipe mesh | `models/rvstudio/mesh.onnx`, 5 MB for Balanced. No separate MediaPipe Python installation is required. |
| LivePortrait | About 522 MB in `models/liveportrait/base_models` and `models/liveportrait/retargeting_models`. Use the original PyTorch weights listed in [weights.json](weights.json). |

Set `REACTOR_PATH`, `RV_INSWAPPER` or `RV_PARSER` to override the ReActor folder, swap model or parser path. The standard 19-class parser uses skin 1, eyebrows 2–3, eyes 4–5, glasses 6, nose 10, mouth interior 11 and lips 12–13. Use `RV_LABELS=legacy` only if your model documents nose 2 and glasses 3. The known reference model always uses the standard layout. The console reports the active mask provider.

To download all additional models in advance from a standard ComfyUI installation, run the following command from the ComfyUI root. For custom model paths, use the node's automatic downloads instead.

```cmd
venv\Scripts\python.exe custom_nodes\RVStudio\assets.py --liveportrait
```

## Testing and credits

Run `python tests/smoke.py` from the RVStudio directory in your ComfyUI environment. The offline test uses synthetic video to check registration, workflow connections, frame selection, previews, audio, export, caching and Pixel Boost sample assembly.

Run `python tests/test_photos.py` for still image contracts, orientation, target choice and workflow links. Run `python tests/test_detection.py` for detection and overlay checks. Run `python tests/test_batch.py` for static ONNX conversion, Pixel Boost reconstruction, ordering, fallback and memory retry checks. This requires ONNX and PyTorch. Expression and mask models were tested on CPU. Video integration tests used a simulated ReActor swap. Gallery tests used ComfyUI frontend 1.61.20 with a simulated backend. A full Windows installation, RTX 3060 CUDA processing and NVENC have not been verified in that test environment.

LivePortrait modules in `lp/` come from [KwaiVGI/LivePortrait](https://github.com/KwaiVGI/LivePortrait/tree/main/src/modules) under the [MIT license](lp/LICENSE). [LivePortrait weights](https://huggingface.co/KlingTeam/LivePortrait), [MediaPipe ONNX](https://huggingface.co/senty-au/face_landmarks_detector-ONNX) and [BiSeNet and XSeg](https://github.com/facefusion/facefusion-assets/releases/tag/models-3.1.0) have their own terms. Model weights are downloaded separately. Use footage and likenesses you have permission to use.
