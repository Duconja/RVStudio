# Photo and video workflows

[RV Studio](../README.md)

## Loader folders and favorites

Choose a folder separately on each loader and save the workflow. Each loader restores its own server folder, even when no file is selected. Use **☆** to add a shortcut and **★** to remove it. The favorites menu is shared between loaders of the same type in this pack. Choosing a shortcut changes only the current loader.

In Chrome or Edge on **localhost or HTTPS**, click **Local folder**, choose a directory and click **☆**. Save the workflow to reopen that folder on the same loader. You can also choose it from **★ Folders** in another loader of the same type. The gallery reads the directory again when opened. Use **↻** to refresh it. If the browser asks for read access, select the favorite or click **↻** and allow access. No files are uploaded merely by bookmarking a folder.

Local favorites store read-only directory handles in the browser profile for this ComfyUI address and port. Clearing site data removes them. Without persistent directory access, favorites labeled **(tab)** last only in the current tab. Existing tab-only favorites need to be picked and starred again with the new picker. Server favorites continue to work independently.

## Swap a photo

1. Drag [RVStudio-Image-Face-Swap.json](../examples/RVStudio-Image-Face-Swap.json) into ComfyUI. In **Choose target photos**, click a thumbnail. Use the folder menu or **Local folder**. The active image scales with the node. **Open gallery** expands it.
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

## Extract video references

For PNG files alone, connect **Load Video → Extract Video References** and run the graph. Each run creates `output/references/<clip>_<id>/original/` and a `frames.json` with zero-based frame numbers and times in seconds. The node samples the full video, independently of the video swap panel's IN and OUT controls.

For automatic swaps, open the [ready-to-run workflow](../examples/RVStudio-Video-References.json), select a clip and a donor photo, set **count**, then use the main **Queue** button once. The workflow connects `for_faceswap` to `original_photo` and sends `final_image` to Save Image. The `swapped_prefix` link puts the results in the same run's `swapped/` folder. Images stay in order. A frame without a usable face passes through unchanged. The optional `images_to_save` output shares the same IMAGE batch, so connecting another saver creates an extra copy on disk.

**Advanced selection** is off by default. Turn it on to check the largest detected face for blur and extreme pose using ReActor landmarks. Starting at each sample, the node checks subsequent frames in order and stops at the first pass or the end of that interval. Center mode only searches the second half. If none pass, it keeps the best available candidate or the starting frame when no face is found. Check `selection` and `checked` in `frames.json` for the outcome and number of attempts. These checks are estimates. Long sections without faces can take longer to scan.

**Interval start** samples 0%, 10%, …, 90% for ten pictures. **Interval center** samples 5%, 15%, …, 95%. Very short videos yield at most one picture per available frame. The extractor indexes decoded timestamps before a second pass, so long clips take time to scan. CPU buffers of 256 MiB and above use temporary files until ComfyUI releases the tensors. Allow about 2.6 GB of temporary space for 100 full 720p targets, results and masks, plus room for the PNGs.

## Export

Select H.264 or H.265, then Auto, NVENC or CPU. Quality ranges from 1 to 40. Lower numbers give higher quality. The server probes NVENC and falls back to CPU if unavailable. Use one directly connected Save node per Swap node so the encoder settings can be applied in a single pass. Connecting Load directly to Save copies the source file.

Processed MP4 files include the first audio track as AAC when available. Automatic names include the prefix, source video, available reference name and a unique suffix. Disable `auto_name` for a prefix and suffix only. Optional JSON sidecars include the relative video path and reference name. Review them before sharing.

The Save node provides loop playback, fullscreen and synchronized comparison. **Output** opens the output folder on a local ComfyUI server with a desktop. **Performance** reports FPS, elapsed time, average stage times and cache hits. Stage timings overlap. The composite time includes masking and expression work. Encoder feed measures writes to FFmpeg. Reported VRAM usage covers the whole GPU at the end of processing.
