# RV Identity Builder

[RV Studio](../README.md) · [Video workflow](../examples/RVStudio-Identity-Builder.json)

Build one standard ReActor face model from a video, a photo, or a collection of both. Use material you have permission to process. Keep the saved model private unless you have permission to share it.

## Quick start

1. Install RV Studio with a working ReActor installation. Use the full buffalo_l set, including recognition, age, and both landmark models. Quality uses INSwapper 128 and downloads XSeg on first use if missing.
2. Open the video workflow. Pick a clip of **one person**, enter a model name and press **Queue**. The builder runs without an output connection. It samples the entire clip. Use **RV Load Image Gallery** on the optional `images` input for photos.
3. Find the winner in `ComfyUI/models/reactor/faces/<name>.safetensors`. Refresh ComfyUI's model list or restart to see it in ReActor Load Face Model. Existing filenames receive a unique suffix on subsequent saves.

The largest detected face in each frame is used. There is no identity selector, clustering or tracking. Avoid scenes with other people.

## Head geometry for Image FaceSwap

After all scores and the winner are final, the builder measures up to 20 approved reference crops using Face Mesh. It takes median pose-normalized measurements, favoring relaxed mouths. It checks up to five crops with BiSeNet for a visible hairline. Both models download on first use if missing. Mesh fitting independently skips poses it cannot measure reliably. This estimates contours from visible landmarks and does not reconstruct a complete 3D head.

The optional `rv_head_v1` tensor stores 55 float32 measurements in the same file and on the live `FACE_MODEL` output. No source image is embedded. If the mesh is unavailable or unreliable, the regular identity still works. Third-party tools that re-save only standard ReActor fields can drop this extension.

Connect the live model or use ReActor Load Face Model. Enable **Head Morph** on Image FaceSwap Add-ons. A connected reference photo always supplies the shape while the model supplies identity. With no photo the node uses stored geometry if available, otherwise it performs a standard swap. Hair color and volume still require a photo. Older models can be rebuilt from the original material to add geometry.

## Several files, one model

Ctrl-click thumbnails or Shift-click a range in the connected galleries. Press **Build selected** on the builder. Highlighted files in each gallery replace its active item for this job. Any other connected input still contributes. Local files are copied to ComfyUI input/RVImports before submission. Queueing selected files from a gallery connected only to the builder also combines them into one job.

**Build selected** ranks manually selected photos without rejecting them for pose, blur, confidence, visibility or similarity to another photo. Each still needs a detectable, alignable face and a usable embedding. Selected photos get priority over video frames within the Reference limit (default 20). Above the limit the highest-ranked photos enter the search. Existing single, group and weighting tests decide the winner. Smaller winning groups may omit lower-ranked photos. Video frames and normal Queue inputs retain their filters.

**Build selected** queues the builder and its inputs only. The normal ComfyUI **Queue** button runs the full workflow with the active items or connected IMAGE batch. The selection list is per job. It is not stored in the example workflow.

## Settings

| Preset | Samples per second | Synthetic test targets | Weight trials |
| --- | ---: | ---: | --- |
| Fast | 1 | 0 | None |
| Balanced | 2 | 4 | Up to 2 blends × 3 references |
| Quality | 3 | 8 | Up to 3 blends × 5 references |
| Ultra | 6 | 8 | Up to 3 blends × 5 references |

Fast compares embeddings only and skips XSeg and self swaps. Other presets compare raw 128 px swaps and show self swaps for the winner. CUDA can batch test portraits for the same identity when supported. CPU validation runs sequentially and can take several minutes. Expand a settings group to override individual fields. Changing presets or pressing Reset restores defaults.

**Frame selection** rejects unreliable detections, excessive estimated yaw, pitch or roll (default ±20°), blur and, when enabled, occlusion. The angles come from five detected landmarks and an approximate head shape. Set visible face fraction to zero to skip XSeg. If no face passes, the console lists rejection counts. The quality score combines sharpness (25%), pose (20%), face size (15%), visible area (15%), detector confidence (10%), exposure (10%) and mouth proportions (5%). **There is no minimum face size.** A clear small face stays eligible. Near-duplicate removal keeps the higher-quality aligned crop.

**Model building** tests up to five individual portraits and groups of the best 5, 10, 15 and 20. A last partial group is included if needed. Each group tries Mean, Median, Mode and Weighted Mean. Mode uses the lowest value in a tie and can perform poorly on continuous embeddings. Weighted Mean uses quality-weighted normalized vectors. The exported model retains the top contributing reference's metadata and a single winning embedding.

**Optimization** keeps every base candidate and tests the top three group candidates again. Each trial mixes 75% of the normalized blend with 25% of one of its top five normalized reference vectors, then normalizes again. With 20 distinct portraits this produces up to 36 candidates and 288 cross-identity swaps. The file contains only the winner.

## Reading the result

- **References** shows ranked aligned crops. Check marks identify the winning set. Hover for frame, face dimensions and estimated angles.
- **Comparison** shows the original on the left and the winning raw swap on the right. Up to eight bundled synthetic adult portraits appear first, then up to four self swaps. With both tests off, the same crop is shown on both sides.
- **Results** ranks candidates. Primary identifies the emphasized rank or the single image rank. Transfer measures mean cosine similarity of swapped faces to the reference set. The score is 90% transfer plus 10% embedding similarity, minus 10% each of transfer standard deviation and positive mean target similarity. When cross swaps are off, only embedding similarity is used. These scores are relative estimates, not accuracy percentages.

Up to eight additional ranked photos beyond the build limit are reserved for scoring. With no extra photos the original build set is reused. This can inflate scores, especially with a single portrait. The synthetic target set is shared across candidates. Self swaps are for inspection only. There is no independent guarantee of visual quality on a new video.

## Files and sockets

**Save model** writes only the winning model. Disable it to use the `FACE_MODEL` socket in memory. **Save references** and **Save report** optionally export aligned PNGs and a JSON report under `output/Identities/<name>_<run>/`. ComfyUI temp files hold the previews even when permanent saving is disabled. The `references` IMAGE output contains the winner's aligned crops. The `comparison` IMAGE output contains the paired grid.
