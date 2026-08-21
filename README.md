# h3-bg-remove

Training-free experiments for turning a finished MiniMax H3 animation into a
transparent game asset.

The first implementation is deliberately simple: use native H3 Ref2VA with two
video references, restage the finished animation onto an adaptive solid-color
plate, then turn that known plate into fractional alpha. It is built for
headless ComfyUI, not around a separate GUI.

> **Current status:** the vanilla reverse-Ref2VA pipeline, adaptive plate nodes,
> chroma extraction, matte fusion, validation backgrounds, RGBA sequence writer,
> API-format workflow, and headless runner are implemented. Latent noise bias and
> background locking are documented experiments, not silently enabled features.

## Start here

- **[Open the self-contained H3 Chroma Hack website](docs/h3-chroma-hack.html)** for
  the visual explanation. It restores the earlier seven-step site and includes
  the later reverse two-video, matte-fusion, dual-pass, and native-alpha ideas.
- **[Read the complete concept record](docs/COMPLETE_CONCEPT.md)** for every path
  discussed, with explicit **Implemented / Next experiment / Optional / Future**
  status labels.
- [Read the current architecture](docs/ARCHITECTURE.md) for the code that exists
  today.
- [Read the experiment plan](docs/EXPERIMENT_PLAN.md) before spending GPU time.
- [Read the sampler-surgery design](docs/LATENT_LOCK.md) for TKG-style noise
  bias and hard per-step background locking.
- [Read the matting integration contract](docs/MATTING_INTEGRATION.md) for
  VideoMaMa, SAM2, and OmniMatteZero.

## The concept

```mermaid
flowchart TD
    A["Finished character animation"] --> B["Adaptive key-color plate"]
    A --> C["H3 Ref2VA: Video 1"]
    B --> C
    C --> D["Character on controlled plate"]
    D --> E["Chroma + optional neural mattes"]
    E --> F["RGBA frames + manifest"]
```

`Video 1` supplies the character, identity, motion, timing, pose, and framing.
`Video 2` supplies nothing except a perfectly uniform background. This reverses
the familiar Ref2VA demo direction:

| Workflow | Input | Output | Practical role |
|---|---|---|---|
| Normal Ref2VA demo | isolated subject + environment | composited scene | easy composition |
| `h3-game-sprites` style | character still on chroma | animated chroma footage | cheapest baseline |
| **This repo** | finished animation + chroma plate | isolated character on chroma | animation-to-RGBA compiler |

The existing one-pass sprite approach still makes sense when H3 preserves the
plate and the chroma constraint does not hurt motion. This two-pass approach is
worth testing when the priority is to create the best animation first and
convert it into an asset afterward. Its main risk is Ref2VA regenerating the
character instead of preserving it exactly; the experiment plan measures that
explicitly.

## What is implemented

The custom-node pack adds:

- **H3 Prepare Reference Video (24 fps)** — resamples and snaps to H3's
  `17k+5` frame grid.
- **H3 Adaptive Chroma Plate** — chooses a saturated candidate farthest from
  important subject colors in OKLab, produces matching plate frames, and emits
  the reverse-Ref2VA prompt.
- **H3 Chroma to Fractional Matte** — converts OKLab distance to soft alpha and
  solves the compositing equation to reduce green/magenta spill.
- **H3 Fuse Chroma + Neural Mattes** — combines optional masks from VideoMaMa,
  SAM-based matting, OmniMatteZero, or another Comfy node.
- **H3 Matte Validation Backgrounds** — checks one frame over black, white,
  gray, red, green, and checkerboard.
- **H3 Save RGBA PNG Sequence** — writes straight-alpha PNGs plus a manifest for
  a sprite compiler.

The numerical code lives in [`h3_bg_remove/core.py`](h3_bg_remove/core.py) and
does not depend on ComfyUI, so it can be tested or reused independently.

## Install in ComfyUI

Use ComfyUI 0.30.0 or newer with the native MiniMax H3 nodes and Ref2VA models.

```powershell
cd C:\path\to\ComfyUI\custom_nodes
git clone https://github.com/stepupgaming/h3-bg-remove.git
cd h3-bg-remove
python -m pip install -r requirements.txt
```

Restart ComfyUI. The nodes appear under **H3 BG Remove**.

The included workflow uses these official model filenames:

```text
models/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors
models/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors
models/vae/minimax_h3_video_vae_fp16.safetensors
models/vae/minimax_h3_audio_vae_fp32.safetensors
```

## Run headlessly

Start ComfyUI with its normal HTTP API, then run from the cloned repository:

```powershell
py tools\run_comfy.py `
  --server http://127.0.0.1:8188 `
  --workflow workflows\h3_reverse_ref2va_api.json `
  --upload subject_video=C:\videos\wizard-animation.mp4 `
  --var seed=12345 `
  --var width=1344 `
  --var height=768 `
  --download-dir .\downloads
```

The uploader sends the source video to ComfyUI, replaces typed `{{...}}`
placeholders, queues `/prompt`, waits on `/history`, and downloads ordinary
Comfy output artifacts. The RGBA frame directory is written on the Comfy server
under:

```text
ComfyUI/output/h3-bg-remove/rgba_#####/
├── frame_00000.png
├── frame_00001.png
├── ...
└── manifest.json
```

If the API rejects `LoadVideo` or `GetVideoComponents`, update ComfyUI; they are
native video nodes in current H3 workflows. You can also export your existing
working H3 graph in **API format** and copy the node wiring from the included
workflow instead of changing your model/offload setup.

## How to judge the first result

There are three meaningful outcomes:

1. **The plate and character are both stable.** Keep the vanilla path. Do not
   modify the sampler merely because a more complicated method exists.
2. **The character is stable but the plate has gradients, shadows, or texture.**
   That is the exact case for latent background locking.
3. **The character, motion, or silhouette changes.** The blocker is Ref2VA
   preservation fidelity, not chroma. Compare direct VideoMaMa/SAM/OmniMatte on
   the original animation before doing sampler surgery.

See [the complete concept record](docs/COMPLETE_CONCEPT.md) for the full history,
[the experiment plan](docs/EXPERIMENT_PLAN.md) for the actual A/B matrix, and
[the architecture](docs/ARCHITECTURE.md) for implementation details.

## Research boundary

This repo does **not** claim that vanilla Ref2VA perfectly decomposes arbitrary
video. It is a falsifiable experiment with a useful baseline implementation.
The training-free chroma/noise idea is supported by TKG-DM, while H3's native
Comfy node proves multi-video references are separately addressable. Hard latent
locking still requires a verified H3 sampler integration and is intentionally
kept out of the default graph; see [LATENT_LOCK.md](docs/LATENT_LOCK.md).

## Sources

- [Official ComfyUI MiniMax H3 guide](https://docs.comfy.org/tutorials/video/minimax/minimax-h3)
- [Native `MiniMaxH3ReferenceToVideo` implementation](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy_extras/nodes_minimax_h3.py)
- [Official ComfyUI H3 R2V workflow template](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/video_minimax_h3_r2v.json)
- [vLLM MiniMax H3 multi-video recipe](https://github.com/vllm-project/recipes/blob/main/models/MiniMaxAI/MiniMax-H3.yaml#L418-L485)
- [TKG-DM paper and code link](https://arxiv.org/abs/2411.15580)
- [`h3-game-sprites`](https://github.com/gary149/h3-game-sprites)

## License

MIT
