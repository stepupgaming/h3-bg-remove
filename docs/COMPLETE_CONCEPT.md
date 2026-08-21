# Complete H3 background-removal concept

This is the canonical record of the ideas discussed for turning MiniMax H3
animation into reusable transparent game assets. It deliberately distinguishes:

- what exists in this repository now;
- what should be tested before modifying H3;
- what sampler surgery would add;
- what neural matting contributes;
- what a future trained native-alpha version could become.

## Status legend

| Status | Meaning |
|---|---|
| **Implemented** | Code and a headless ComfyUI workflow exist in this repository. |
| **Next experiment** | The design is specified, but it still needs implementation and GPU validation. |
| **Optional branch** | Useful only after a particular failure mode is observed. |
| **Future training** | Requires training resources and is not part of the zero-training implementation. |
| **Considered** | Preserved for completeness but deliberately not selected as the first path. |

## The actual product abstraction

The long-term system is not merely a background remover. It is an animation
asset compiler:

```text
character/reference assets
          +
source performance or finished animation
          ↓
        MiniMax H3
          ↓
high-quality character animation
          ↓
animation-to-RGBA compilation
          ↓
transparent frame sequence
          ↓
pose/frame selection, trimming, atlas packing, engine metadata
```

The stable public contract should remain:

```text
h3.animate_rgba(...) -> RGBA animation asset
```

Its internal backend can change over time without changing the sprite compiler:

```text
today:  reverse Ref2VA + chroma extraction
next:   reverse Ref2VA + background lock + matte fusion
future: H3 directly generates packed RGB+A
```

---

## Path 0 — Direct one-pass chroma animation

**Status: existing external baseline / documented comparison**

This is the family of workflow demonstrated by `h3-game-sprites`:

```text
character still on magenta
          ↓
H3 animates the character while being prompted to preserve magenta
          ↓
chroma key
          ↓
selected frames and sprite atlas
```

### Strengths

- one H3 generation;
- lowest cost and complexity;
- the starting still already defines a separated subject;
- perfectly sensible when H3 preserves the plate without harming animation.

### Limitation that motivated this repository

H3 must solve two jobs simultaneously:

1. produce the best possible character animation;
2. obey a severe flat-background constraint throughout the animation.

The concern was that repeatedly forcing the chroma constraint could reduce
motion quality, secondary motion, particles, facial performance, cloth, hair,
or the range of source animations that can be converted later.

---

## Path 1 — Reverse two-video Ref2VA

**Status: implemented and selected as the first test**

The most recently selected experiment separates creative generation from asset
compilation:

```text
PASS 1 — ANIMATE

make the best animation possible
background may be arbitrary
          ↓
finished RGB character animation (Video 1)


PASS 2 — COMPILE

Video 1: finished character animation
Video 2: perfectly static chroma plate
          ↓
H3 Ref2VA
          ↓
same character and motion on controlled plate
          ↓
deterministic key-to-alpha conversion
```

The native ComfyUI `MiniMaxH3ReferenceToVideo` node accepts multiple reference
videos that can be addressed as `<Video 1>`, `<Video 2>`, and `<Video 3>`. The
included workflow wires the finished animation to `<Video 1>` and an
automatically generated plate to `<Video 2>`.

This reverses a published multi-video Ref2VA example:

```text
demonstrated direction:
green-screen subject + environment -> composited scene

our direction:
subject in arbitrary scene + flat plate -> subject on chroma
```

The demonstrated direction is easier because the subject is already separated.
Our direction asks H3 to perform generative decomposition. It is still the
correct first test because it requires no model or sampler modification.

### Implemented code

The repository currently performs all of the following:

1. resample the finished animation to 24 fps;
2. snap the frame count to H3's `17k+5` grid;
3. choose an adaptive chroma color in OKLab;
4. create a frame-matched, dead-static plate video;
5. feed animation and plate into native two-video Ref2VA;
6. emit the explicit reverse-composition prompt;
7. convert the decoded plate to fractional alpha;
8. approximately recover foreground color from chroma-contaminated edge pixels;
9. optionally fuse external neural mattes;
10. save straight-alpha PNG frames and a compiler-friendly manifest.

### Primary risk

Ref2VA may regenerate rather than perfectly preserve:

- identity;
- motion timing;
- silhouette;
- facial expression;
- cloth and hair motion;
- effects or particles;
- camera framing.

If that happens, plate locking is not the solution. The failure is Ref2VA
preservation fidelity, and direct neural matting on the original animation must
be compared.

---

## Adaptive key-color selection

**Status: implemented**

The original idea was to use the least-common color in the video. It evolved
into a stronger criterion:

> Choose a saturated key color maximally distant from the subject's important
> color distribution.

The least-frequent exact RGB value could still appear in hair, clothing, magic,
or a prop. The implemented selector:

1. samples colors across the full animation;
2. optionally restricts samples to a rough foreground mask;
3. converts samples and candidates to OKLab;
4. scores each candidate using a low-percentile perceptual distance;
5. records the selected color in the RGBA manifest.

Example decisions:

```text
blue knight  -> magenta or orange key
pink fairy   -> green or cyan key
green goblin -> magenta or blue-violet key
purple mage  -> green key
```

---

## Path 2 — Training-free sampler control

**Status: next experiment / not yet implemented in the sampler**

This path exists for a specific outcome:

> Reverse Ref2VA preserves the character, but H3 adds gradients, shadows,
> scenery, texture, or temporal variation to the chroma plate.

Four modes were proposed so every intervention can be measured independently.

| Mode | Prompt | Initial-noise bias | Per-step background lock |
|---|---:|---:|---:|
| `prompt` | yes | no | no |
| `bias` | yes | yes | no |
| `lock` | yes | no | yes |
| `hybrid` | yes | yes | yes |

The preferred theoretical mode is `hybrid`, but only if simpler modes fail.

### TKG-style latent color bias

**Status: next experiment**

TKG-DM demonstrated that manipulating initial diffusion noise can encourage a
specified monochrome background without fine-tuning and extended the principle
to video.

H3 has a 24-channel video latent, so Stable Diffusion channel shifts cannot be
copied directly. The H3-specific calibration idea is:

```text
solid red/green/blue/cyan/magenta videos
          ↓ H3's frozen VAE
per-color 24D latent statistics
          ↓
background portion of initial H3 noise shifted toward selected key signature
```

Conceptual starting point:

```python
z_key = vae.encode(solid_key_video)
mu_key = z_key.mean(dim=(2, 3, 4), keepdim=True)
noise_video = noise_video + strength * background_mask * normalize(mu_key)
```

This encourages chroma but does not guarantee it.

### Hard latent background locking

**Status: next experiment**

Encode the exact solid-color plate through H3's own VAE:

```text
solid key-color video -> H3 VAE -> z_key
```

At every denoising step, H3 may generate freely only within a generously
dilated safe region around the character. Outside that region, the sampler
restores the plate latent at the current noise level:

```python
# M=1: H3 may generate. M=0: force the known plate.
video_x = M * generated_video_x + (1.0 - M) * plate_x_at_current_sigma
```

This is fundamentally different from prompting:

```text
prompting: "please keep the background flat"
locking:   "the sampler prevents any other background from surviving"
```

The plate must be noised to the **current** sigma. Replacing a noisy region with
clean `z_key` at every step is incorrect.

### Why this is sampler surgery

Native Comfy H3 sampling uses a nested audio/video latent. A correct patch must:

- modify only the `[B,24,T,H,W]` video member;
- leave audio untouched;
- map pixel masks to H3's temporal token layout;
- respect H3's video sigma schedule;
- inject the known plate at the correct sampling hook;
- work with the current H3 model/sampler wrappers and offloading path.

The proposed Comfy node is:

```text
H3 Chroma Background Lock

inputs:
MODEL, VAE, plate frames, safe-region mask,
mode, bias strength, mask dilation, lock schedule

modes:
off, noise_bias, latent_lock, hybrid
```

---

## The rough subject mask

**Status: accepted input concept; automatic tracker not yet included**

The safe-region mask is not the final alpha matte. It only answers:

```text
inside:  H3 may generate the subject and its motion
outside: force the known chroma plate
```

A SAM2 tracker or another coarse segmenter can produce it. The mask should be
dilated generously so it can be wrong by tens of pixels without cutting off:

- hair or fur;
- fast limbs and motion blur;
- flowing cloth;
- particles, smoke, fire, or glow;
- secondary motion not perfectly present in the source silhouette.

Final edge precision comes from chroma and neural matting after generation.

---

## Chroma-to-alpha decoding

**Status: implemented**

The generated video is converted to alpha by perceptual distance from the known
key color:

```text
exact/near key -> alpha 0
transition     -> fractional alpha
far from key   -> alpha 1
```

Known chroma provides extra information at anti-aliased boundaries. If H3
generates a boundary pixel as:

```text
C = alpha * F + (1 - alpha) * K
```

then a soft keyer can estimate fractional coverage and approximately recover:

```text
F = (C - (1 - alpha) * K) / alpha
```

This can retain more information than binary segmentation for hair, blur,
smoke, translucent fabric, and glow—provided H3 genuinely rendered the edge
against the controlled plate.

---

## Neural matting as a finisher

**Status: generic fusion node implemented; individual model adapters depend on
their Comfy node packs**

The discussed finishers were:

- VideoMaMa;
- SAM2 tracking/matting;
- OmniMatteZero.

Their role changes when a known plate exists. Instead of rescuing a subject from
an arbitrary forest, room, or stage, they refine an already controlled chroma
result.

Independent alpha evidence can be retained:

```text
alpha_chroma
alpha_sam2
alpha_videomama
alpha_omnimatte
        ↓
confidence selection or fusion
        ↓
alpha_final
```

Suggested responsibilities:

| Signal | Strongest use |
|---|---|
| Chroma | easy interior/background pixels and fractional plate contribution |
| SAM2 | temporal subject identity and persistent silhouette |
| VideoMaMa | hair, fur, blur, and soft boundaries |
| OmniMatteZero | shadows, reflections, smoke, glow, and layered effects |

The repository's fusion node accepts ordinary Comfy `MASK` batches so these
models can be connected without coupling the core package to one installation.

---

## Dual-background alpha solving

**Status: optional research branch**

Generate the same character against two known plates:

```text
Pass A: green background
Pass B: magenta background
```

For pixel-identical foregrounds:

```text
C1 = alpha * F + (1 - alpha) * B1
C2 = alpha * F + (1 - alpha) * B2
```

Known `C1`, `C2`, `B1`, and `B2` provide a stronger alpha estimate than one
plate.

The critical caveat is generative instability: changing the plate may subtly
change the character, lighting, hair, cloth, pose contour, or particles. This
method should only be tested after measuring same-seed subject stability and
aligning passes with optical flow. Background locking may make the foregrounds
more consistent because it reduces the extent to which plate color affects
subject generation.

---

## Future native-alpha H3

**Status: future training path**

The zero-training system is a practical bridge. The higher-ceiling architecture
is for H3 to generate RGB and alpha together.

### Packed RGB+A LoRA

The deliberately minimal first training experiment was:

```text
normal Ref2VA
     +
two separate frozen-VAE encodes
     +
concatenate RGB and alpha latents spatially
     +
LoRA
     +
split latents before VAE decode
```

Conceptually:

```python
z_rgb = vae.encode(premultiplied_rgb_video)
z_alpha = vae.encode(alpha_as_three_channel_video)
packed = torch.cat([z_rgb, z_alpha], dim=-1)
```

At inference:

```python
mid = video_latents.shape[-1] // 2
z_rgb = video_latents[..., :mid]
z_alpha = video_latents[..., mid:]

rgb_pm = vae.decode_video(z_rgb)
alpha_rgb = vae.decode_video(z_alpha)
alpha = alpha_rgb.mean(dim=1, keepdim=True).clamp(0, 1)
```

Split before decoding. Do not decode one packed canvas and crop decoded pixels.

The 33B Ref2VA transformer would learn the convention:

> The second packed region is the opacity field corresponding exactly to the
> animation in the first region.

### Training gates

| Gate | Dataset | Question |
|---|---:|---|
| A — Overfit | 8-16 RGBA clips | Can H3 physically learn the packed representation? |
| B — Generalize | 100-300 clips | Can it matte unseen subjects and backgrounds? |
| C — Quality | 1K-3K+ clips | Can it handle hair, fur, smoke, fire, glow, and blur? |
| D — Ref2VA production | real video-to-video pairs | Can it preserve editing/motion transfer while emitting RGBA? |

If 8-16 examples cannot overfit to a beautiful alpha result, stop and diagnose
the representation or trainer before scaling the dataset.

### AlphaHead and architectural changes

**Status: considered, not selected for the first packed experiment**

Other possibilities discussed in the broader R&D space include a small alpha
head, custom VAE, extra native latent channel, alpha-specific transformer block,
or alpha cross-attention. They remain valid future experiments, but the chosen
minimal packed-RGB+A test intentionally adds none of them. Its purpose is to
discover whether the existing Ref2VA transformer and frozen VAE can learn the
representation before architecture is changed.

---

## Complete experiment order

```text
1. One-pass h3-game-sprites-style chroma baseline
                    ↓
2. Vanilla reverse two-video Ref2VA (implemented here)
                    ↓
3. Adaptive key + chroma extraction (implemented here)
                    ↓
4. Compare direct neural matting on the original animation
                    ↓
5. If subject is stable but plate is poor:
   test TKG-style bias, lock, and hybrid
                    ↓
6. Add SAM2/VideoMaMa/OmniMatte candidates and measured fusion
                    ↓
7. Optional dual-background solve if foreground consistency permits
                    ↓
8. When training is available: Packed RGB+A LoRA gates A-D
                    ↓
9. Only then consider AlphaHead/custom-VAE/alpha-aware architecture
```

## Decision table

| Observation | Correct next move |
|---|---|
| One-pass chroma animation already looks excellent | use it; no second generation needed |
| Reverse Ref2VA preserves subject and produces a clean plate | ship current implementation |
| Subject is preserved but plate is decorated or unstable | implement background bias/locking |
| Subject changes but direct neural matte is good | skip reverse Ref2VA for that asset |
| Chroma and one neural matte fail on different regions | retain both and use measured fusion |
| Two color passes produce identical foregrounds | test dual-background alpha solving |
| Zero-training ceiling remains too low | pursue packed RGB+A training |

## Validation requirements

Never judge alpha only over white. Composite every candidate over:

- white;
- black;
- 50% gray;
- bright red;
- bright green;
- checkerboard;
- at least one photographic background.

Inspect hair, fur, motion blur, halos, glow, smoke, subpixel details, RGB/alpha
silhouette mismatch, and frame-to-frame flicker. With ground truth, measure SAD,
MSE, gradient, connectivity, and temporal consistency.

## Where each part lives in this repository

| Concept | Location |
|---|---|
| Visual overview | [`site/index.html`](site/index.html) |
| Current implementation | [`../nodes.py`](../nodes.py), [`../h3_bg_remove/core.py`](../h3_bg_remove/core.py) |
| Headless workflow | [`../workflows/h3_reverse_ref2va_api.json`](../workflows/h3_reverse_ref2va_api.json) |
| Headless runner | [`../tools/run_comfy.py`](../tools/run_comfy.py) |
| Detailed current architecture | [`ARCHITECTURE.md`](ARCHITECTURE.md) |
| Test matrix and gates | [`EXPERIMENT_PLAN.md`](EXPERIMENT_PLAN.md) |
| Bias/lock sampler design | [`LATENT_LOCK.md`](LATENT_LOCK.md) |
| Neural matte contract | [`MATTING_INTEGRATION.md`](MATTING_INTEGRATION.md) |

## References

- [Official ComfyUI MiniMax H3 guide](https://docs.comfy.org/tutorials/video/minimax/minimax-h3)
- [Native ComfyUI H3 nodes](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy_extras/nodes_minimax_h3.py)
- [Official ComfyUI H3 R2V workflow](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/video_minimax_h3_r2v.json)
- [vLLM multi-video MiniMax H3 recipe](https://github.com/vllm-project/recipes/blob/main/models/MiniMaxAI/MiniMax-H3.yaml#L418-L485)
- [TKG-DM](https://arxiv.org/abs/2411.15580)
- [RePaint](https://arxiv.org/abs/2201.09865)
- [`h3-game-sprites`](https://github.com/gary149/h3-game-sprites)
