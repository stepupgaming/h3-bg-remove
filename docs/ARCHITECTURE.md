# Architecture

This document describes the implemented baseline. For the complete record of
reverse Ref2VA, TKG-style noise bias, hard background locking, neural matte
fusion, dual-color solving, and future packed RGB+A training, see
[`COMPLETE_CONCEPT.md`](COMPLETE_CONCEPT.md). For a visual version, open
[`site/index.html`](site/index.html).

## Goal

Expose one stable compiler contract:

```text
finished animation -> RGBA frame sequence
```

The backend can evolve without forcing the sprite/animation compiler to care:

```text
today:  reverse Ref2VA -> known chroma -> deterministic matte
later:  reverse Ref2VA -> latent background lock -> deterministic matte
future: native packed RGB+A H3 adapter
```

## Baseline data flow

```mermaid
flowchart TD
    A["Video 1: finished animation"] --> B["24 fps + 17k+5"]
    B --> C["Adaptive OKLab key choice"]
    C --> D["Video 2: static color plate"]
    B --> E["MiniMaxH3ReferenceToVideo"]
    D --> E
    E --> F["Decoded keyed RGB"]
    F --> G["Fractional chroma alpha"]
    G --> H["Optional matte fusion"]
    H --> I["Straight-alpha PNG sequence"]
```

The native ComfyUI H3 node accepts up to three reference videos through dynamic
inputs named `ref_videos.ref_video_0` through `ref_videos.ref_video_2`. They are
presented to H3 as `<Video 1>`, `<Video 2>`, and `<Video 3>` in that order. The
workflow connects:

| H3 label | Comfy input | Meaning |
|---|---|---|
| `<Video 1>` | `ref_videos.ref_video_0` | subject, identity, motion, timing, framing |
| `<Video 2>` | `ref_videos.ref_video_1` | exact target chroma plate |

Reference-video sockets accept an `IMAGE` frame batch, not a raw encoded video.
The graph therefore uses `LoadVideo -> GetVideoComponents` before the H3 node.

## Adaptive key selection

The selector does not look for the least-frequent exact RGB value. It:

1. samples colors across the full source clip;
2. optionally restricts samples to a supplied rough foreground mask;
3. converts the samples and each candidate to OKLab;
4. scores each candidate from a low-percentile distance to important subject
   colors;
5. chooses the farthest candidate and records it in the output manifest.

The low percentile rejects a key color used by a meaningful patch of clothing,
hair, magic, or props without allowing a handful of noisy pixels to veto it.

## Fractional alpha and spill recovery

For every decoded pixel `C` and known key color `K`, the chroma node computes an
OKLab distance and maps it through a smoothstep band:

```text
distance <= inner  -> alpha 0
distance >= outer  -> alpha 1
between            -> fractional alpha
```

At a genuine anti-aliased or motion-blurred boundary, H3 may produce:

```text
C = alpha * F + (1 - alpha) * K
```

Because `C`, `alpha`, and `K` are known, the node approximately recovers the
uncontaminated foreground color:

```text
F = (C - (1 - alpha) * K) / alpha
```

Recovery fades in only when alpha is numerically safe. This is more useful than
merely subtracting the green channel and can preserve partially covered hair,
fur, motion blur, smoke, or glow when H3 actually rendered them as a composite
against the plate.

## Matte fusion contract

External models only need to expose a Comfy `MASK` with shape `[T,H,W]`. Connect
up to three to **H3 Fuse Chroma + Neural Mattes**. Suggested roles:

| Signal | Best evidence |
|---|---|
| Chroma | easy interior/background pixels; fractional plate contribution |
| SAM2 tracker/matting | persistent subject silhouette and temporal identity |
| VideoMaMa | difficult hair/fur/soft boundaries |
| OmniMatteZero | effects, shadows, reflections, layered phenomena |

Weighted fusion is a baseline, not a claim that every model should contribute
equally. Save the individual masks during evaluation; otherwise a fused result
can conceal which component failed.

## Output contract

`H3SaveRGBASequence` writes straight-alpha PNG files and `manifest.json`:

```json
{
  "schema": "h3-bg-remove/rgba-sequence/v1",
  "frameCount": 124,
  "fps": 24.0,
  "width": 1344,
  "height": 768,
  "keyColor": "#00FF41",
  "alpha": "straight",
  "frames": ["frame_00000.png"]
}
```

The next compiler stage can select poses, trim transparent bounds, pack atlases,
or generate engine metadata without knowing how alpha was produced.

## Why the sampler modification is not in the default graph

The native Comfy H3 implementation stores references as conditioning blocks;
stock sampling operates on a nested audio/video latent. A correct background
lock needs to restore a noised version of the plate latent outside a tracked
subject mask at each sigma. Simply replacing the final decoded background is
not equivalent, and a generic KSampler hook that ignores H3's nested latent and
schedule could corrupt video or audio. The integration requirements are in
[LATENT_LOCK.md](LATENT_LOCK.md).
