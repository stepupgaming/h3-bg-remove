# Matting integration

The chroma result changes neural matting from a rescue operation on an arbitrary
environment into a refinement operation on a known plate.

## Comfy contract

Any integration only needs to produce a Comfy `MASK` batch aligned to the keyed
H3 frames:

```text
[T, H, W], float32, 0=background, 1=foreground
```

Connect it to `matte_1`, `matte_2`, or `matte_3` on **H3 Fuse Chroma + Neural
Mattes**. The node resizes temporal/spatial dimensions if required, but upstream
models should ideally operate on the exact decoded frame batch.

## Suggested routing

```mermaid
flowchart TD
    A["Keyed H3 frames"] --> B["Chroma alpha"]
    A --> C["VideoMaMa or SAM matting"]
    A --> D["OmniMatteZero"]
    B --> E["Matte fusion"]
    C --> E
    D --> E
    E --> F["RGBA + validation"]
```

Start with chroma plus only one neural model. Save every candidate mask. Add a
third signal only when it fixes a measured failure class.

| Failure | First model to test |
|---|---|
| silhouette/identity flicker | SAM2 tracking or SAM-based video matting |
| hair, fur, blur, transparent fabric | VideoMaMa |
| cast shadow, reflection, smoke, glow layer | OmniMatteZero |

## Alpha orientation

Some Comfy nodes expose an inverted background mask. Verify orientation over
the six validation backgrounds before fusion. A subject that disappears on the
checkerboard almost always indicates a mask-direction or range mismatch, not a
need for different fusion weights.
