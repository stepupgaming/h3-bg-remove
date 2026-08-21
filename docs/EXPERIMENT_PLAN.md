# Experiment plan

The purpose of v0 is to decide whether reverse Ref2VA is useful before spending
time on sampler surgery.

## Fixed inputs

Start with 6-10 short, finished animations at 24 fps:

- a clean hard-surface character;
- hair or fur;
- fast limb motion and motion blur;
- flowing cloth;
- smoke, glow, or particles;
- a subject whose palette contains ordinary chroma green;
- a scene with a visually complicated original background.

Keep the source animation, output resolution, length, seed, sampler, scheduler,
and step count fixed within each comparison.

## Pass matrix

| Pass | Video references | Purpose |
|---|---|---|
| P0 | Video 1 only, prompt requests flat color | prompt-only baseline |
| P1 | Video 1 + fixed green Video 2 | simplest inversion of the multi-video demo |
| P2 | Video 1 + adaptive Video 2 | avoid subject/key collisions |
| P3 | best of P1/P2 + direct neural matte on result | practical current pipeline |
| D0 | no second H3 pass; neural matte original | preservation control |

Do not add latent bias or hard lock until P1/P2 show that H3 preserves the
character but fails mainly by decorating or contaminating the plate.

## Required comparisons

For each output, save:

- source video;
- keyed H3 output;
- chroma alpha;
- each neural alpha separately;
- fused alpha;
- RGBA over black, white, 50% gray, red, green, checkerboard, and a photo;
- same-seed source/output difference frames.

## Decision gates

### Gate A — preservation

Pass when identity, silhouette, pose timing, camera framing, and important
secondary motion remain usable. A beautiful matte is irrelevant if the second
generation changes the animation.

Recommended measurements:

- optical-flow-warped LPIPS or SSIM on the subject crop;
- tracked landmark/pose drift;
- silhouette IoU after coarse segmentation;
- manual animation review at full speed and frame stepping.

### Gate B — plate quality

Pass when the background is sufficiently uniform for soft keying. Measure
background color standard deviation outside a generously dilated subject mask,
the share of pixels within the chroma inner threshold, and temporal flicker.

### Gate C — matte quality

If ground-truth alpha is available, use SAD, MSE, gradient, connectivity, and a
temporal consistency metric. Without ground truth, adversarial background
composites and edge flicker are the minimum acceptable review.

## Outcome interpretation

| Observed result | Next action |
|---|---|
| Character stable, plate clean | ship the baseline; avoid sampler work |
| Character stable, plate decorated/uneven | prototype latent background lock |
| Character changed, direct neural matte acceptable | use direct matting |
| Character changed, direct matte poor | stronger preservation or future native RGB+A training |

## Two-color variant

A green pass and magenta pass can theoretically solve for alpha from two known
backgrounds. Do not enable this by default: generative passes are not guaranteed
to produce pixel-identical foregrounds when the background reference changes.
Only test it after measuring same-seed subject stability, and align the two
outputs with flow before attempting the dual-background solve.
