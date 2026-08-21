# Latent background lock (planned experiment)

This is the next experiment only if vanilla reverse Ref2VA preserves the subject
but fails to keep Video 2 perfectly flat.

## Intended operation

1. create the exact solid-color plate at output length and resolution;
2. encode it through the existing H3 video VAE to obtain `z_key`;
3. obtain a coarse tracked subject mask and dilate it generously;
4. convert the pixel mask to the H3 latent/time layout;
5. during every denoising step, restore the correctly noised plate latent outside
   the allowed subject region;
6. leave the audio member of H3's nested latent untouched.

Conceptually:

```python
# M=1 is the generously dilated region H3 may generate.
# known_at_sigma must be z_key noised to the CURRENT sigma, not clean z_key.
video_x = M * generated_video_x + (1.0 - M) * known_at_sigma
```

## Critical constraints

- H3 Comfy sampling uses a nested latent containing video and audio. Only the
  `[B,24,T,H,W]` video tensor may be spatially blended.
- The mask's temporal mapping must respect H3's nontrivial pixel-frame to latent
  token layout, not assume one latent slice per pixel frame.
- Restoring a clean VAE latent at every noisy step is wrong. The known region
  must follow the current scheduler sigma, as in diffusion inpainting.
- A hard mask at the subject boundary can amputate hair, cloth, smoke, or fast
  motion. The tracked mask is a safe generation region, not the final alpha.
- The same key color used by the semantic Video 2 reference, VAE plate latent,
  and final decoder must be recorded in one manifest.

## Proposed implementation boundary

Add a model/sampler patch node after `MiniMaxH3SigmaShift`:

```text
UNETLoader
  -> MiniMaxH3SigmaShift
  -> H3ChromaBackgroundLock (experimental)
  -> BasicGuider / BasicScheduler / SamplerCustomAdvanced
```

The patch node should accept:

```text
MODEL
VAE
plate IMAGE batch
safe-region MASK batch
```

and produce a cloned `MODEL` whose sampling hook modifies only the video member.
It must be tested first on a tiny clip with a static synthetic mask and with
audio disabled/ignored in validation.

## Noise-bias mode

TKG-DM shows that channel-mean manipulation of initial noise can encourage a
chosen chroma background without training. H3 uses a 24-channel video latent, so
published Stable Diffusion channel shifts cannot be copied directly. Calibrate a
color vector instead:

```python
z_key = vae.encode(solid_key_video)
mu_key = z_key.mean(dim=(2, 3, 4), keepdim=True)
noise_video = noise_video + strength * (1.0 - M) * normalized(mu_key)
```

This is an experimental starting point, not a validated formula. Run it as a
separate `bias` mode and compare it against prompt-only and hard-lock outputs.

## Why this document contains no fake drop-in patch

The public DiffSynth retake path demonstrates masked latent restoration, while
native Comfy H3 uses a different nested-latent sampler implementation. A patch
written against the wrong hook could appear to run while corrupting the video,
audio, or sigma semantics. The baseline in this repo is runnable; latent locking
should be added only against the exact Comfy revision actually used for H3.

References:

- [TKG-DM](https://arxiv.org/abs/2411.15580)
- [RePaint](https://arxiv.org/abs/2201.09865)
- [Native Comfy H3 nodes](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy_extras/nodes_minimax_h3.py)
- [DiffSynth H3 pipeline](https://github.com/modelscope/DiffSynth-Studio/blob/main/diffsynth/pipelines/minimax_h3_audio_video.py)
