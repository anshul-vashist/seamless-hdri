# VFX HDRIGen: a sentence in, a lighting-ready HDRI out

**Problem.** Lookdev and previs artists spend real time hunting for an HDRI that
fits a shot's mood ("golden-hour desert road", "overcast container yard").
Stock libraries rarely match, and shooting one means a trip on location.

**What this does.** It's a ComfyUI node pack that turns a sentence into:
- a 360° equirectangular HDRI as a float EXR, seamless left to right;
- a sun found automatically, with its strength set by a physical sun-vs-sky ratio;
- a Houdini 22 script that builds a Karma dome light plus a one-click lookdev
  scene (grey ball, chrome ball, ground, camera and Karma render settings).

It runs locally on FLUX.2 Klein 4B, in about 40 s per 2048×1024 HDRI on a 10 GB RTX 3080.

```
HDRI Prompt -> FLUX.2 Klein + Seamless 360 Model -> Seamless 360 VAE Decode
  -> Level Horizon -> Pole Fix -> LDR to HDR (Sun) -> HDRI Preview / Export HDRI (Houdini Karma)
```

## Nodes (category `VFX/HDRIGen`)

| Node | What it does |
|---|---|
| HDRI Prompt | Wraps a scene description in an equirect panorama prompt. |
| Seamless 360 Model | Wraps the model call: every step runs at shift 0 and at W/2, blended by a window that is zero within W/8 of each call's own edge. No pixel is ever predicted at an edge, so the back of the dome is seamless by construction (2× cost). |
| Seamless 360 VAE Decode | Decodes with wrap-around context, so the decoder adds no seam. |
| Level Horizon | Generated panoramas drop the horizon below the middle row (measured: −17.5°, −11.3°, −5.5°). This node finds the sky/ground line (fastest change of row-mean luminance and blueness) and remaps rows so the line sits at 0°, keeping the poles in place. It has auto, manual and off modes. |
| Pole Fix | Low-passes each row around its circle with a cutoff proportional to cos(latitude). Detail the sphere can't carry near the zenith or nadir is removed, so there's no pinch. The equator is untouched, and row means and the wrap are kept exactly. |
| LDR to HDR (Sun) | Linearises the image and lifts clipped highlights by `highlight_ev`. It then finds the sun, or takes it manually, and adds a sun disc whose **direct normal irradiance is `sun_ratio` × the diffuse horizontal irradiance** (DNI/DHI: clear day ~6–10, golden hour ~4–8, hazy 1–3). |
| HDRI Preview (Balls) | Shows the panorama (sun ringed), the same at −4 and −8 EV (what survives is real range), and a chrome ball plus an 18% grey ball. Grey-ball irradiance is an exact cosine integral, not SH9, so a small, intense sun gives a correct terminator. |
| Export HDRI (Houdini Karma) | Writes the float32 EXR, the preview, a tone-mapped LDR, a manifest (sun, irradiance, dynamic range, conventions) and `<name>_houdini_dome.py`. |

### How the sun is found
Snow, white cloud and horizon haze are as bright as a sun in an LDR image, and
a generated sun isn't always clipped, so brightness decides nothing. A sun leaves
two marks a bright surface doesn't:

- **Aureole.** The sky keeps darkening far out: mean sky luminance 8–12° away
  minus 40–60° away. Measured: suns 0.21–0.27, snow ≤ 0.12, overcast ≤ 0.05.
  The threshold is 0.15.
- **Standout.** The sun is brighter than the sky at its own elevation 20–40° to
  either side. A glowing horizon band isn't.

The candidates are the local luminance maxima. The sun is the candidate with the
highest aureole × standout score, if its aureole is ≥ 0.15 and its score is ≥ 0.01.
Otherwise the image is treated as sunless.

### Conventions
- **Equirect layout.** Elevation is +90° at the top row and 0° at the middle row.
  Azimuth is 0° at the image centre, −180° at the left edge and +180° at the right edge.
- **Orientation.** Y is up, and the image centre faces −Z.
- **Pixel area.** Pixel solid angles are exact, so a sum over the image is 4π.
- **What USD fixes.** USD fixes only a dome light's pole axis, not which way the
  image centre faces, so the export exposes `dome_rotate_y`.

## Measured results (RTX 3080 10 GB, 2048×1024, 4 steps)

| Scene | Time | Horizon found | Sun | Back seam (worst band) | Range |
|---|---|---|---|---|---|
| desert road, golden hour | 44 s | −17.5° → 0° | az −11.2°, el 3.4° (by eye −11.8°, 1.9°) | 3.6% (ok) | 20.4 stops |
| overcast container yard | 38 s | −5.5° → 0° | none (correct) | 3.7% (ok) | 7.8 stops |
| alpine lake, midday | 38 s | −11.3° → 0° | az 79.0°, el 61.8° (by eye ~79°, ~61°) | 12.1% (ok) | 21.5 stops |

**Same seed, plain vs seamless** (desert road, wrap scored in 4 latitude bands):
- **Plain:** the step test is at the 0.0 percentile in every band, and structure is
  0.2% and 0.0% in the ground bands. It's a visible seam: the sky colour jumps and the
  road breaks.
- **Seamless:** the worst band is 1.9%, and no seam is visible at 4× zoom.

## Validation
- **`tests/test_hdrigen.py`: 20/20.**
  - Geometry: solid angle sums to 4π.
  - Seamless wrapper: the 360 blend equals a model that truly wraps (6e-8).
  - Pole fix: pole energy above the sphere's limit drops to 1e-4, equator detail
    changes by 0.9%, and row means are kept.
  - Seam check: the back-seam check passes a clean sky and flags a colour step
    and a broken shape.
  - Horizon: a horizon dropped to −12° is found (−12.3°) and levelled (+0.4°).
  - Sun: the sun is found next to a clipped snow patch, and snow alone or an
    overcast sky gives no sun.
  - Sun energy: DNI/DHI is exact at 1°, 35° and 70°.
  - Irradiance: a uniform sky gives E = πL to 0.12%, and fast irradiance is within
    2% of a full-resolution integral.
  - Preview balls: the chrome and grey balls match the analytic values.
  - Files: the EXR round trip is exact above 1, the Houdini script executes, and
    the nodes run end to end.
- **`tests/verify_houdini_dome.py` (hython 22): 9/9 on every export.**
  - The script builds with no node errors.
  - The USD `DomeLight_1` carries the EXR, lat-long.
  - The balls and ground are bound to their materials, and the camera is wired
    into the Karma render settings.
  - Houdini reads the EXR at the exported size, and OpenImageIO's peak luminance
    equals the manifest's (8797.834 = 8797.834).

## Honest limits
- **Reconstructed, not measured.** The HDR values are reconstructed: lifted
  highlights plus a sun at a chosen DNI/DHI. The sun-to-sky balance is a
  physically meaningful setting, not a measurement of a real place. That's fine
  for lookdev and previs, but it isn't a substitute for an on-set HDRI in final
  light matching.
- **Sun detector calibration.** It's calibrated on a handful of images. Low suns
  with clipped glow read about 1.5° high. **Known failure:** with a low, setting
  sun that brightens the whole horizon, a white cloud in clear blue sky can
  out-score the sun (seen on a "rolling hills, late afternoon" panorama: a cloud
  at az 87° was chosen over the sun at az −96°, el 4°). Always check the red
  ring in the preview, and use `sun_mode = manual` to override.
- **Azimuth not render-checked.** Karma can't render headless on this machine, so
  the image-centre-faces-−Z convention is checked structurally, not in a render.
  Check one render and set `dome_rotate_y` if needed.
- **2K output.** Output is 2048×1024, while production HDRIs are often 8–16K.
  There's no upscaling path yet.
- **Horizon levelling needs a horizon.** It assumes a visible sky/ground line, so
  use `manual` or `off` for interiors and dense forest. Interiors haven't been tested.
- **No parallax.** The ground is a painted backdrop: there's no parallax and no
  known camera height.

## Run
1. Load `workflows/flux_hdri_api.json` (it needs the FLUX.2 Klein 4B fp8, qwen_3_4b
   and flux2-vae models), set the scene text and seed, and press Run.
2. Run the exported script in Houdini 22: open
   `output/hdri/<name>/<name>_houdini_dome.py` in Windows > Python Source Editor,
   or run it with hython.

To run the tests:

```
venv\Scripts\python.exe custom_nodes\vfx_hdrigen\tests\test_hdrigen.py
hython custom_nodes\vfx_hdrigen\tests\verify_houdini_dome.py output\hdri\<name>
```
