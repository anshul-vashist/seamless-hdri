"""Write the example API workflows (run with any python).

flux_hdri_api.json     sentence -> seamless 360 FLUX.2 Klein panorama -> level horizon -> pole fix -> HDR + sun
                       -> preview (chrome / grey ball) -> EXR + Karma dome + lookdev scene
flux_hdri_ab_api.json  same seed, plain vs seamless, to compare the seam at the back of the dome
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def n(cls, title, **inputs):
    return {"class_type": cls, "_meta": {"title": title}, "inputs": inputs}


def loaders(w, scene, seed, width, height):
    w["1"] = n("UNETLoader", "Load FLUX.2 Klein 4B", unet_name="flux-2-klein-4b-fp8.safetensors",
               weight_dtype="default")
    w["2"] = n("CLIPLoader", "Load Qwen3 text encoder", clip_name="qwen_3_4b.safetensors", type="flux2")
    w["3"] = n("VAELoader", "Load FLUX.2 VAE", vae_name="flux2-vae.safetensors")
    w["4"] = n("VFXHdri_Prompt", "HDRI prompt", scene=scene, style="photographic hdri", extra="")
    w["5"] = n("CLIPTextEncode", "Encode prompt", text=["4", 0], clip=["2", 0])
    w["6"] = n("ConditioningZeroOut", "Empty negative", conditioning=["5", 0])
    w["9"] = n("Flux2Scheduler", "Schedule (4 steps, distilled)", steps=4, width=width, height=height)
    w["10"] = n("KSamplerSelect", "Sampler", sampler_name="euler")
    w["11"] = n("RandomNoise", "Seed", noise_seed=seed)
    w["12"] = n("EmptyFlux2LatentImage", "Empty 2:1 latent", width=width, height=height, batch_size=1)


def sample(w, model_ref, prefix):
    g, s = prefix + "0", prefix + "1"
    w[g] = n("CFGGuider", "Guider", model=model_ref, positive=["5", 0], negative=["6", 0], cfg=1.0)
    w[s] = n("SamplerCustomAdvanced", "Sample", noise=["11", 0], guider=[g, 0], sampler=["10", 0],
             sigmas=["9", 0], latent_image=["12", 0])
    return s


def main_workflow(scene="empty desert road at golden hour, low sun, clear sky", name="desert_road",
                  seed=7, width=2048, height=1024, sun_mode="auto", sun_ratio=6.0):
    w = {}
    loaders(w, scene, seed, width, height)
    w["7"] = n("VFXHdri_Seamless360Model", "Seamless 360 model", model=["1", 0], mode="blend", seed=0)
    s = sample(w, ["7", 0], "2")
    w["30"] = n("VFXHdri_Seamless360Decode", "Seamless 360 VAE decode", samples=[s, 0], vae=["3", 0], pad=4)
    w["35"] = n("VFXHdri_LevelHorizon", "Level horizon", image=["30", 0], mode="auto", horizon_elevation=0.0)
    w["31"] = n("VFXHdri_PoleFix", "Pole fix", image=["35", 0], softness=1.5, enable=True)
    w["32"] = n("VFXHdri_LdrToHdr", "LDR to HDR + sun", image=["31", 0], sun_mode=sun_mode,
                sun_ratio=sun_ratio, sun_radius=1.0, sun_azimuth=0.0, sun_elevation=35.0,
                highlight_ev=3.0, threshold=0.8, exposure_ev=0.0)
    w["33"] = n("VFXHdri_Preview", "Chrome / grey ball preview", hdri=["32", 0], width=1024)
    w["34"] = n("VFXHdri_Export", "Export EXR + Karma dome", hdri=["32", 0], name=name, subfolder="hdri",
                lookdev_scene=True, dome_rotate_y=0.0)
    w["40"] = n("SaveImage", "Save panorama (LDR)", images=["31", 0], filename_prefix=f"hdrigen/{name}_ldr")
    w["41"] = n("SaveImage", "Save back seam check", images=["31", 1], filename_prefix=f"hdrigen/{name}_offset")
    w["42"] = n("SaveImage", "Save preview panel", images=["33", 0], filename_prefix=f"hdrigen/{name}_panel")
    return w


def ab_workflow(scene="empty desert road at golden hour, low sun, clear sky", seed=7, width=2048, height=1024):
    w = {}
    loaders(w, scene, seed, width, height)
    plain = sample(w, ["1", 0], "2")
    w["7"] = n("VFXHdri_Seamless360Model", "Seamless 360 model", model=["1", 0], mode="blend", seed=0)
    seam = sample(w, ["7", 0], "5")
    w["30"] = n("VAEDecode", "Plain VAE decode", samples=[plain, 0], vae=["3", 0])
    w["31"] = n("VFXHdri_Seamless360Decode", "Seamless 360 VAE decode", samples=[seam, 0], vae=["3", 0], pad=4)
    w["32"] = n("VFXHdri_PoleFix", "Seam check plain (no fix)", image=["30", 0], softness=1.5, enable=False)
    w["33"] = n("VFXHdri_PoleFix", "Seam check seamless (no fix)", image=["31", 0], softness=1.5, enable=False)
    w["40"] = n("SaveImage", "Save plain offset", images=["32", 1], filename_prefix="hdrigen/ab_plain_offset")
    w["41"] = n("SaveImage", "Save seamless offset", images=["33", 1], filename_prefix="hdrigen/ab_seamless_offset")
    return w


if __name__ == "__main__":
    for fname, wf in (("flux_hdri_api.json", main_workflow()), ("flux_hdri_ab_api.json", ab_workflow())):
        with open(os.path.join(HERE, fname), "w", encoding="utf-8") as f:
            json.dump(wf, f, indent=2)
        print("wrote", fname)
