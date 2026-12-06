"""Model families: how to recognise a file, and the defaults the workflow builder needs.

A family with `loader` set has built-in example recipes (see recipes.py). Families without one
are still recognised, so LoRAs can be tied to their base model and saved workflows on the
machine can be offered as examples, but no workflow is generated for them.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Family:
    id: str
    label: str
    names: tuple[str, ...]                 # regexes over the lower-cased "folder/name"
    meta: tuple[str, ...] = ()             # regexes over base-model metadata / CivitAI baseModel
    loader: str = ""                       # "checkpoint" | "unet" | "" (no built-in recipe)
    clip_type: str = ""                    # CLIPLoader / DualCLIPLoader type
    text_encoders: tuple[str, ...] = ()    # one regex per encoder slot (two -> DualCLIPLoader)
    vae: str = ""                          # regex for the VAE file
    latent: str = "EmptyLatentImage"
    sampler: str = "ksampler"              # "ksampler" | "custom" (SamplerCustomAdvanced + CFGGuider)
    scheduler_node: str = ""               # custom sampler: the sigmas node
    shift_node: str = ""                   # ModelSamplingAuraFlow / ModelSamplingSD3
    shift: float = 0.0
    guidance: float = 0.0                  # FluxGuidance (flux1)
    steps: int = 20
    cfg: float = 7.0
    sampler_name: str = "euler"
    scheduler: str = "normal"
    size: int = 1024
    negative: str = ""
    edit: str = ""                         # "" | "reference_latent" | "qwen_edit_plus"
    modes: tuple[str, ...] = ("t2i", "i2i", "inpaint", "outpaint", "upscale")
    fast: dict = field(default_factory=dict)   # overrides when the file name says turbo/lightning/distilled
    prompting: str = ""


FAST = re.compile(r"turbo|lightning|hyper|lcm|distill|schnell|\d-?steps?\b|-\d+step|_\d+step")

FAMILIES: tuple[Family, ...] = (
    Family("flux2-klein", "FLUX.2 Klein", (r"flux[ ._-]?2.*klein", r"klein"), (r"flux[ ._-]?2.*klein", r"klein"),
           loader="unet", clip_type="flux2", text_encoders=(r"qwen[_-]?3[_-]?8b",), vae=r"flux2.*vae",
           latent="EmptyFlux2LatentImage", sampler="custom", scheduler_node="Flux2Scheduler",
           steps=4, cfg=1.0, sampler_name="euler", edit="reference_latent",
           modes=("t2i", "edit", "inpaint", "outpaint"),
           prompting="LLM text encoder: write prose (subject first, then action, setting, light, camera, "
                     "style), no weight syntax, no negative prompt at CFG 1."),
    Family("flux2", "FLUX.2", (r"flux[ ._-]?2",), (r"flux[ ._-]?2",)),
    Family("flux1", "FLUX.1", (r"flux[ ._-]?1", r"flux[_-](dev|schnell)", r"krea[_-]dev"), (r"flux[ ._-]?1", r"^flux$"),
           loader="unet", clip_type="flux", text_encoders=(r"clip_l", r"t5xxl"), vae=r"^vae/(ae|flux.*vae)",
           latent="EmptySD3LatentImage", guidance=3.5, steps=20, cfg=1.0, sampler_name="euler",
           scheduler="simple", modes=("t2i", "i2i", "inpaint", "outpaint", "upscale"),
           fast={"steps": 4}, prompting="T5 text encoder: natural sentences; no negative prompt (CFG 1, "
                                         "use FluxGuidance ~3.5)."),
    Family("qwen-image-2", "Qwen Image 2.x", (r"qwen[ _-]?image[ _-]?2", r"/qi2/", r"\bqi2\b"), (r"qwen[ _-]?image[ _-]?2",)),
    Family("qwen-image", "Qwen-Image", (r"qwen[ _-]?image",), (r"qwen[ _-]?image", r"^qwen$"),
           loader="unet", clip_type="qwen_image", text_encoders=(r"qwen[_-]?2\.5[_-]?vl",), vae=r"qwen[_-]?image.*vae",
           latent="EmptySD3LatentImage", shift_node="ModelSamplingAuraFlow", shift=3.1, steps=20, cfg=2.5,
           sampler_name="euler", scheduler="simple", negative=" ", edit="",
           fast={"steps": 8, "cfg": 1.0},
           prompting="Qwen2.5-VL text encoder: long descriptive prose; strong at rendering quoted text."),
    Family("z-image", "Z-Image", (r"z[ _-]?image", r"zimage", r"\bzit\b", r"intorealism"), (r"z[ _-]?image", r"zimage"),
           loader="unet", clip_type="lumina2", text_encoders=(r"qwen[_-]?3[_-]?4b",), vae=r"^vae/(ae|z[_-]?image.*)\.",
           latent="EmptySD3LatentImage", shift_node="ModelSamplingAuraFlow", shift=3.0, steps=8, cfg=1.0,
           sampler_name="res_multistep", scheduler="simple",
           prompting="Qwen3 text encoder: detailed prose; at CFG 1 the negative prompt has no effect."),
    Family("krea2", "Krea 2", (r"krea[ _-]?2",), (r"krea[ _-]?2",)),
    Family("minimax-h3", "MiniMax H3", (r"minimax[ _-]?h3", r"\bh3\b"), (r"minimax",)),
    Family("ming-image", "Ming Image", (r"ming[ _-]?image",), (r"ming",)),
    Family("moss-image", "MOSS-Image", (r"moss[ _-]?image",), (r"moss",)),
    Family("boogu", "Boogu", (r"boogu",), (r"boogu",)),
    Family("wan", "Wan", (r"\bwan[ _-]?2", r"wan2"), (r"\bwan",)),
    Family("ltx", "LTX Video", (r"ltx",), (r"ltx",)),
    Family("hunyuan", "HunyuanVideo / Hunyuan Image", (r"hunyuan",), (r"hunyuan",)),
    Family("sd3", "Stable Diffusion 3.x", (r"sd3", r"stable[ _-]?diffusion[ _-]?3"), (r"sd[ _-]?3",)),
    Family("sdxl", "SDXL", (r"sdxl", r"sd_xl", r"xl[_-]base", r"pony", r"illustrious", r"noobai", r"\bxl\b"),
           (r"sdxl", r"sd_xl", r"pony", r"illustrious", r"noobai"),
           loader="checkpoint", latent="EmptyLatentImage", steps=30, cfg=6.0, sampler_name="dpmpp_2m",
           scheduler="karras", negative="blurry, low quality, watermark, text, deformed",
           fast={"steps": 8, "cfg": 2.0, "sampler_name": "dpmpp_sde"},
           prompting="CLIP encoders: short comma-separated phrases or tags (75-token chunks); weights like "
                     "(word:1.2) work; use a negative prompt."),
    Family("sd15", "Stable Diffusion 1.5", (r"sd[ _-]?1\.?5", r"v1-5", r"sd15"), (r"sd[ _-]?1", r"sd_v1", r"stable-diffusion-v1"),
           loader="checkpoint", latent="EmptyLatentImage", size=512, steps=25, cfg=7.0, sampler_name="dpmpp_2m",
           scheduler="karras", negative="blurry, low quality, watermark, text, deformed",
           prompting="CLIP-L encoder: tags or short phrases; weights like (word:1.2) work; use a negative prompt."),
)
BY_ID = {f.id: f for f in FAMILIES}

# Strings found in LoRA metadata (ss_base_model_version, modelspec.architecture) and CivitAI's
# baseModel. Checked before file names because they are written by the trainer.
_META_KEYS = ("ss_base_model_version", "modelspec.architecture", "base_model", "baseModel", "ss_sd_model_name")


def detect(item: str, meta: dict | None = None, civitai_base: str = "") -> Family | None:
    meta = meta or {}
    probes = [str(meta.get(k) or "") for k in _META_KEYS] + [civitai_base or ""]
    for probe in probes:
        p = probe.lower().strip()
        if not p:
            continue
        for fam in FAMILIES:
            if any(re.search(rx, p) for rx in fam.meta):
                return fam
    name = item.lower()
    for fam in FAMILIES:
        if any(re.search(rx, name) for rx in fam.names):
            return fam
    return None


def is_fast(item: str) -> bool:
    return bool(FAST.search(item.lower()))


def settings_for(fam: Family, item: str) -> dict:
    s = {"steps": fam.steps, "cfg": fam.cfg, "sampler_name": fam.sampler_name,
         "scheduler": fam.scheduler_node or fam.scheduler,
         "size": fam.size}
    lname = item.lower()
    if fam.fast and is_fast(lname):
        s.update(fam.fast)
    m = re.search(r"(\d+)[ _-]?steps?\b", lname)
    if m and 1 <= int(m.group(1)) <= 50:
        s["steps"] = int(m.group(1))
    if fam.id == "flux2-klein" and "base" in lname:
        s.update(steps=30, cfg=4.0)
    return s
