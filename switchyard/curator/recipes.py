"""Example ComfyUI workflows (API format) built from a family's defaults, checked against /object_info.

`build()` returns {mode: Recipe}. Each recipe is validated against the running ComfyUI's
node schemas: unknown node classes or invalid choices drop the recipe (the reason is kept), and
required widget inputs the builder did not set are filled with the node's own defaults, so a
recipe keeps working when a node grows a new option.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .families import Family, settings_for

MODES = {
    "t2i": "Text to image",
    "i2i": "Image to image (restyle / vary an input image)",
    "edit": "Edit by instruction (reference image + prompt)",
    "inpaint": "Inpaint (regenerate the masked area)",
    "outpaint": "Outpaint (extend the canvas)",
    "upscale": "Upscale / refine",
    "lora": "Text to image with this LoRA",
}
# Inputs that carry links rather than widget values (ComfyUI types are upper-case).
_LINK = re.compile(r"^[A-Z][A-Z0-9_]*$")
_WIDGET_TYPES = {"INT", "FLOAT", "STRING", "BOOLEAN", "COMBO"}


@dataclass
class Recipe:
    mode: str
    title: str
    prompt: dict                     # API-format graph {id: {class_type, inputs, _meta}}
    chain: str                       # human-readable node chain
    notes: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems


class Graph:
    def __init__(self):
        self.nodes: dict[str, dict] = {}

    def add(self, cls: str, title: str = "", **inputs) -> str:
        nid = str(len(self.nodes) + 1)
        self.nodes[nid] = {"class_type": cls, "inputs": inputs, "_meta": {"title": title or cls}}
        return nid

    def chain(self) -> str:
        parts = []
        for node in self.nodes.values():
            vals = [f"{k}={v}" for k, v in node["inputs"].items()
                    if not isinstance(v, list) and k not in ("text", "filename_prefix", "image", "seed", "noise_seed")
                    and not (isinstance(v, str) and len(v) > 60)]
            parts.append(node["class_type"] + (f"({', '.join(vals)})" if vals else ""))
        return " → ".join(parts)


def _out(nid: str, idx: int = 0) -> list:
    return [nid, idx]


def _pick(rx: str, files: list[str]) -> str | None:
    if not rx:
        return None
    hits = [f for f in files if re.search(rx, f.lower())]
    # Prefer the plainest build when several match (fp16/bf16/int8 before fp4/gguf variants).
    hits.sort(key=lambda f: (f.endswith(".gguf"), "fp4" in f.lower(), len(f)))
    return hits[0] if hits else None


def companions(fam: Family, inventory: dict[str, list[str]]) -> dict:
    """The text encoder(s) and VAE a family needs, from what is installed ("" when missing)."""
    te_pool = inventory.get("text_encoders", []) + inventory.get("clip", [])
    tes = [_pick(rx, [f"text_encoders/{x}" for x in te_pool]) for rx in fam.text_encoders]
    vae = _pick(fam.vae, [f"vae/{x}" for x in inventory.get("vae", [])])
    return {"text_encoders": [t.split("/", 1)[1] if t else "" for t in tes],
            "vae": vae.split("/", 1)[1] if vae else ""}


def base_models(fam: Family, inventory: dict[str, list[str]], exclude: str = "") -> list[str]:
    """Installed base-model files of a family ("folder/name")."""
    from .families import detect
    out = []
    folders = ("checkpoints",) if fam.loader == "checkpoint" else ("diffusion_models", "unet")
    for folder in folders:
        for name in inventory.get(folder, []):
            item = f"{folder}/{name}"
            if item != exclude and not name.endswith(".gguf") and (d := detect(item)) and d.id == fam.id:
                out.append(item)
    return out


def build(fam: Family, model_item: str, inventory: dict[str, list[str]], *, lora: str = "",
          lora_strength: float = 1.0, trigger: str = "", upscaler: str = "") -> dict[str, Recipe]:
    """Recipes for one model file (or for a LoRA on top of `model_item`)."""
    if not fam.loader or model_item.endswith(".gguf"):
        return {}
    comp = companions(fam, inventory)
    missing = []
    if fam.loader == "unet":
        missing += [f"text encoder matching /{rx}/" for rx, te in zip(fam.text_encoders, comp["text_encoders"]) if not te]
        if not comp["vae"]:
            missing.append(f"VAE matching /{fam.vae}/")
    s = settings_for(fam, model_item)
    prompt_hint = (f"{trigger}, " if trigger else "") + "a red fox sitting in fresh snow at sunrise, soft warm side light"
    out: dict[str, Recipe] = {}
    modes = list(fam.modes)
    if lora:
        modes = ["lora"] + [m for m in modes if m in ("i2i", "edit", "inpaint")]
    for mode in modes:
        r = _recipe(fam, mode, model_item.split("/", 1)[1], comp, s, prompt_hint, lora, lora_strength, upscaler)
        if r is None:
            continue
        r.problems += [f"not installed: {m}" for m in missing]
        out[mode] = r
    return out


def _recipe(fam, mode, model_name, comp, s, text, lora, lora_strength, upscaler) -> Recipe | None:
    if mode == "edit" and not fam.edit:
        return None
    if mode == "upscale" and fam.sampler == "custom":
        return None
    g = Graph()
    notes: list[str] = []
    size = s["size"]
    # Model, CLIP, VAE --------------------------------------------------------------
    if fam.loader == "checkpoint":
        ck = g.add("CheckpointLoaderSimple", "Load checkpoint", ckpt_name=model_name)
        model, clip, vae = _out(ck, 0), _out(ck, 1), _out(ck, 2)
    else:
        un = g.add("UNETLoader", "Load diffusion model", unet_name=model_name, weight_dtype="default")
        model = _out(un)
        tes = comp["text_encoders"]
        if len(tes) == 2:
            cl = g.add("DualCLIPLoader", "Load text encoders", clip_name1=tes[0], clip_name2=tes[1], type=fam.clip_type)
        else:
            cl = g.add("CLIPLoader", "Load text encoder", clip_name=tes[0] if tes else "", type=fam.clip_type)
        clip = _out(cl)
        vae = _out(g.add("VAELoader", "Load VAE", vae_name=comp["vae"]))
    if lora:
        if fam.loader == "checkpoint":
            ll = g.add("LoraLoader", "LoRA", model=model, clip=clip, lora_name=lora,
                       strength_model=lora_strength, strength_clip=lora_strength)
            model, clip = _out(ll, 0), _out(ll, 1)
        else:
            model = _out(g.add("LoraLoaderModelOnly", "LoRA", model=model, lora_name=lora, strength_model=lora_strength))
    if fam.shift_node:
        model = _out(g.add(fam.shift_node, "Model sampling shift", model=model, shift=fam.shift))
    # Prompt ---------------------------------------------------------------------
    edit_text = "Change the season to autumn: orange leaves on the ground. Keep the subject, pose and framing unchanged."
    inpaint_text = text if mode not in ("inpaint", "outpaint") else (
        "a seamless continuation of the surrounding scene, matching light and perspective")
    pos_text = edit_text if mode == "edit" else inpaint_text
    image = None
    if mode in ("i2i", "edit", "inpaint", "outpaint", "upscale"):
        li = g.add("LoadImage", "Input image (mask: paint it in the mask editor)" if mode == "inpaint" else "Input image",
                   image="input.png")
        image, mask = _out(li, 0), _out(li, 1)
    if mode == "edit" and fam.edit == "qwen_edit_plus":
        scaled = _out(g.add("ImageScaleToTotalPixels", "Scale to ~1 MP", image=image, upscale_method="lanczos", megapixels=1.0))
        pos = _out(g.add("TextEncodeQwenImageEditPlus", "Instruction", clip=clip, prompt=pos_text, vae=vae, image1=scaled))
        neg = _out(g.add("TextEncodeQwenImageEditPlus", "Negative", clip=clip, prompt=fam.negative, vae=vae, image1=scaled))
    else:
        pos = _out(g.add("CLIPTextEncode", "Prompt", clip=clip, text=pos_text))
        neg = _out(g.add("CLIPTextEncode", "Negative prompt", clip=clip, text=fam.negative))
    if fam.guidance:
        pos = _out(g.add("FluxGuidance", "Guidance", conditioning=pos, guidance=fam.guidance))
    # Latent -----------------------------------------------------------------------
    denoise = 1.0
    if mode in ("t2i", "lora"):
        latent = _out(g.add(fam.latent, "Empty latent", width=size, height=size, batch_size=1))
    elif mode == "edit":
        scaled = _out(g.add("ImageScaleToTotalPixels", "Scale to ~1 MP", image=image, upscale_method="lanczos", megapixels=1.0)) \
            if fam.edit == "reference_latent" else scaled
        enc = _out(g.add("VAEEncode", "Encode reference", pixels=scaled, vae=vae))
        if fam.edit == "reference_latent":
            pos = _out(g.add("ReferenceLatent", "Attach reference", conditioning=pos, latent=enc))
            neg = _out(g.add("ReferenceLatent", "Attach reference (negative)", conditioning=neg, latent=enc))
            latent = _out(g.add(fam.latent, "Empty latent", width=size, height=size, batch_size=1))
            notes.append("Up to four references: chain more VAEEncode → ReferenceLatent pairs.")
        else:
            latent = enc
    elif mode == "i2i":
        scaled = _out(g.add("ImageScaleToTotalPixels", "Scale", image=image, upscale_method="lanczos",
                            megapixels=round(size * size / 1e6, 2)))
        latent = _out(g.add("VAEEncode", "Encode", pixels=scaled, vae=vae))
        denoise = 0.6
        notes.append("denoise 0.3–0.5 keeps the composition; 0.6–0.8 restyles more.")
    elif mode in ("inpaint", "outpaint"):
        if mode == "outpaint":
            pad = g.add("ImagePadForOutpaint", "Extend canvas", image=image, left=0, top=0, right=256, bottom=0, feathering=40)
            image, mask = _out(pad, 0), _out(pad, 1)
            notes.append("Set the left/top/right/bottom padding to the direction you want to extend.")
        else:
            notes.append("Paint the mask on the input image (right-click → Open in MaskEditor).")
        imc = g.add("InpaintModelConditioning", "Inpaint conditioning", positive=pos, negative=neg, vae=vae,
                    pixels=image, mask=mask, noise_mask=True)
        pos, neg, latent = _out(imc, 0), _out(imc, 1), _out(imc, 2)
    else:  # upscale: optional pixel upscaler, then a low-denoise pass
        if upscaler:
            um = g.add("UpscaleModelLoader", "Upscale model", model_name=upscaler)
            image = _out(g.add("ImageUpscaleWithModel", "Upscale", upscale_model=_out(um), image=image))
        image = _out(g.add("ImageScaleToTotalPixels", "Target size", image=image, upscale_method="lanczos",
                           megapixels=round(min(4.0, size * size * 4 / 1e6), 2)))
        latent = _out(g.add("VAEEncode", "Encode", pixels=image, vae=vae))
        denoise = 0.3
        notes.append("denoise 0.2–0.35 adds detail without changing content.")
    # Sampler -------------------------------------------------------------------------
    if fam.sampler == "custom":
        noise = g.add("RandomNoise", "Noise", noise_seed=0)
        guider = g.add("CFGGuider", "Guider", model=model, positive=pos, negative=neg, cfg=s["cfg"])
        sampler = g.add("KSamplerSelect", "Sampler", sampler_name=s["sampler_name"])
        sigmas = g.add(fam.scheduler_node, "Scheduler", steps=s["steps"], width=size, height=size)
        samples = _out(g.add("SamplerCustomAdvanced", "Sample", noise=_out(noise), guider=_out(guider),
                             sampler=_out(sampler), sigmas=_out(sigmas), latent_image=latent))
    else:
        samples = _out(g.add("KSampler", "Sample", model=model, seed=0, steps=s["steps"], cfg=s["cfg"],
                             sampler_name=s["sampler_name"], scheduler=s["scheduler"], positive=pos,
                             negative=neg, latent_image=latent, denoise=denoise))
    img = _out(g.add("VAEDecode", "Decode", samples=samples, vae=vae))
    g.add("SaveImage", "Save", images=img, filename_prefix=f"curator/{mode}")
    return Recipe(mode=mode, title=MODES[mode], prompt=g.nodes, chain=g.chain(), notes=notes)


def upscaler_recipe(name: str) -> Recipe:
    g = Graph()
    li = g.add("LoadImage", "Input image", image="input.png")
    um = g.add("UpscaleModelLoader", "Upscale model", model_name=name)
    up = g.add("ImageUpscaleWithModel", "Upscale", upscale_model=_out(um), image=_out(li))
    g.add("SaveImage", "Save", images=_out(up), filename_prefix="curator/upscale")
    return Recipe(mode="upscale", title="Upscale with a pixel model", prompt=g.nodes, chain=g.chain(),
                  notes=["Follow with a low-denoise diffusion pass (0.2–0.35) to add real detail."])


# ------------------------------------------------------------------ validation
def _spec(info: dict, cls: str) -> dict | None:
    node = info.get(cls)
    if not isinstance(node, dict):
        return None
    inp = node.get("input") or {}
    return {"required": inp.get("required") or {}, "optional": inp.get("optional") or {}}


def _options(spec) -> list | None:
    if not isinstance(spec, (list, tuple)) or not spec:
        return None
    if isinstance(spec[0], list):
        return spec[0]
    if spec[0] == "COMBO" and len(spec) > 1 and isinstance(spec[1], dict):
        return spec[1].get("options")
    return None


def _default(spec):
    opts = _options(spec)
    extra = spec[1] if isinstance(spec, (list, tuple)) and len(spec) > 1 and isinstance(spec[1], dict) else {}
    if "default" in extra:
        return extra["default"]
    if opts:
        return opts[0]
    return {"INT": 0, "FLOAT": 0.0, "STRING": "", "BOOLEAN": False}.get(spec[0] if spec else "", None)


def validate(recipe: Recipe, info: dict | None) -> Recipe:
    """Check a recipe against ComfyUI's /object_info, filling defaults. Without info, mark it unverified."""
    if not info:
        recipe.notes.append("Not checked against this ComfyUI's nodes (object_info unavailable).")
        return recipe
    for nid, node in recipe.prompt.items():
        cls = node["class_type"]
        spec = _spec(info, cls)
        if spec is None:
            recipe.problems.append(f"node {cls} is not installed")
            continue
        known = {**spec["optional"], **spec["required"]}
        for key in list(node["inputs"]):
            if key not in known:
                del node["inputs"][key]  # the node dropped this input; leave it out
                continue
            val, opts = node["inputs"][key], _options(known[key])
            if cls == "LoadImage" and key == "image":
                continue  # a placeholder; the user picks their own image
            if opts is not None and not isinstance(val, list) and val not in opts:
                if key in ("clip_name", "clip_name1", "clip_name2", "vae_name", "unet_name", "ckpt_name",
                           "lora_name", "model_name"):
                    recipe.problems.append(f"{cls}.{key}: {val!r} is not in ComfyUI's list")
                elif opts:
                    recipe.problems.append(f"{cls}.{key}: {val!r} is not a valid choice")
        for key, sp in spec["required"].items():
            if key in node["inputs"]:
                continue
            kind = sp[0] if isinstance(sp, (list, tuple)) and sp else None
            if isinstance(kind, list) or kind in _WIDGET_TYPES or (isinstance(kind, str) and not _LINK.match(kind)):
                node["inputs"][key] = _default(sp)
            else:
                recipe.problems.append(f"{cls}: required input {key} ({kind}) is not connected")
    return recipe
