"""Learn from the workflows saved in ComfyUI (user/default/workflows): which model files each one
uses, what kind of job it does (t2i, edit, inpaint, …) and the sampler settings it runs with.

These are the user's own, known-good graphs, so a guide points at them first; generated
recipes are the fallback for models no saved workflow uses yet.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

MAX_WORKFLOWS = 300
_SKIP_MODES = (2, 4)  # muted, bypassed
_SETTING_KEYS = ("steps", "cfg", "sampler_name", "scheduler", "denoise", "shift", "guidance", "width", "height",
                 "megapixels", "strength_model", "strength", "lora_name", "upscale_method", "resolution")
_SETTING_NODES = re.compile(r"^(KSampler|KSamplerAdvanced|KSamplerSelect|CFGGuider|BasicScheduler|Flux2Scheduler|"
                            r"ModelSampling\w+|FluxGuidance|Empty\w*Latent\w*|LoraLoader\w*|ImageScaleToTotalPixels)$")
_B = r"(?<![a-z0-9])"  # word start; "_" counts as a separator in file names
_MODE_NAME = [("upscale", r"upscal|tiled|restor|seedvr"), ("outpaint", r"outpaint|uncrop"),
              ("inpaint", r"inpaint|mask"), ("edit", r"edit|swap|likeness|reference|kontext|pose"),
              ("i2v", _B + r"i2v|image.?to.?video"), ("t2v", _B + r"t2v|text.?to.?video"),
              ("video", r"video|r2v|long|extend"), ("i2i", _B + r"i2i|img2img|image.?to.?image"),
              ("t2i", _B + r"t2i|txt2img|text.?to.?image"), ("3d", _B + r"3d|trellis|mesh"),
              ("audio", _B + r"tts|voice|audio|music")]
_MODE_NODE = [("video", r"VideoCombine|SaveVideo|CreateVideo|SaveWEBM|ToVideo|LatentAV|LoadVideo"),
              ("3d", r"Trellis|Mesh|Glb|3D"), ("audio", r"TTS|AudioEncode|SaveAudio"),
              ("edit", r"Edit|ReferenceLatent|Kontext|ReferenceImages"),
              ("outpaint", r"Outpaint|PadImage|ImagePad|Uncrop"), ("inpaint", r"Inpaint|SetLatentNoiseMask"),
              ("upscale", r"UpscaleModelLoader|SeedVR2VideoUpscaler|LatentUpscale")]


@dataclass
class SavedWorkflow:
    name: str
    files: set[str] = field(default_factory=set)      # inventory items ("folder/name") it references
    modes: list[str] = field(default_factory=list)
    settings: list[str] = field(default_factory=list)  # "KSampler: steps=8, cfg=1, …"
    notes: str = ""                                   # Note / MarkdownNote text (untrusted)
    node_types: set[str] = field(default_factory=set)

    def card(self) -> dict:
        return {"name": self.name, "modes": self.modes, "settings": self.settings}


def _nodes(wf: dict) -> list[dict]:
    nodes = list(wf.get("nodes") or [])
    for sg in ((wf.get("definitions") or {}).get("subgraphs") or []):
        if isinstance(sg, dict):
            nodes += list(sg.get("nodes") or [])
    return [n for n in nodes if isinstance(n, dict) and n.get("mode") not in _SKIP_MODES]


def _values(node: dict) -> list:
    w = node.get("widgets_values")
    if isinstance(w, dict):
        return list(w.values())
    return list(w) if isinstance(w, list) else []


def _widget_names(cls: str, info: dict) -> list[str]:
    """Widget names in the order the UI stores their values (seed controls take an extra slot)."""
    node = info.get(cls) or {}
    spec = node.get("input") or {}
    order = node.get("input_order") or {k: list((spec.get(k) or {}).keys()) for k in ("required", "optional")}
    names = []
    for group in ("required", "optional"):
        for key in order.get(group) or []:
            sp = (spec.get(group) or {}).get(key)
            if not isinstance(sp, (list, tuple)) or not sp:
                continue
            kind, opts = sp[0], (sp[1] if len(sp) > 1 and isinstance(sp[1], dict) else {})
            if isinstance(kind, list) or kind in ("INT", "FLOAT", "STRING", "BOOLEAN", "COMBO"):
                names.append(key)
                if opts.get("control_after_generate") or key in ("seed", "noise_seed"):
                    names.append("__control")
    return names


def parse(name: str, wf: dict, inventory: dict[str, list[str]], info: dict | None) -> SavedWorkflow:
    sw = SavedWorkflow(name=name)
    by_name: dict[str, list[str]] = {}
    for folder, files in inventory.items():
        for f in files:
            item = f"{folder}/{f}"
            by_name.setdefault(f.lower(), []).append(item)
            by_name.setdefault(f.rsplit("/", 1)[-1].lower(), []).append(item)
    notes = []
    for node in _nodes(wf):
        cls = str(node.get("type") or "")
        sw.node_types.add(cls)
        vals = _values(node)
        if cls in ("Note", "MarkdownNote"):
            notes += [str(v) for v in vals if isinstance(v, str)]
            continue
        for v in vals:
            if isinstance(v, str) and len(v) < 400:
                key = v.replace("\\", "/").lower()
                hits = by_name.get(key) or by_name.get(key.rsplit("/", 1)[-1]) or []
                sw.files.update(hits)
            elif isinstance(v, dict):  # rgthree Power Lora Loader rows: {"on": true, "lora": "...", "strength": 1}
                lora = v.get("lora")
                if isinstance(lora, str) and v.get("on", True):
                    key = lora.replace("\\", "/").lower()
                    sw.files.update(by_name.get(key) or by_name.get(key.rsplit("/", 1)[-1]) or [])
        if info and _SETTING_NODES.match(cls) and len(sw.settings) < 8:
            pairs = [(k, v) for k, v in zip(_widget_names(cls, info), vals) if k in _SETTING_KEYS]
            if pairs:
                sw.settings.append(f"{cls}: " + ", ".join(f"{k}={v}" for k, v in pairs))
    sw.notes = "\n\n".join(notes)[:3000]
    sw.modes = classify(name, sw.node_types)
    return sw


def classify(name: str, node_types: set[str]) -> list[str]:
    low = name.lower()
    modes = [m for m, rx in _MODE_NAME if re.search(rx, low)]
    joined = " ".join(sorted(node_types))
    for m, rx in _MODE_NODE:
        if m not in modes and re.search(rx, joined):
            if m == "upscale" and modes:  # an optional upscale stage is not the workflow's job
                continue
            modes.append(m)
    if not modes:
        has_load = "LoadImage" in node_types
        if has_load and "VAEEncode" in node_types:
            modes.append("i2i")
        elif any(re.search(r"Empty\w*Latent", t) for t in node_types):
            modes.append("t2i")
    return modes[:4]


def mine(list_names, fetch, inventory: dict[str, list[str]], info: dict | None) -> list[SavedWorkflow]:
    """list_names() -> [relative names]; fetch(name) -> workflow dict. Errors skip that workflow."""
    out = []
    for name in (list_names() or [])[:MAX_WORKFLOWS]:
        if not str(name).endswith(".json"):
            continue
        try:
            wf = fetch(name)
        except Exception:
            continue
        if isinstance(wf, dict) and isinstance(wf.get("nodes"), list):
            out.append(parse(str(name), wf, inventory, info))
    return out
