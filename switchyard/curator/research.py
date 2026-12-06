"""What a model file is: its metadata (through ComfyUI, or the file header when the models folder
is readable), and what CivitAI and Hugging Face say about it.

Everything fetched from the web is untrusted text. It is stripped of HTML, truncated, and only
ever handed to the guide writer as quoted data.
"""
from __future__ import annotations

import hashlib
import html
import json
import re
import struct
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path
from statistics import median

UA = "switchyard-curator (+https://github.com/dxbh0517/switchyard)"
CIVITAI = "https://civitai.com/api/v1"
HF = "https://huggingface.co"
TEXT_CAP = 5000
# ComfyUI folder names and the directories they usually live in.
FOLDER_DIRS = {"text_encoders": ("text_encoders", "clip"), "clip": ("clip", "text_encoders"),
               "diffusion_models": ("diffusion_models", "unet"), "unet": ("unet", "diffusion_models"),
               "seedvr2": ("seedvr2", "SEEDVR2")}
_QUANT = re.compile(r"(?:[_\-. ](?:int8|int4|fp8|fp16|bf16|fp32|fp4|nvfp4|mxfp4|e4m3fn|e5m2|scaled|convrot|"
                    r"mixed|pruned|ema|q\d(?:_[a-z0-9]+)?|gguf|w4a8|w8a8|gptq|awq|svdq|safetensors|ckpt|pth|pt|"
                    r"v\d+(?:\.\d+)*|e\d+|step\d+|r\d+|\d+step|\d+steps))+$", re.I)


# ------------------------------------------------------------------ helpers
def http_json(url: str, timeout: float = 20, headers: dict | None = None):
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json", **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read(8 * 1024 * 1024) or b"null")


def http_text(url: str, timeout: float = 20) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read(512 * 1024).decode("utf-8", "replace")


def clean(text: str, cap: int = TEXT_CAP) -> str:
    """HTML/markdown from the web -> plain text, bounded."""
    t = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", text or "")
    t = re.sub(r"(?i)<br\s*/?>|</p>|</li>|</h\d>", "\n", t)
    t = re.sub(r"<[^>]+>", " ", t)
    t = html.unescape(t)
    t = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", t)          # markdown images
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n\s*\n\s*\n+", "\n\n", t).strip()
    return t[:cap] + ("…" if len(t) > cap else "")


def stem(item: str) -> str:
    name = item.rsplit("/", 1)[-1]
    return re.sub(r"\.(safetensors|ckpt|pt|pth|bin|gguf|sft|onnx)$", "", name, flags=re.I)


def search_terms(item: str) -> str:
    """'qwen_image_2.1_turbo_int8_convrot.safetensors' -> 'qwen image 2.1 turbo'."""
    s = stem(item)
    prev = None
    while prev != s:
        prev, s = s, _QUANT.sub("", s)
    return re.sub(r"[_\-]+", " ", s).strip() or stem(item)


# ------------------------------------------------------------------ local files
def local_path(models_dir: str, item: str) -> Path | None:
    if not models_dir:
        return None
    folder, _, name = item.partition("/")
    for d in FOLDER_DIRS.get(folder, (folder,)):
        p = Path(models_dir) / d / name
        if p.is_file():
            return p
    return None


def read_header(path: Path) -> dict:
    """safetensors header -> {"metadata": {...}, "keys": [...], "params": n, "dtypes": {...}}."""
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) < 8:
            return {}
        (n,) = struct.unpack("<Q", raw)
        if n <= 0 or n > 64 * 1024 * 1024:
            return {}
        head = json.loads(f.read(n))
    meta = head.pop("__metadata__", {}) or {}
    params, dtypes = 0, Counter()
    for v in head.values():
        if isinstance(v, dict):
            count = 1
            for d in v.get("shape") or []:
                count *= int(d)
            params += count
            dtypes[v.get("dtype", "?")] += 1
    return {"metadata": meta, "keys": list(head)[:4000], "params": params, "dtypes": dict(dtypes)}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def arch_from_keys(keys: list[str]) -> str:
    """A rough base-model hint from LoRA / checkpoint tensor names."""
    joined = "\n".join(keys[:4000])
    if "double_blocks" in joined and "single_blocks" in joined:
        return "flux1"
    if "lora_te2_" in joined or "conditioner.embedders.1" in joined or "input_blocks_4_1_transformer_blocks_1" in joined:
        return "sdxl"
    if "lora_te_" in joined or "lora_unet_down_blocks" in joined or "cond_stage_model.transformer" in joined:
        return "sd15"
    if "img_mlp" in joined and "txt_mlp" in joined:
        return "qwen image"
    return ""


def flatten_meta(meta: dict) -> dict:
    """Metadata values are strings; decode the JSON ones we care about and drop the bulky ones."""
    out = {}
    for k, v in (meta or {}).items():
        if k in ("ss_tag_frequency", "ss_dataset_dirs", "ss_bucket_info") or k.startswith("modelspec.thumbnail"):
            continue
        s = str(v)
        out[k] = s if len(s) <= 600 else s[:600] + "…"
    return out


def trained_tags(meta: dict, limit: int = 12) -> list[str]:
    """Most frequent caption tags from kohya's ss_tag_frequency: a hint at trigger words."""
    raw = (meta or {}).get("ss_tag_frequency")
    if not raw:
        return []
    try:
        data = json.loads(raw) if isinstance(raw, str) else raw
    except ValueError:
        return []
    c: Counter = Counter()
    for tags in (data or {}).values():
        if isinstance(tags, dict):
            for t, n in tags.items():
                c[t.strip()] += int(n)
    return [t for t, _ in c.most_common(limit) if t]


# ------------------------------------------------------------------ CivitAI
def civitai(hashes: list[str], name: str, timeout: float = 20) -> dict | None:
    """Look a file up on CivitAI by any of its hashes; returns a compact record."""
    version = None
    for h in [x for x in hashes if x]:
        try:
            version = http_json(f"{CIVITAI}/model-versions/by-hash/{urllib.parse.quote(h)}", timeout)
            if version and version.get("id"):
                break
        except (urllib.error.URLError, OSError, ValueError):
            version = None
    if not version or not version.get("id"):
        return None
    model = version.get("model") or {}
    rec = {"url": f"https://civitai.com/models/{version.get('modelId')}?modelVersionId={version.get('id')}",
           "model": model.get("name", ""), "version": version.get("name", ""), "type": model.get("type", ""),
           "base_model": version.get("baseModel", ""), "trained_words": version.get("trainedWords") or [],
           "version_notes": clean(version.get("description") or "", 1500)}
    try:
        full = http_json(f"{CIVITAI}/models/{version.get('modelId')}", timeout)
        rec["description"] = clean((full or {}).get("description") or "", TEXT_CAP)
        rec["tags"] = (full or {}).get("tags") or []
    except (urllib.error.URLError, OSError, ValueError):
        rec["description"] = ""
    rec["sample_settings"] = _image_stats(version.get("images") or [])
    return rec


def _image_stats(images: list[dict]) -> dict:
    metas = [i.get("meta") for i in images if isinstance(i, dict) and isinstance(i.get("meta"), dict)]
    if not metas:
        return {}
    out: dict = {"samples": len(metas)}
    steps = [float(m["steps"]) for m in metas if str(m.get("steps", "")).replace(".", "", 1).isdigit()]
    cfgs = [float(m["cfgScale"]) for m in metas if isinstance(m.get("cfgScale"), (int, float))]
    if steps:
        out["steps_median"] = median(steps)
    if cfgs:
        out["cfg_median"] = median(cfgs)
    for key, src in (("sampler", "sampler"), ("scheduler", "scheduler")):
        vals = Counter(str(m[src]) for m in metas if m.get(src))
        if vals:
            out[key] = vals.most_common(1)[0][0]
    out["example_prompts"] = [clean(str(m.get("prompt")), 300) for m in metas if m.get("prompt")][:3]
    return out


# ------------------------------------------------------------------ Hugging Face
def _upstream(card: str, rid: str) -> str:
    if not re.search(r"(?i)repackag|original model", card or ""):
        return ""
    for m in re.finditer(r"huggingface\.co/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)", card):
        repo = m.group(1).rstrip(".")
        if repo.lower() != rid.lower() and not repo.lower().startswith(("comfy-org/", "datasets/", "spaces/")):
            return repo
    return ""


def huggingface(item: str, extra_queries: list[str], timeout: float = 20) -> dict | None:
    """Find a repo that ships this exact file name, then read its model card."""
    base = item.rsplit("/", 1)[-1]
    tokens = search_terms(item).split()
    # Hub search is a substring match on the repo id, so shorter queries find more.
    candidates = extra_queries + [" ".join(tokens[:n]) for n in (len(tokens), 3, 2, 1)]
    queries, seen = [], set()
    for q in candidates:
        q = (q or "").strip()
        if len(q) >= 4 and q.lower() not in seen:
            seen.add(q.lower())
            queries.append(q)
    checked: set[str] = set()
    for q in queries[:4]:
        try:
            hits = http_json(f"{HF}/api/models?search={urllib.parse.quote(q)}&limit=5&sort=downloads&direction=-1",
                             timeout) or []
        except (urllib.error.URLError, OSError, ValueError):
            continue
        for hit in hits:
            rid = hit.get("id") or hit.get("modelId")
            if not rid or rid in checked:
                continue
            checked.add(rid)
            try:
                info = http_json(f"{HF}/api/models/{rid}", timeout) or {}
            except (urllib.error.URLError, OSError, ValueError):
                continue
            files = [s.get("rfilename", "") for s in info.get("siblings") or []]
            if not any(f.rsplit("/", 1)[-1] == base for f in files):
                continue
            card = ""
            try:
                card = http_text(f"{HF}/{rid}/raw/main/README.md", timeout)
                card = re.sub(r"^---\n.*?\n---\n", "", card, flags=re.S)
            except (urllib.error.URLError, OSError):
                pass
            rec = {"url": f"{HF}/{rid}", "repo": rid, "pipeline": info.get("pipeline_tag", ""),
                   "tags": [t for t in info.get("tags") or [] if ":" not in t][:15],
                   "card": clean(card, TEXT_CAP)}
            # Repackaged repos (Comfy-Org and friends) point at the original; its card has the details.
            up = _upstream(card, rid)
            if up:
                try:
                    text = re.sub(r"^---\n.*?\n---\n", "", http_text(f"{HF}/{up}/raw/main/README.md", timeout), flags=re.S)
                    rec["upstream"] = {"url": f"{HF}/{up}", "card": clean(text, TEXT_CAP)}
                except (urllib.error.URLError, OSError):
                    pass
            return rec
    return None

