"""Model curator: keeps the hub's ComfyUI guides in step with what is installed.

For every model, LoRA and upscaler in ComfyUI that no hand-written guide documents, it:

  1. identifies the file: safetensors metadata (through ComfyUI's /view_metadata, or the header
     itself when CURATOR_MODELS_DIR is readable), base-model family, trigger words;
  2. researches it: CivitAI by hash and Hugging Face by file name (CURATOR_ONLINE);
  3. learns from the workflows saved in ComfyUI which ones use it, in which mode, with which
     sampler settings;
  4. builds example workflows (API format) for each mode the family supports (t2i, i2i, edit,
     inpaint, outpaint, upscale; LoRAs on their base model), checked against /object_info;
  5. writes a guide with a local OpenAI-compatible LLM (one of Switchyard's engines by default),
     or from the facts alone when no LLM is available.

Output, under the hub library folder:
  models/auto/<slug>.md         one guide per file (front matter `generated: true`)
  models/auto/00-model-catalog.md  every installed file, its family and the guide covering it
  workflows/<slug>/<mode>.json  example workflows, served at /workflows/<slug>/<mode>
  .curator/state.json           what was generated, research cache, last run

Hand-written guides always win: files they document get no auto guide. An auto guide you edit
(or mark `generated: false`) is never overwritten or deleted.
"""
from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from ..events import log
from ..hub import parse_front_matter, slugify
from . import families, mining, recipes, research, writer

C = "curator"
GENERATOR = "switchyard-curator/1"
GUIDE_KINDS = {"checkpoints": "model", "diffusion_models": "model", "unet": "model", "loras": "lora",
               "upscale_models": "upscaler", "latent_upscale_models": "latent_upscaler"}
KIND_LABEL = {"model": "Diffusion models and checkpoints", "lora": "LoRAs", "upscaler": "Upscale models",
              "latent_upscaler": "Latent upscale models", "component": "Text encoders, VAEs and other components",
              "other": "Other model files (detection, segmentation, audio, …)"}
COMPONENT_FOLDERS = {"text_encoders", "clip", "vae", "clip_vision", "audio_encoders", "clip_gguf", "vae_approx",
                     "style_models", "model_patches", "controlnet"}
WEIGHT_EXT = (".safetensors", ".ckpt", ".pt", ".pth", ".bin", ".gguf", ".sft")


def kind_of(item: str) -> str:
    folder = item.split("/", 1)[0]
    if folder in GUIDE_KINDS:
        return GUIDE_KINDS[folder]
    return "component" if folder in COMPONENT_FOLDERS else "other"


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _yaml_str(s: str) -> str:
    return json.dumps(str(s), ensure_ascii=False)


class Curator:
    def __init__(self, settings, hub, overrides: dict | None = None):
        self.s = settings
        self.hub = hub
        self.overrides = dict(overrides or {})
        self._lock = threading.Lock()
        self._running = False
        self._progress = ""
        self._thread: threading.Thread | None = None
        self._summary: dict | None = None

    def get(self, key: str):
        return self.overrides[key] if key in self.overrides else self.s.get(key)

    # -- paths ------------------------------------------------------------------
    @property
    def root(self) -> Path:
        return self.hub.root()

    @property
    def guide_dir(self) -> Path:
        return self.root / "models" / "auto"

    @property
    def workflow_dir(self) -> Path:
        return self.root / "workflows"

    @property
    def state_path(self) -> Path:
        return self.root / ".curator" / "state.json"

    def load_state(self) -> dict:
        try:
            data = json.loads(self.state_path.read_text())
            if isinstance(data, dict):
                data.setdefault("files", {})
                return data
        except (OSError, ValueError):
            pass
        return {"version": 1, "files": {}}

    def _save_state(self, state: dict) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=1, default=str))
        tmp.replace(self.state_path)

    # -- status / scheduling ---------------------------------------------------------
    def status(self) -> dict:
        # The dashboard polls this; read the (possibly large) state file once, then after each run.
        if self._summary is None:
            state = self.load_state()
            files = state.get("files", {})
            self._summary = {"guides": sum(1 for e in files.values() if e.get("slug") and not e.get("error")),
                             "errors": sum(1 for e in files.values() if e.get("error")),
                             "last_run": state.get("last_run"), "last_result": state.get("last_result")}
        return {"enabled": bool(self.get("curator_enabled")), "running": self._running, "progress": self._progress,
                **self._summary, "llm": self.llm_url() or "off"}

    def trigger(self, **kw) -> bool:
        """Start a run in the background. False if one is already running."""
        with self._lock:
            if self._running:
                return False
            self._running = True
        threading.Thread(target=self._run_guarded, kwargs=kw, daemon=True).start()
        return True

    def _run_guarded(self, **kw) -> None:
        try:
            self.run(_claimed=True, **kw)
        except Exception as e:
            log(C, f"run failed: {e}", "warn")
            self._summary = {**(self._summary or {}), "last_result": {"error": str(e), "at": _now()}}
        finally:
            with self._lock:
                self._running = False
            self._progress = ""

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        time.sleep(90)  # let ComfyUI and the engines come up first
        last = float(self.load_state().get("last_run_ts") or 0)
        while True:
            try:
                interval = max(60, int(self.get("curator_interval_sec")))
                if self.get("curator_enabled") and not self._running and time.time() - last >= interval:
                    if not self._comfy_idle():
                        pass  # busy: try again in 30 s
                    elif self._pending():
                        self.trigger()
                        last = time.time()
                    else:
                        last = time.time()  # nothing new; check again next interval
            except Exception as e:  # never let the scheduler die
                log(C, f"scheduler: {e}", "warn")
            time.sleep(30)

    def _comfy_idle(self) -> bool:
        try:
            q = self.hub.comfy_get("/queue", timeout=5, ttl=0) or {}
            return not q.get("queue_running") and not q.get("queue_pending")
        except Exception:
            return False

    def _pending(self) -> list[str]:
        """Items that would get a new guide (cheap: inventory + guides only)."""
        inv = self.hub.inventory(refresh=True)
        if inv is None:
            return []
        state = self.load_state()
        hand = [g for g in self.hub.guides() if not g.generated]
        out = []
        for folder, names in inv.items():
            for name in names:
                item = f"{folder}/{name}"
                if kind_of(item) in GUIDE_KINDS.values() and item not in state["files"] \
                        and name.lower().endswith(WEIGHT_EXT) and not self._hand_guide(item, hand):
                    out.append(item)
        return out

    # -- LLM -----------------------------------------------------------------------------
    def llm_url(self) -> str:
        url = (self.get("curator_llm_url") or "").strip()
        if url.lower() == "off":
            return ""
        if url:
            return url.rstrip("/")
        for e in self.get("engines") or []:
            if e.get("enabled") and e.get("listen"):
                return f"http://127.0.0.1:{e['listen']}/v1"
        return ""

    # -- the run -----------------------------------------------------------------------
    def run(self, force: bool = False, only: str | None = None, use_llm: bool | None = None,
            online: bool | None = None, dry_run: bool = False, limit: int | None = None,
            _claimed: bool = False) -> dict:
        if not _claimed:
            with self._lock:
                if self._running:
                    raise RuntimeError("a curator run is already in progress")
                self._running = True
        try:
            return self._run(force, only, use_llm, online, dry_run, limit)
        finally:
            if not _claimed:
                with self._lock:
                    self._running = False
                self._progress = ""

    def _run(self, force, only, use_llm, online, dry_run, limit) -> dict:
        started = time.time()
        inv = self.hub.inventory(refresh=True)
        if inv is None:
            raise RuntimeError(f"ComfyUI inventory unavailable: {self.hub.models().get('comfy_error')}")
        self.hub.scan(force=True)
        hand = [g for g in self.hub.guides() if not g.generated]
        online = bool(self.get("curator_online")) if online is None else online
        llm = None
        if use_llm is not False and self.llm_url():
            llm = writer.LLM(self.llm_url(), self.get("curator_llm_model") or "", self.get("curator_llm_key") or "")
        limit = int(self.get("curator_max_per_run")) if limit is None else limit
        state = self.load_state()
        files = state["files"]
        items = sorted(f"{fo}/{n}" for fo, names in inv.items() for n in names)
        info = self._object_info()
        saved = self._saved_workflows(inv, info)

        targets = []
        for item in items:
            if kind_of(item) not in GUIDE_KINDS.values() or not item.lower().endswith(WEIGHT_EXT):
                continue
            if only and not (fnmatch.fnmatch(item.lower(), only.lower()) or only.lower() in item.lower()):
                continue
            if self._hand_guide(item, hand):
                continue
            entry = files.get(item)
            if entry and not force and (entry.get("error") is None) and (self.guide_dir / f"{entry.get('slug')}.md").exists():
                continue
            targets.append(item)
        order = {"model": 0, "upscaler": 1, "latent_upscaler": 2, "lora": 3}
        targets.sort(key=lambda it: (order.get(kind_of(it), 9), it))
        skipped = targets[limit:] if limit and limit > 0 else []
        targets = targets[:limit] if limit and limit > 0 else targets

        report = {"at": _now(), "written": [], "kept": [], "errors": {}, "removed": [], "deferred": len(skipped),
                  "llm": bool(llm), "online": online, "dry_run": dry_run}
        # Files are curated independently (each gets its own research cache slot), so run
        # them with bounded concurrency: online lookups and LLM writes are I/O-bound and
        # sequential runs were the slow part of a first pass.
        workers = max(1, int(self.get("curator_concurrency")))
        results: dict[str, tuple[str, dict]] = {}
        lock = threading.Lock()

        def one(i_item):
            i, item = i_item
            with lock:
                self._progress = f"{i}/{len(targets)} {item}"
            log(C, f"curating {item} ({i}/{len(targets)})")
            try:
                entry = self._curate(item, inv, hand, saved, info, files.get(item) or {}, llm, online, force,
                                     taken={e.get("slug") for k, e in files.items() if k != item}, dry_run=dry_run)
                return i, item, entry, None
            except Exception as e:  # one bad file must not stop the run
                log(C, f"{item}: {e}", "warn")
                return i, item, None, str(e)

        done = list(enumerate(targets, 1))
        if workers == 1 or len(done) <= 1:
            gathered = [one(x) for x in done]
        else:
            with ThreadPoolExecutor(max_workers=min(workers, len(done))) as pool:
                gathered = list(pool.map(one, done))
        for _, item, entry, err in sorted(gathered):
            if err is not None:
                report["errors"][item] = err
                files[item] = {**(files.get(item) or {}), "error": err, "at": _now()}
                continue
            if dry_run:
                report.setdefault("previews", {})[entry["slug"]] = entry.pop("preview", "")
                report["written"].append(entry["slug"])
                continue
            files[item] = entry
            (report["kept"] if entry.pop("kept", False) else report["written"]).append(entry["slug"])

        # Files that left ComfyUI: drop their generated guides (unless edited by hand).
        present = set(items)
        for item in [k for k in files if k not in present]:
            entry = files.pop(item)
            if not dry_run and self._remove(entry):
                report["removed"].append(item)
            elif not dry_run and entry.get("slug"):
                report["kept"].append(entry["slug"])
        if not dry_run:
            self.hub.scan(force=True)
            self._write_catalog(inv, files, state, report, saved)
            state["last_run"] = report["at"]
            state["last_run_ts"] = time.time()
            state["last_result"] = {k: (len(v) if isinstance(v, (list, dict)) else v) for k, v in report.items()}
            self._save_state(state)
            self.hub.scan(force=True)
        self._summary = None
        report["seconds"] = round(time.time() - started, 1)
        log(C, f"done in {report['seconds']}s: {len(report['written'])} written, {len(report['removed'])} removed, "
               f"{len(report['errors'])} errors, {report['deferred']} deferred")
        return report

    # -- sources --------------------------------------------------------------------------
    def _object_info(self) -> dict | None:
        try:
            return self.hub.comfy_get("/object_info", timeout=60)
        except Exception as e:
            log(C, f"object_info unavailable ({e}); example workflows are not validated", "warn")
            return None

    def _saved_workflows(self, inv, info) -> list[mining.SavedWorkflow]:
        def names():
            return self.hub.comfy_get("/api/userdata?dir=workflows&recurse=true", timeout=20)

        def fetch(name):
            return self.hub.comfy_get("/api/userdata/" + urllib.parse.quote(f"workflows/{name}", safe=""), timeout=20)
        try:
            return mining.mine(names, fetch, inv, info)
        except Exception as e:
            log(C, f"saved workflows unavailable: {e}", "warn")
            return []

    @staticmethod
    def _hand_guide(item: str, hand: list):
        """The hand-written guide documenting this file. A LoRA must also be named in the guide body,
        since a folder glob ("loras/flux 2 klein/*") says which model it is for, not what it does."""
        from ..hub import _matches
        stem_l = research.stem(item).lower()
        for g in hand:
            if not g.files or not any(_matches(p, item) for p in g.files):
                continue
            if kind_of(item) != "lora" or stem_l in g.body.lower():
                return g
        return None

    def _metadata(self, item: str) -> dict:
        path = research.local_path(self.get("curator_models_dir") or "", item)
        out: dict = {"local": bool(path)}
        if path:
            out["size_mb"] = round(path.stat().st_size / 1048576, 1)
            if path.suffix == ".safetensors":
                try:
                    out.update(research.read_header(path))
                except (OSError, ValueError) as e:
                    out["header_error"] = str(e)
            return out
        if item.endswith(".safetensors"):
            folder, _, name = item.partition("/")
            try:
                meta = self.hub.comfy_get(f"/view_metadata/{urllib.parse.quote(folder)}?filename={urllib.parse.quote(name)}",
                                          timeout=30)
                out["metadata"] = meta if isinstance(meta, dict) else {}
            except Exception:
                out["metadata"] = {}
        return out

    # -- one file ------------------------------------------------------------------------
    def _curate(self, item, inv, hand, saved, info, prev, llm, online, force, taken, dry_run=False) -> dict:
        folder, _, name = item.partition("/")
        kind = kind_of(item)
        cache = dict(prev.get("research") or {}) if not force else {}
        if "meta" not in cache:
            m = self._metadata(item)
            raw = m.pop("metadata", {}) or {}
            cache["meta"] = {"metadata": research.flatten_meta(raw), "tags": research.trained_tags(raw),
                             "arch": research.arch_from_keys(m.pop("keys", []) or []), **m}
            if m.get("local") and kind == "lora" and not raw.get("sshs_model_hash"):
                path = research.local_path(self.get("curator_models_dir") or "", item)
                if path and path.stat().st_size <= int(self.get("curator_hash_max_mb")) * 1048576:
                    cache["meta"]["sha256"] = research.sha256(path)
        meta = cache["meta"]["metadata"]
        if online and "civitai" not in cache:
            hashes = [meta.get("sshs_model_hash", ""), cache["meta"].get("sha256", "")]
            cache["civitai"] = research.civitai(hashes, name) if any(hashes) else None
        if online and "huggingface" not in cache:
            queries = [meta.get("modelspec.title", ""), meta.get("ss_output_name", "") if kind != "lora" else ""]
            cache["huggingface"] = research.huggingface(item, [q for q in queries if q])
        civ = cache.get("civitai") or {}
        hf = cache.get("huggingface") or {}
        arch_hint = cache["meta"].get("arch", "")
        fam = families.detect(item, meta, civ.get("base_model", "") or arch_hint)

        # Base model, its hand-written guide, and the workflows that use either --------------
        family_models = recipes.base_models(fam, inv) if fam else []
        base_items = [item] if kind == "model" else family_models
        base_item = base_items[0] if base_items else ""
        base_guide = None
        for b in base_items + family_models:  # a sibling's hand-written guide is the next best thing
            g = self.hub.guide(b)
            if g and not g.generated:
                base_guide = g
                break
        direct = [w for w in saved if item in w.files]
        fam_items = set(family_models) | ({f for w in saved for f in w.files if fam and kind_of(f) == "model"
                                           and (d := families.detect(f)) and d.id == fam.id})
        hint = f"{item} {meta.get('instruction', '')}".lower()
        wanted = [m for m in ("outpaint", "inpaint", "edit", "upscale", "video", "i2i", "t2i") if m in hint]
        if "outpaint" in wanted:
            wanted.append("inpaint")  # the nearest saved graphs for an outpaint job
        related = sorted((w for w in saved if w not in direct and w.files & fam_items),
                         key=lambda w: (-len(set(w.modes) & set(wanted)),
                                        w.name.lower().startswith(("comfyui_temp", "unsaved")), w.name.lower()))[:5]

        # Example workflows -------------------------------------------------------------------
        trigger = [w for w in (civ.get("trained_words") or []) if isinstance(w, str)][:6]
        for key in ("instruction", "trigger_word", "trigger_words", "modelspec.trigger_phrase", "activation_text"):
            if meta.get(key) and meta[key] not in trigger:
                trigger.append(meta[key])
        strength = 1.0
        built: dict[str, recipes.Recipe] = {}
        if kind == "model" and fam and fam.loader:
            ups = [n for n in inv.get("upscale_models", []) if n.lower().endswith(WEIGHT_EXT)]
            built = recipes.build(fam, item, inv, upscaler=ups[0] if ups else "")
        elif kind == "lora" and fam and fam.loader and base_item:
            phrase = trigger[0] if trigger and len(trigger[0]) < 80 else ""
            built = recipes.build(fam, base_item, inv, lora=name, lora_strength=strength, trigger=phrase)
        elif kind == "upscaler":
            built = {"upscale": recipes.upscaler_recipe(name)}
        good, dropped = {}, {}
        for mode, r in built.items():
            recipes.validate(r, info)
            (good if r.ok else dropped)[mode] = r

        terms = research.search_terms(item)
        terms = terms[:1].upper() + terms[1:]
        title = civ.get("model") or meta.get("modelspec.title") or terms
        if kind == "lora" and not civ.get("model"):
            title = f"{terms} (LoRA)"
        facts = {
            "file": item, "kind": kind, "title": title, "folder": folder,
            "family": fam.label if fam else "", "family_id": fam.id if fam else "",
            "settings": families.settings_for(fam, base_item or item) if fam and fam.loader else {},
            "prompting": fam.prompting if fam else "",
            "base_model_installed": base_items[:4], "trigger_words": trigger,
            "instruction": meta.get("instruction", ""), "caption_tags": cache["meta"].get("tags", []),
            "size_mb": cache["meta"].get("size_mb"), "params": cache["meta"].get("params"),
            "metadata": {k: v for k, v in meta.items() if not k.startswith(("ss_tag", "sshs_"))},
            "saved_workflows": [w.card() for w in direct] + [
                {**w.card(), "uses": "the base model" if kind != "model" else "another model of the same family"}
                for w in related],
            "example_workflows": {m: r.chain for m, r in good.items()},
            "lora_strength": strength if kind == "lora" else None,
            "civitai": civ, "huggingface": hf,
            "base_guide": base_guide.body if base_guide else "",
            "workflow_notes": "\n\n".join(w.notes for w in direct[:2] if w.notes)[:3000],
        }
        summary, tags, body, by = "", [], "", "facts only"
        if llm:
            try:
                summary, tags, body = writer.parse(llm.chat(writer.SYSTEM, writer.prompt(facts)))
                by = f"local LLM ({llm.model})"
            except Exception as e:
                log(C, f"LLM failed for {item}: {e}; writing from facts", "warn")
        if not body:
            summary, tags, body = writer.fallback(facts)
            by = "facts only (no LLM)"

        slug = self._slug(item, prev.get("slug"), taken)
        md = self._render(item, slug, kind, title, summary, tags, body, fam, base_items, base_guide, trigger,
                          facts, direct, related, good, dropped, civ, hf, by, cache["meta"])
        entry = {"slug": slug, "kind": kind, "family": fam.id if fam else "", "title": title,
                 "trigger_words": trigger, "modes": sorted(good), "at": _now(), "by": by, "research": cache,
                 "error": None}
        if dry_run:
            entry["preview"] = md
            return entry
        path = self.guide_dir / f"{slug}.md"
        if path.exists() and prev.get("hash") and _digest(path.read_text(encoding="utf-8")) != prev["hash"]:
            log(C, f"{path.name} was edited by hand; leaving it alone")
            return {**prev, "research": cache, "kept": True, "error": None}
        if path.exists() and parse_front_matter(path.read_text(encoding="utf-8"))[0].get("generated") is not True:
            return {**prev, "research": cache, "kept": True, "error": None}  # pinned by hand
        self.guide_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(md, encoding="utf-8")
        entry["hash"] = _digest(md)
        wdir = self.workflow_dir / slug
        if wdir.is_dir():
            for old in wdir.glob("*.json"):
                old.unlink()
        if good:
            wdir.mkdir(parents=True, exist_ok=True)
            for mode, r in good.items():
                (wdir / f"{mode}.json").write_text(json.dumps(r.prompt, indent=1), encoding="utf-8")
        return entry

    def _slug(self, item: str, prev: str | None, taken: set) -> str:
        if prev:
            return prev
        base = "auto-" + (slugify(research.stem(item)) or "model")[:60]
        slug = base
        if slug in taken or (self.guide_dir / f"{slug}.md").exists():
            slug = f"{base}-{hashlib.sha1(item.encode()).hexdigest()[:6]}"
        return slug

    def _remove(self, entry: dict) -> bool:
        slug = entry.get("slug")
        if not slug:
            return True
        path = self.guide_dir / f"{slug}.md"
        if path.exists():
            if entry.get("hash") and _digest(path.read_text(encoding="utf-8")) != entry["hash"]:
                return False  # edited by hand: keep it
            path.unlink()
        wdir = self.workflow_dir / slug
        if wdir.is_dir():
            for f in wdir.glob("*.json"):
                f.unlink()
            try:
                wdir.rmdir()
            except OSError:
                pass
        return True

    # -- rendering -----------------------------------------------------------------------
    def _render(self, item, slug, kind, title, summary, tags, body, fam, base_items, base_guide, trigger,
                facts, direct, related, good, dropped, civ, hf, by, meta_info) -> str:
        modes = sorted(good)
        all_tags = list(dict.fromkeys(["auto", kind] + ([fam.id] if fam else []) + modes + tags))[:10]
        files = [item]
        fm = ["---", f"title: {_yaml_str(title)}", f"summary: {_yaml_str(summary or title)}",
              f"tags: [{', '.join(all_tags)}]", "generated: true", f"generator: {GENERATOR}", "files:"]
        fm += [f"  - {f}" for f in files]
        fm.append("---")
        kind_text = {"model": "Diffusion model", "lora": "LoRA", "upscaler": "Upscale model (pixel space)",
                     "latent_upscaler": "Latent upscale model"}.get(kind, kind)
        rows = [("File", f"`{item}`"), ("Type", kind_text + (f" · {fam.label}" if fam else ""))]
        if meta_info.get("size_mb"):
            rows.append(("Size", f"{meta_info['size_mb']:,} MB"))
        if kind == "lora":
            rows.append(("Base model", ", ".join(f"`{b}`" for b in base_items[:3]) or
                         (f"{fam.label} (not installed)" if fam else "unknown")))
        if trigger:
            rows.append(("Trigger words / instruction", "; ".join(f"`{t}`" for t in trigger[:6])))
        if base_guide:
            rows.append(("Guide for the base model", f"`{base_guide.slug}` ({base_guide.title})"))
        sources = [s for s in ("file metadata" if facts["metadata"] else "", "CivitAI" if civ else "",
                               "Hugging Face" if hf else "", "saved workflows" if direct or related else "") if s]
        out = fm + [f"# {title}", "",
                    f"> Generated by the Switchyard curator on {_now()} from {', '.join(sources) or 'the file name'}; "
                    f"text by {by}. Check settings before relying on them. Edit freely: an edited guide is never "
                    "overwritten (or set `generated: false`).", "",
                    "| | |", "|---|---|"] + [f"| {k} | {v} |" for k, v in rows] + ["", body.strip(), ""]
        # Workflows -----------------------------------------------------------------------
        out += ["## Workflows", ""]
        if direct or related:
            out += ["### Saved workflows on this machine", "",
                    "Open these in ComfyUI (Workflow → Open). They are known to work here.", "",
                    "| Workflow | Modes | Uses | Key settings |", "|---|---|---|---|"]
            for w in direct:
                out.append(f"| `{w.name}` | {', '.join(w.modes) or '?'} | this file | {'; '.join(w.settings[:2]) or '—'} |")
            rel = "base model" if kind != "model" else "same family"
            for w in related:
                out.append(f"| `{w.name}` | {', '.join(w.modes) or '?'} | {rel} | {'; '.join(w.settings[:2]) or '—'} |")
            if kind == "lora" and not direct:
                out += ["", "To use this LoRA in a base-model workflow, add **LoraLoaderModelOnly** between the "
                            "model loader and the sampler (or a row in an existing LoRA stack) and pick this file."]
            out.append("")
        if good:
            out += ["### Example workflows by mode", "",
                    f"API-format graphs built for this file and checked against this ComfyUI's nodes. Fetch one "
                    f"with the MCP tool `get_workflow(name=\"{slug}\", mode=…)` or `GET /workflows/{slug}/<mode>`, "
                    "then load it in ComfyUI (drag the JSON onto the canvas) or queue it through the API. "
                    "Replace `input.png` with your image.", ""]
            for mode in modes:
                r = good[mode]
                out += [f"**{mode}: {r.title}**", "", f"`{r.chain}`", ""]
                out += [f"- {n}" for n in r.notes]
                if r.notes:
                    out.append("")
        if dropped:
            out += ["Modes the family supports but that could not be built here: " +
                    "; ".join(f"{m} ({r.problems[0]})" for m, r in sorted(dropped.items())), ""]
        if not good and not direct and not related:
            out += ["No saved workflow uses this file yet, and its family has no built-in recipe. Start from the "
                    "model card below or a ComfyUI template for this family.", ""]
        # Sources -------------------------------------------------------------------------
        src = []
        if civ.get("url"):
            src.append(f"- CivitAI: {civ['url']} ({civ.get('model', '')} · {civ.get('version', '')}, base {civ.get('base_model', '?')})")
        if hf.get("url"):
            src.append(f"- Hugging Face: {hf['url']}")
            if hf.get("upstream"):
                src.append(f"- Original model card: {hf['upstream']['url']}")
        if facts["metadata"]:
            keys = ", ".join(sorted(facts["metadata"])[:12])
            src.append(f"- Metadata keys in the file: {keys}")
        if src:
            out += ["## Sources", ""] + src + [""]
        return "\n".join(out).rstrip() + "\n"

    def _write_catalog(self, inv, files, state, report, saved=()) -> None:
        guides = self.hub.guides()
        used_in: dict[str, set] = {}
        for w in saved:
            for f in w.files:
                used_in.setdefault(f, set()).update(m for m in w.modes if m != "upscale" or "upscale" in w.name.lower())
        prev_items = set(state.get("catalog_items") or [])
        items = sorted(f"{fo}/{n}" for fo, names in inv.items() for n in names)
        added = [i for i in items if prev_items and i not in prev_items]
        removed = [i for i in prev_items if i not in set(items)]
        groups: dict[str, list[str]] = {}
        for it in items:
            groups.setdefault(kind_of(it), []).append(it)
        out = ["---", "title: Installed ComfyUI models (catalog)", "slug: model-catalog",
               "summary: Every model, LoRA, upscaler and component installed in ComfyUI, its family, trigger words "
               "and the guide that covers it. Regenerated automatically by the curator.",
               "tags: [catalog, overview, loras, models, auto]", "generated: true", f"generator: {GENERATOR}", "---",
               "# Installed ComfyUI models", "",
               f"Updated {_now()} · {len(items)} files · {sum(1 for e in files.values() if e.get('slug'))} auto guides. "
               "Call `model_guide` with a file name or guide slug for details, and `get_workflow` for example "
               "workflows.", ""]
        if added or removed:
            out += ["## Changes since the previous run", ""]
            out += [f"- added `{i}`" for i in added[:40]] + [f"- removed `{i}`" for i in removed[:40]] + [""]
        for kind in ("model", "lora", "upscaler", "latent_upscaler", "component", "other"):
            rows = groups.get(kind) or []
            if not rows:
                continue
            out += [f"## {KIND_LABEL[kind]} ({len(rows)})", ""]
            if kind == "lora":
                out += ["| LoRA | Family | Trigger words | Guide |", "|---|---|---|---|"]
            elif kind in ("component", "other"):
                out += ["| File | Guide |", "|---|---|"]
            else:
                out += ["| File | Family | Modes | Guide |", "|---|---|---|---|"]
            for it in rows:
                e = files.get(it) or {}
                fam_id = e.get("family") or ((f := families.detect(it)) and f.id) or ""
                covering = [g.slug for g in guides if it in g.matched and g.slug != "model-catalog"]
                guide = ", ".join(f"`{s}`" for s in covering[:3]) or "—"
                name = it.split("/", 1)[1] if kind in ("lora", "model") else it
                if kind == "lora":
                    words = "; ".join(f"`{w}`" for w in (e.get("trigger_words") or [])[:3])
                    if len(words) > 160:
                        words = words[:157] + "…"
                    out.append(f"| `{name}` | {fam_id or '?'} | {words or '—'} | {guide} |")
                elif kind in ("component", "other"):
                    out.append(f"| `{name}` | {guide} |")
                else:
                    modes = sorted(set(e.get("modes") or []) | used_in.get(it, set()))
                    out.append(f"| `{name}` | {fam_id or '?'} | {', '.join(modes) or '—'} | {guide} |")
            out.append("")
        if report["errors"]:
            out += ["## Files the curator could not process", ""]
            out += [f"- `{k}`: {v[:200]}" for k, v in report["errors"].items()] + [""]
        self.guide_dir.mkdir(parents=True, exist_ok=True)
        (self.guide_dir / "00-model-catalog.md").write_text("\n".join(out).rstrip() + "\n", encoding="utf-8")
        state["catalog_items"] = items
