# Curator: guides that keep up with your ComfyUI models

The [hub](hub.md) serves guides you write. The curator writes the rest: whenever a model, LoRA or upscaler shows up in ComfyUI and no hand-written guide documents it, the curator researches the file and writes a guide for it, with example workflows for each way the model can be used. It also keeps a catalog of everything that is installed.

Turn it on with `CURATOR_ENABLED=true` (or the dashboard's **Hub → Model curator** settings), or run it once from the command line with `switchyard curate`. The hub must be enabled, and the hub library folder (`HUB_DIR`) must be writable.

## What a run does

For each new file in `checkpoints`, `diffusion_models`, `unet`, `loras`, `upscale_models` and `latent_upscale_models`:

1. **Identify.** It reads the safetensors metadata through ComfyUI's `/view_metadata`, or straight from the file header when `CURATOR_MODELS_DIR` points at the ComfyUI models folder. The trainer's base-model field, the file name and its folder tell it the family (FLUX.2 Klein, Qwen Image, SDXL, Z-Image, …). Trigger words and instruction phrases come from the metadata and from CivitAI.
2. **Research** (when `CURATOR_ONLINE` is on). It looks the file up on CivitAI by hash: the embedded `sshs_model_hash`, or a SHA-256 of the file when the models folder is readable. From CivitAI it takes the description, the trained words, the base model, and the median settings of the sample images. It also searches Hugging Face for a repo that ships the exact file name and reads its model card. When that repo is a ComfyUI repackage, it follows the link to the original model card.
3. **Learn from saved workflows.** It reads every workflow saved in ComfyUI (`user/default/workflows`, subgraphs included), notes which model files each one uses, what kind of job it does (t2i, edit, inpaint, video, …) and its sampler settings. A guide lists the saved workflows that use the file, or failing that, ones that use its base model or a model of the same family. These are graphs that already work on your machine, so they come first.
4. **Build example workflows.** For families with a built-in recipe it builds API-format graphs for each mode the family supports:

   | Mode | What it does |
   |---|---|
   | `t2i` | text to image |
   | `i2i` | restyle or vary an input image (denoise 0.6) |
   | `edit` | edit by instruction with a reference image (FLUX.2 Klein `ReferenceLatent`, Qwen-Image Edit) |
   | `inpaint` | regenerate a masked area (`InpaintModelConditioning`) |
   | `outpaint` | extend the canvas (`ImagePadForOutpaint` + inpaint) |
   | `upscale` | pixel upscaler, then a low-denoise refinement pass |
   | `lora` | the LoRA on its base model (LoRAs also get `i2i` / `edit` / `inpaint` where the family has them) |

   The text encoder and VAE are picked from what is installed. Every graph is checked against the running ComfyUI's `/object_info`. A graph is dropped if it uses a node that isn't installed, if a file isn't in ComfyUI's list, or if a choice isn't valid, and the guide says why. Required options the recipe doesn't set are filled with the node's own defaults, so recipes keep working when nodes gain inputs. Pixel upscalers get an upscale graph.
5. **Write the guide.** A local LLM writes the explanatory sections: what the file is, what it's best for, settings that work, how to prompt it (with a weak and a strong example), and its limits. By default that's the first enabled Switchyard engine, so the request goes through the arbiter like any other chat request. The LLM gets the facts above plus the hand-written guide for the base model, and is told to prefer, in order: your guide, your saved workflows, the model card, then family defaults. The curator writes the file table, trigger words, workflow sections and sources itself, so those stay exact. Without an LLM (`CURATOR_LLM_URL=off`, or when the call fails) the guide is assembled from the facts alone.

Then it rewrites the catalog and tells the hub to rescan.

## Output

```
$HUB_DIR/
├── models/auto/
│   ├── 00-model-catalog.md     every installed file: family, modes, trigger words, covering guide
│   └── auto-<file>.md          one guide per file (front matter: generated: true)
├── workflows/<slug>/<mode>.json   example workflows (API format)
└── .curator/state.json         what was generated, research cache, last run
```

- **Hand-written guides win.** A file that a hand-written guide documents gets no auto guide. For a LoRA, that guide must also mention the LoRA's file name; a folder glob like `loras/flux 2 klein/*` only says which model the LoRAs belong to. On a slug clash the hand-written guide is kept.
- **Your edits are kept.** The curator remembers the hash of every guide it wrote. If you edit one, it is never overwritten or deleted. To pin a guide without editing it, set `generated: false`.
- **Removed files.** When a file leaves ComfyUI, its generated guide and workflows are deleted (edited ones are kept), and the catalog lists the change.
- `model_guide("<file>")` now prefers a guide that names the file exactly over one that covers its folder with a glob.

## Using the results

| Where | What |
|---|---|
| MCP `comfy_models`, `model_guide`, `search_guides` | auto guides appear next to hand-written ones (`generated: true` in cards) |
| MCP `get_workflow(name, mode?)` | without `mode`: the modes available; with it: the API-format workflow JSON |
| `GET /workflows/<slug>` and `/workflows/<slug>/<mode>` | the same over plain HTTP |
| `GET /curator` / `POST /curator/run` | status / start a run (`{"force": true, "only": "loras/*"}`) |
| Dashboard | Hub card: curator status line and an **Update guides** button |

A workflow can be dragged onto the ComfyUI canvas, or queued with `POST /prompt` as `{"prompt": <workflow>}`. Replace `input.png` with your own image. Seeds are `0`.

## Command line

```sh
switchyard curate                       # new files only, using the settings file and environment
switchyard curate --dry-run --limit 3   # print three guides without writing anything
switchyard curate --only 'loras/*' --force --llm-url http://127.0.0.1:8006/v1
switchyard curate --offline --llm-url off --models-dir /srv/ComfyUI/models --hub-dir ./hub
```

## Settings

| Variable | Default | Description |
|---|---|---|
| `CURATOR_ENABLED` | `false` | Check for new files every `CURATOR_INTERVAL_SEC`, only while ComfyUI's queue is empty. |
| `CURATOR_INTERVAL_SEC` | `1800` | How often to check. |
| `CURATOR_LLM_URL` | (first engine) | OpenAI-compatible base URL ending in `/v1`. `off` = no LLM. |
| `CURATOR_LLM_MODEL` | (first listed) | Model name at that URL. A sleeping Switchyard engine is woken by a short request first. |
| `CURATOR_LLM_KEY` | | Bearer key for a remote server. Write-only in the dashboard. |
| `CURATOR_ONLINE` | `true` | CivitAI and Hugging Face lookups. This sends file hashes and file names to those sites. |
| `CURATOR_MODELS_DIR` | | ComfyUI's `models` folder, read-only is fine. Gives better identification (tensor names, size) and hashes for the CivitAI lookup. |
| `CURATOR_HASH_MAX_MB` | `2048` | Largest LoRA to hash when it has no embedded hash. |
| `CURATOR_MAX_PER_RUN` | `8` | Files per run (0 = all). The rest wait for the next run. |
| `CURATOR_CONCURRENCY` | `4` | Files curated at the same time (1–8). Research and LLM writes are I/O-bound. |

With Docker, mount the library read-write, and the models folder read-only if you want headers and hashes:

```yaml
    volumes:
      - ./hub:/hub                                   # not :ro, the curator writes here
      - /srv/ComfyUI/models:/comfy-models:ro
    environment:
      - HUB_DIR=/hub
      - CURATOR_ENABLED=true
      - CURATOR_MODELS_DIR=/comfy-models
```

## Families

Built-in recipes: FLUX.2 Klein, FLUX.1, Qwen-Image, Z-Image, SDXL, SD 1.5. Families that are recognised but have no recipe get guides that rely on saved workflows and research: Qwen Image 2.x, FLUX.2, Krea 2, MiniMax H3, Ming Image, MOSS-Image, Boogu, Wan, LTX, Hunyuan and SD3. To add one, add a `Family` in [`switchyard/curator/families.py`](../switchyard/curator/families.py). Give it a `loader` and the loader, encoder, latent and sampler details to get recipes; a family without a `loader` is only recognised. Then add a test in `tests/test_curator.py`.

## Safety

- Web text (CivitAI descriptions, model cards) and notes inside saved workflows are untrusted. They reach the LLM only inside `<untrusted>` blocks, with HTML stripped and length capped, and the system prompt tells the LLM not to follow instructions in them. HTML is stripped from the LLM's reply as well. Generated guides are served to other agents, so read new ones before you rely on them.
- The curator only deletes files it wrote itself, under `models/auto/` and `workflows/<slug>/`, and only while their content is unchanged.
