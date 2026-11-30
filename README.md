# SousVision

Online, recipe agnostic mistake detection in cooking video. A camera watches you cook, SousVision tracks where you are in the recipe, and it speaks up when you skip a step, do one out of order or repeat one, with a suggestion to save the dish.

COMSE6998 007 LLM Based Generative AI Systems, Fall 2026. Rishabh Karmakar, Nikhilesh Kumar, Ishita Nandwani.

## Setup

```bash
python -m venv .venv --system-site-packages   # reuses an installed CUDA torch if you have one
.venv/Scripts/activate                          # Windows; source .venv/bin/activate elsewhere
pip install -e ".[model,app,llm,dev]"
pytest -q
```

On new GPUs (RTX 50 series) install a CUDA 12.8 build of torch first.

## Run the app

```bash
python -m sousvision.app                      # hybrid scorer, http://localhost:8000
python -m sousvision.app --scorer scripted    # no model: scripted walk that skips a step
```

In the browser:

* **Start cooking** with the camera, or switch **Source** to *Video file* to replay an EgoPER video (or any mp4) through the same pipeline. EgoPER replays show the ground truth errors next to SousVision's alerts.
* **Teach** (do this once in the kitchen you demo in): pick the recipe, press Teach, cook it once and tap each step as you start it, tap *Between steps* in between, then *Finish teaching*. SousVision learns prototypes for your kitchen and uses them for that recipe from then on. Zero shot recognition alone is weak (about 23% frame accuracy on EgoPER tea), so teaching matters.
* **Add a recipe**: upload a `.txt`, `.md` or `.json` file, or paste any recipe (numbered steps, a web page's instructions, or plain sentences). SousVision splits it into visible steps; you check them, rename, reorder or delete steps, and tick *any order* for steps that need not wait for the one above. Saved recipes go to `recipes/custom/` and work like any other: "Next:" guidance, alerts, and Teach mode. Without an LLM a rule based parser is used (words like "Meanwhile" mark any order). For better parsing of prose recipes, run a local model through Ollama: `python -m sousvision.app --llm qwen3.5:9b` (about a minute per recipe on a laptop GPU).

Phone camera: browsers only allow the camera on HTTPS or localhost. Pass `--ssl-keyfile/--ssl-certfile` (e.g. from `mkcert`) or use a tunnel.

## EgoPER data

```bash
# arrange the download (EgoPer/, Tea/, Pinwheel/ next to this repo) into data/EgoPER
python scripts/prepare_egoper.py --src .. --out data/EgoPER
python scripts/build_egoper_recipes.py --root data/EgoPER

# SigLIP embeddings at 1 fps, prototypes from normal training videos
python scripts/extract_embeddings.py --root data/EgoPER --task tea --fps 1
python scripts/build_prototypes.py --root data/EgoPER --task tea \
    --emb-dir artifacts/embeddings/siglip-base/tea

# replay one video from the command line, alerts next to ground truth
python scripts/replay_video.py --video data/EgoPER/tea/trim_videos/tea_u1_a2_error_004.mp4 \
    --recipe egoper/tea --scorer hybrid

# offline evaluation
python scripts/run_egoper_eval.py --root data/EgoPER --task tea \
    --emb-dir artifacts/embeddings/siglip-base/tea --scorer hybrid \
    --prototypes artifacts/prototypes/tea.npz
```

Only tea ships official splits; `prepare_egoper.py` uses the normal videos missing from both official lists as validation.

No data yet? `python scripts/make_synthetic.py` creates a small synthetic dataset in the same layout.

See `CLAUDE.md` for the architecture, metrics, experiments and milestones.

## Acknowledgements

EgoPER dataset and task graphs: Lee et al., "Error Detection in Egocentric Procedural Task Videos", CVPR 2024.
