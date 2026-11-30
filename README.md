# SousVision

Online, recipe agnostic mistake detection in cooking video. A camera watches you cook, SousVision tracks where you are in the recipe, and it speaks up when you skip a step, do one out of order or repeat one, with a suggestion to save the dish.

COMSE6998 007 LLM Based Generative AI Systems, Fall 2026. Rishabh Karmakar, Nikhilesh Kumar, Ishita Nandwani.

## Quick start

```bash
pip install -e ".[model,app,llm,dev]"
pytest -q

# try the app with no GPU (a scripted run that skips a step)
SOUSVISION_SCORER=scripted uvicorn sousvision.app.server:app --port 8000
# open http://localhost:8000, pick demo/tea, press Start cooking

# real model (SigLIP zero shot)
SOUSVISION_SCORER=text uvicorn sousvision.app.server:app --host 0.0.0.0 --port 8000
```

## Evaluate on EgoPER

```bash
python scripts/extract_embeddings.py --root data/EgoPER --task quesadilla --fps 1
python scripts/build_prototypes.py --root data/EgoPER --task quesadilla \
    --emb-dir artifacts/embeddings/siglip-base/quesadilla
python scripts/run_egoper_eval.py --root data/EgoPER --task quesadilla \
    --emb-dir artifacts/embeddings/siglip-base/quesadilla \
    --scorer hybrid --prototypes artifacts/prototypes/quesadilla.npz
```

No data yet? `python scripts/make_synthetic.py` creates a small synthetic dataset in the same layout.

See `CLAUDE.md` for the architecture, metrics, experiments and milestones.

## Acknowledgements

EgoPER dataset and task graphs: Lee et al., "Error Detection in Egocentric Procedural Task Videos", CVPR 2024.
