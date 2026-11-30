# SousVision: context for Claude Code

SousVision watches someone cook through a phone or laptop camera, tracks where they are in a recipe, and speaks up when a step is skipped, done out of order, repeated, or looks wrong, with a suggestion to save the dish. It is the final project for COMSE6998 007, LLM Based Generative AI Systems (Columbia, Fall 2026), by Rishabh Karmakar, Nikhilesh Kumar and Ishita Nandwani. The proposal is in `docs/proposal.tex`.

The grading rewards a working demo, a clear presentation with baselines, ablations and confidence intervals, and a reproducible repo. Keep all three in mind when making changes.

## Current status (live MVP, Nov 30 2026; demo Dec 5, report Dec 15)

Built and tested (35 tests, no GPU or network needed):

* Recipe step graph (`graph.py`), LLM recipe parser with a heuristic fallback (`recipe_parser.py`).
* Zero shot scorer from SigLIP text prompts, few shot prototype scorer in the spirit of EgoPED, and a hybrid (`scorer.py`).
* Online graph constrained tracker that raises skipped, out of order, repeated, omitted and anomaly alerts (`tracker.py`).
* Confidence gate plus optional VLM escalation through any OpenAI compatible endpoint (`gate.py`, `llm.py`).
* Recovery suggestions, template based or LLM based (`recovery.py`).
* One shared pipeline for live and offline use (`pipeline.py`).
* EgoPER loader, task graphs, metrics and an offline evaluator (`egoper/`).
* Live web app: FastAPI and WebSocket, browser camera at 1 fps, spoken alerts, live checklist, paste a recipe (`app/`).
* Synthetic EgoPER style data generator so everything runs before the real data arrives.

Added for the live MVP (Nov 30 2026):

* Teach mode in the app: cook the recipe once, tap each step, prototypes are fit from those frames and saved to `artifacts/prototypes/taught/<recipe>.npz`; hybrid and proto sessions use them first. Zero shot text alone gets about 23% frame accuracy on EgoPER tea, so teaching is what makes the live demo work.
* "Next:" guidance (`OnlineTracker.next_steps`, `state()["next"]`): skipped steps still owed first, then steps whose predecessors have started. Spoken when a step finishes.
* Video replay in the app (Source: Video file, EgoPER list with ground truth) and `scripts/replay_video.py`; video time is the pipeline clock.
* `scripts/prepare_egoper.py` arranges the download into `data/EgoPER` with directory junctions; tea has official training/test, validation = remaining normal videos. Other tasks have no splits or videos yet.
* `python -m sousvision.app --scorer hybrid|text|scripted`; the model preloads at startup; default paths resolve against the repo.
* Any recipe (core requirement, high priority): upload `.txt/.md/.json` or paste, review in an editor (rename, reorder, delete, "any order"), saved to `recipes/custom/<slug>.json`. Graphs from the editor are ordered groups (`StepGraph.from_groups`); steps in a group can happen in any order. The rule based parser handles prose, wrapped lines, inline and quantity ingredient lines, and "Meanwhile" (any order). Optional LLM parsing: `python -m sousvision.app --llm qwen3.5:9b` uses Ollama's native `/api/chat` (thinking off, 4096 context; the OpenAI compatible endpoint runs out of memory on 8 GB). It shares the GPU with SigLIP and takes about 35 to 80 s per recipe, with much better step splitting and ordering on prose. Recovery advice stays on templates unless `SOUSVISION_RECOVERY_LLM=1`, since a local model would hold each alert for over a minute.
* Oatmeal task graph fixed to match `task_graph.txt`. transformers 5.x support in `SiglipEncoder`.

* Step classifier (`classifier.py`, `scripts/recognition_study.py`): logistic regression on SigLIP embeddings with 3 s causal pooling, chosen by grouped CV on training videos. Tea test step accuracy 54% vs 36% for single-frame prototypes. Saved to `artifacts/classifiers/<task>.joblib`; Teach mode also fits one (`taught/<recipe>.joblib`). The app prefers a classifier when one exists. With the old tracker: alert F1 0.52, 8.4 false alerts per 10 min; with the tuned tracker from the `tracker-tuning` worktree (not merged yet): F1 0.43, 3.7 false alerts per 10 min. Those comparisons were made on the test split, so rerun `scripts/tune.py` with the classifier before reporting.

Next (Dec 1 to 5): tea eval numbers (text, proto, hybrid, ablations, oracle upper bound), tune `TrackerConfig` and temperature on validation and on taught runs, results table, rehearsal. Demo Dec 5.

Not built yet: see Milestones below.

## Architecture

```
recipe text --LLM--> StepGraph (steps + precedence edges)
                                   |
camera 1 fps -> SigLIP encoder -> scorer -> confidence gate --unsure--> VLM (cloud, optional)
                                   |                                       |
                                   +---------------> OnlineTracker <-------+
                                                         |
                                     alerts + recovery suggestion -> voice, checklist, timeline
```

Probabilities always use the label order `[0, *graph.ids]`, where 0 is background. Every scorer, the tracker and the prototype files share that order; `SousVision.__init__` asserts it.

## Repo map

| Path | What it does |
| --- | --- |
| `src/sousvision/graph.py` | `Step`, `StepGraph` (DAG, AND semantics on predecessors), JSON io |
| `src/sousvision/tracker.py` | `OnlineTracker`: EMA smoothing, hysteresis, graph checks, events |
| `src/sousvision/scorer.py` | `TextScorer`, `PrototypeScorer` (k means per step, anomaly z score), `HybridScorer`, `ScriptedScorer` (no model demo) |
| `src/sousvision/encoder.py` | `SiglipEncoder` (lazy torch import, optional LoRA adapter), `FakeEncoder` |
| `src/sousvision/gate.py` | `ConfidenceGate` (top1 and margin, cooldown), `VLMEscalator` |
| `src/sousvision/pipeline.py` | `SousVision`: image or embedding to `TickResult`, UI `state()` |
| `src/sousvision/egoper/` | `data.py` loader, `task_graphs.py`, `metrics.py`, `evaluate.py`, `synthetic.py` |
| `src/sousvision/app/` | `server.py` and `static/` (plain HTML, CSS, JS, no build step) |
| `scripts/` | `extract_embeddings.py`, `build_prototypes.py`, `run_egoper_eval.py`, `build_egoper_recipes.py`, `make_synthetic.py` |
| `recipes/demo/` | Hand written demo recipes (tea, quesadilla) for the live app |
| `tests/` | Unit and end to end tests; must stay runnable without GPU, network or data |

## Commands

```bash
# setup (Python 3.10+)
pip install -e ".[model,app,llm,dev]"
pytest -q

# no data, no GPU: synthetic end to end
python scripts/make_synthetic.py --out data/synthetic
python scripts/build_prototypes.py --root data/synthetic/data --task quesadilla --emb-dir data/synthetic/emb
python scripts/run_egoper_eval.py --root data/synthetic/data --task quesadilla \
    --emb-dir data/synthetic/emb --scorer proto --prototypes artifacts/prototypes/quesadilla.npz

# live app without a model (scripted walk through a recipe, skips step 3)
SOUSVISION_SCORER=scripted uvicorn sousvision.app.server:app --port 8000

# live app with SigLIP zero shot
SOUSVISION_SCORER=text uvicorn sousvision.app.server:app --host 0.0.0.0 --port 8000
```

Phone camera: browsers only allow the camera on HTTPS or localhost. Use `mkcert` and pass `--ssl-keyfile/--ssl-certfile` to uvicorn, or a tunnel (cloudflared, ngrok), then open the URL on the phone.

Optional LLM and VLM (recipe parsing, recovery advice, escalation), any OpenAI compatible server:

```bash
export SOUSVISION_LLM_BASE_URL=http://localhost:8001/v1   # e.g. vLLM
export SOUSVISION_LLM_API_KEY=EMPTY
export SOUSVISION_LLM_MODEL=Qwen/Qwen2.5-3B-Instruct
export SOUSVISION_VLM_MODEL=Qwen/Qwen2.5-VL-7B-Instruct   # run this one in the cloud
```

Everything falls back gracefully when these are unset.

## EgoPER

* Access: email lee.shih@northeastern.edu (name, institution, advisor, position, an email that can open OneDrive, purpose). The link expires in two weeks, so download everything at once: `annotation.json`, `active_object.json`, the split files, `trim_start_end.txt`, `{task}_videos.zip`, and `task_graph.txt`. The Sep 2025 update also has I3D and VideoCLIP features.
* Layout expected by our loader (same as the official repo): `<root>/annotation.json`, `<root>/<task>/{training,validation,test}.txt`, `<root>/<task>/frames_10fps/<video_id>/*.png`. Frames come from `ffmpeg -vf fps=10`; `extract_embeddings.py` can also decode `trim_videos/*.mp4` directly.
* Tasks: coffee, oatmeal, pinwheels, quesadilla, tea. Action id 0 is background. Action ids 1 to last-1 are steps.
* Task graphs in `egoper/task_graphs.py` come from the official `metric_vis.py`. The older copy in their `eval_utils.py` differs for oatmeal and pinwheels. When the data arrives, check against `task_graph.txt` and fix the table if needed.
* Error types (`action_type` > 0): slip, correction, modification, addition (EgoPER has no explicit order error). Omissions are not segments; they are steps missing from a video.
* Which part of SousVision catches what: omissions come from the graph (skipped and omitted alerts); additions often show up as repeats; slips, corrections and modifications need the prototype anomaly score. Report metrics per error type.
* Official code: github.com/robert80203/EgoPER_official (ActionFormer backbone, 2 prototypes per step, contrastive step prototype learning). It ships no license, so do not copy code from it. Our metrics in `egoper/metrics.py` are reimplemented from the paper and code behaviour.

### Metrics

| Metric | Where | Notes |
| --- | --- | --- |
| EDA | `metrics.eda` | Per ground truth segment: any predicted error frame inside equals the segment being an error |
| Micro frame AUC | `metrics.micro_auc` | ROC over all frames from a continuous score (graph flag max anomaly) |
| Omission IoU, accuracy | `metrics.omission_iou_acc` | Predicted omitted = graph steps never started |
| Alert precision, recall, F1 | `metrics.match_alerts` | Alert must fire between error start and 10 s after its end. Omissions use the first dependent step's segment as their interval |
| Detection delay, share within 10 s, false alerts per 10 min | `evaluate.summarize` | Live usefulness |
| Step frame accuracy, escalation rate, decide latency p50/p95 | `evaluate.summarize` | Recognition, cascade cost, speed |
| 95% bootstrap CI | `metrics.bootstrap_ci` | Over videos; add paired tests when comparing systems |

Published EgoPED numbers (EDA, micro AUC per task) are the external baseline; copy them from the paper into the results table, do not recompute.

## Hardware and budget

One local NVIDIA GPU with 8 GB. SigLIP base in fp16 uses well under 2 GB. Cache embeddings at 1 fps once and run every ablation from the cache. Large VLMs (7B and up) run in the cloud and only on gated frames. Fine tuning on 8 GB: LoRA on SigLIP is fine; QLoRA only on LLMs of about 3B or smaller, anything bigger needs cloud credits.

## Research questions and the experiment for each

| Question | How to run it |
| --- | --- |
| Does tracking through the step graph beat a stateless model? | `run_egoper_eval.py` default vs `--no-graph` |
| Zero shot vs few shot recognition | `--scorer text` vs `--scorer proto` vs `--scorer hybrid` |
| Does the anomaly score add to the graph? | default vs `--no-anomaly` |
| Fine tuning (LoRA on SigLIP) vs zero shot | `extract_embeddings.py --lora ...`, then the same eval |
| Latency: frame rate and confirmation window | re-extract at `--fps 0.5/1/2`; `--min-consecutive 1/2/3` |
| Cascade: accuracy vs cost | gate thresholds in `GateConfig`, escalation rate, VLM on vs off (live or a cached clip subset) |
| LLM step graphs vs annotated graphs | parse EgoPER recipe text with `recipe_parser`, compare edges with `task_graphs.py` (edge precision, recall, F1), then evaluate with the LLM graph |
| Real world impact | user study in the proposal; log sessions from the app (TODO) |

## Milestones (report and repo due Dec 15)

- [x] M1 Recipe representation: graph, parser, demo recipes
- [x] M2 Visual monitoring MVP: encoder, scorers, gate, live app
- [x] M3a Temporal reasoning: rule based tracker with confidence hold
- [ ] Get EgoPER, extract embeddings for all 5 tasks, run text, proto and hybrid baselines (first priority)
- [ ] Tune `TrackerConfig` and `GateConfig` on the validation split only, then report test
- [ ] M3b HMM or Viterbi style decoder with a graph shaped transition prior; compare with the rule tracker
- [ ] M4 LoRA fine tune of SigLIP on EgoPER training clips (`scripts/finetune_lora.py`, not written yet)
- [ ] LLM graph quality experiment (edge F1 against `task_graphs.py`)
- [ ] Session logging in the app (frames off by default, events and timings on) for the user study
- [ ] Async VLM escalation in the server (it currently blocks the tick)
- [ ] Results table, ROC plots and per error type breakdown for the report
- [ ] Demo video: live run catching a skipped step, a repeat, a clean run, and a pasted recipe

## Known behaviour and pitfalls

* A misrecognized slip can look like a later step and trigger a false skip. `TrackerConfig.violation_min_prob` holds low confidence graph violations; tune it on validation.
* EgoPER omissions have no timestamps, so alert matching uses the first dependent step as the interval (`evaluate.error_intervals`).
* Softmax temperature matters a lot. At 0.03 the probabilities were flat and the tracker never confirmed a step; defaults are now 0.01 (text) and 0.005 (prototypes) in `factory.py`. Sweep them on validation.
* First tea test numbers (Nov 30, untuned, `results/tea_*.json`): hybrid EDA 70.8 [67.8, 73.8], AUC 55.0, alert F1 0.50, 4.4 false alerts per 10 min; proto EDA 55.5, alert F1 0.46. Step frame accuracy is only 23 to 29%, so recognition is the bottleneck; steps 6 to 9 of tea (steep, bin, honey, stir) are often missed and cause false skip alerts.
* Repeatable steps (stir, flip) never raise repeat alerts, and returning to a step after only repeatable side steps counts as a continuation.

## Conventions

* Live and offline must keep using the same `SousVision` pipeline, so benchmark numbers describe the demo.
* Tests run with no GPU, network or dataset. Use `FakeEncoder`, `ScriptedScorer` or `egoper/synthetic.py`.
* Never commit `data/`, `artifacts/` or `results/` (see `.gitignore`); commit configs and scripts that recreate them.
* Every experiment is a script plus flags that writes JSON to `results/`; the report reads from those files.
* New dependencies go in the right extra in `pyproject.toml`; the core stays numpy, scikit-learn and Pillow.
* Prose written for Rishabh (report, slides, README) avoids em dashes.
