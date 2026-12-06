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

* Tea evaluation (Nov 30, `results/table.md`, recipe below): text, proto, hybrid, classifier, the no graph and no anomaly ablations, an oracle upper bound (ground truth steps through the tracker, with a segment noise sweep pooled over 5 seeds), and three trivial baselines (never alert, one alert at a fixed time, flag every frame). EDA now follows the official code (mean over a 41 threshold sweep), plus balanced EDA, video bootstrap CIs on EDA, AUC and alert F1, per error type tables, paired bootstrap tests against the hybrid, and an SVG ROC figure.

Next (Dec 1 to 5): rerun the table after the tracker tuning merges, rehearsal. Demo Dec 5.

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
| `scripts/` | `extract_embeddings.py`, `build_prototypes.py`, `run_egoper_eval.py`, `run_classifier_eval.py`, `run_oracle_eval.py`, `run_baselines.py`, `make_results_table.py`, `plot_roc.py`, `build_egoper_recipes.py`, `make_synthetic.py` |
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
| EDA | `metrics.eda`, `metrics.sweep_counts` | Per ground truth segment: any predicted error frame inside equals the segment being an error. The official code reports the mean over a 41 threshold sweep (`EDA_sweep`); `EDA_thr` is one threshold |
| Balanced EDA | `metrics.balanced_eda_from_counts` | Mean of error segment recall and normal segment accuracy. About 85% of tea segments are normal, so plain EDA gives a silent system 83.7; balanced EDA gives any constant predictor 50. Use it to compare systems |
| Micro frame AUC | `metrics.micro_auc` | ROC over all frames from a continuous score (graph flag max anomaly) |
| Omission IoU, accuracy | `metrics.omission_iou_acc` | Predicted omitted = graph steps never started |
| Alert precision, recall, F1 | `metrics.match_alerts` | Alert must fire between error start and 10 s after its end. Omissions use the first dependent step's segment as their interval |
| Detection delay, share within 10 s, false alerts per 10 min | `evaluate.summarize` | Live usefulness |
| Step frame accuracy, escalation rate, decide latency p50/p95 | `evaluate.summarize` | Recognition, cascade cost, speed |
| 95% bootstrap CI | `metrics.video_bootstrap`, `metrics.paired_bootstrap` | Resample whole videos. `make_results_table.py` runs paired tests against the hybrid |
| Per error type | `summarize()["per_type"]` | Share of error segments flagged and alert recall, per EgoPER error type plus omissions |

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
- [x] Results table, ROC plots and per error type breakdown for the report
- [ ] Demo video: live run catching a skipped step, a repeat, a clean run, and a pasted recipe

## Known behaviour and pitfalls

* A misrecognized slip can look like a later step and trigger a false skip. `TrackerConfig.violation_min_prob` holds low confidence graph violations; tune it on validation.
* EgoPER omissions have no timestamps, so alert matching uses the first dependent step as the interval (`evaluate.error_intervals`).
* Softmax temperature matters a lot. At 0.03 the probabilities were flat and the tracker never confirmed a step; defaults are now 0.01 (text) and 0.005 (prototypes) in `factory.py`. Sweep them on validation.
* Tracker settings are per recogniser (`TrackerConfig.preset`, `tracker.PRESETS`). `SousVision` picks them from the scorer when no config is passed; `run_egoper_eval.py` and `replay_video.py` pass `--scorer`. The class defaults are tuned for the step classifier and also run the oracle. Every other recogniser keeps the original hand set values ("untuned"), because the classifier tuning made zero shot text and hybrid nearly silent (tea test recall 0.54 -> 0.11 and 0.44 -> 0.20). An untaught custom recipe runs on text, so teach any recipe used in a demo. Text has its own "zero_shot" preset (Dec 6): untuned plus `max_skip_alert` 2, because positive sandwich runs ended in a big false SKIPPED plus OMITTED alerts when look alike middle steps were never confirmed (5/4/5 alerts -> 0/1/0; tea text alert F1 0.434 -> 0.433, false alerts 13.1 -> 4.7 per 10 min, omission alert recall 0.56 -> 0.33). Env vars and `--tracker-config` still override a preset.
* Frame error flags for EDA, AUC and error F1 come from `OnlineTracker.frame_predictions`, which by default also paints the step that revealed a skip or an out of order move. Painting only repeats and anomalies (`paint=FRAME_ERROR_TAGS`) looked more principled but collapsed error segment F1 on tea (oracle 34.2 -> 2.4, classifier 14.6 -> 13.6, ablation in `results/ablation_paint_own_frames_2026-11-30/`): in EgoPER the revealing step is usually annotated as an error itself, because slips, corrections and modifications push the sequence off the graph.
* Tea test numbers (Nov 30, untuned tracker, `results/table.md`). Balanced EDA (sweep): hybrid 61.1 [58.4, 64.2], classifier 59.6, proto 61.2, text 59.7, oracle 60.6, fixed time baseline 59.6. None of these differ significantly from the hybrid. Alert F1: hybrid 0.50 (4.4 false alerts per 10 min), classifier 0.52 (8.4), fixed time 0.36 (p 0.003 vs hybrid). Micro AUC is 53 to 56 for every system.
* Recognition is not the only bottleneck. With perfect step labels (the oracle), the graph rules flag only 17% of slip segments and 44% of modifications, and alert recall is 0.38. Better step recognition (classifier 36% vs hybrid 23% through the tracker) does not move balanced EDA. The gain has to come from detecting errors within a segment (anomaly score, slips, corrections, modifications).
* Anomaly alerts never fire at `anomaly_threshold` 0.8 (hybrid and `--no-anomaly` raise the same alerts). The anomaly frame score still helps: graph only balanced EDA is 56.1, below the hybrid (p < 0.001).
* Tea training (42) and validation (3) hold no error videos; all 32 error videos are in test. Validation can tune false alerts only. The fixed time baseline picks t leave one video out on test.
* Plain EDA rewards silence: never alert scores 83.7 (sweep), above the published EgoPED 56.0. Report balanced EDA next to it.
* Reproduce the table (about 10 minutes): `run_oracle_eval.py --noise 0 0.1 0.2 0.3 --seeds 5`, `run_baselines.py`, `run_egoper_eval.py --scorer text|proto|hybrid --prototypes artifacts/prototypes/tea.calibrated.npz` plus hybrid `--no-graph` and `--no-anomaly`, `run_classifier_eval.py --classifier artifacts/classifiers/tea.calibrated.joblib --w-text 0` and `0.3`, then `make_results_table.py` and `plot_roc.py`. The current `results/table.md` (Nov 30) uses the calibrated models.
* Anomaly calibration (`scripts/calibrate_anomaly.py`, results in `results/anomaly_calibration_tea_*.json`): per step z at the 90th percentile of held out normal frames, slope 6, chosen by grouped CV over training and validation videos for at most 2 anomaly alerts per 10 min (never test). It writes into `--model` in place, so copy `*.uncalibrated.*` to `*.calibrated.*` first. On tea test (one look) it raised segment detection a lot (classifier: modification 0.58 -> 0.89, slip 0.67 -> 0.88), AUC 55.9 -> 59.6 and balanced EDA 58.9 -> 62.2, but false alerts went 5.3 -> 8.4 per 10 min and error F1@0.5 14.6 -> 11.4. Demo decision (Nov 30): the app uses the uncalibrated `tea.joblib` / `tea.npz` (fewer false alarms); the report uses the calibrated copies.
* Graph alignment error detector (`align.py`, Dec 1): online Viterbi over (finished steps, current step, normal/error) plus segment scores (low probability of the expected step, unusual duration), threshold from held out normal videos. EgoPER VideoCLIP, settings chosen leave one task out (`scripts/eval_align.py`, `results/align_summary.md`): error F1@0.5 mean 24.5 vs 20.9 graph only tracker, GTG2Vid 33.6 (offline). Live: `SousVision(aligner=AlignMonitor)` adds anomaly alerts; the app loads `<classifier>.align.json` from `scripts/fit_aligner.py` (alert budget 2 per 10 min on normal videos), `SOUSVISION_ALIGN=0` turns it off. Tea SigLIP live pipeline test: alert F1 0.54 -> 0.56, recall 0.51 -> 0.61, false alerts 5.3 -> 7.9 per 10 min.
* Repeatable steps (stir, flip) never raise repeat alerts, and returning to a step after only repeatable side steps counts as a continuation.

## Conventions

* Live and offline must keep using the same `SousVision` pipeline, so benchmark numbers describe the demo.
* Tests run with no GPU, network or dataset. Use `FakeEncoder`, `ScriptedScorer` or `egoper/synthetic.py`.
* Never commit `data/`, `artifacts/` or `results/` (see `.gitignore`); commit configs and scripts that recreate them.
* Every experiment is a script plus flags that writes JSON to `results/`; the report reads from those files.
* New dependencies go in the right extra in `pyproject.toml`; the core stays numpy, scikit-learn and Pillow.
* Prose written for Rishabh (report, slides, README) avoids em dashes.
