# Roadmap after the live MVP (optimization week Dec 1 to 5, then the paper)

Source: research notes from a side session on Nov 30 2026. **Papers and numbers below have not been checked yet; read the papers before relying on them.**

## Read first

* PROVIA (arXiv 2609.20638, Sep 2026). The closest competitor: it also tracks procedure state with a posterior for online mistake detection. It reportedly shows that the usual online protocol (cut each video at its first mistake) can be beaten by a fixed time rule. Consequences for us: evaluate on full videos, and always report a "trivial time rule" baseline and a "never alert" baseline.
* Also relevant: TI-PREGO (2411.02570), MistExit (2603.14252), EgoProactive (2606.04970). EgoProactive overlaps with our recovery suggestions and alert timing.
* Already read: EgoPED (CVPR 2024), GTG2Vid (ICCV 2025), Differentiable Task Graph Learning (2406.01486), CaptainCook4D (2312.14556), EgoMAGIC (2604.22036).

## Paper thesis (working)

Most false alarms come from a tracker that trusts noisy recognition too much. The fix: a calibrated, graph-constrained online decoder, plus a conformal confidence gate that sends only the uncertain frames to a VLM, all on a laptop GPU.

Working title: "Know When You Don't Know: Calibrated Online Mistake Detection for Recipe-Agnostic Cooking Assistants". Target: CVPR or ECCV egocentric video workshops.

## Implementation, in priority order

1. [ ] **Online HMM forward filter (M3b)**, an alternative to the rule tracker.
   * States: the steps, plus background, plus unknown.
   * Transitions follow the DAG edges, with small skip and back probabilities.
   * Emissions: the calibrated scores.
   * Alert when the probability of being off the graph stays high for N seconds.
   * Add an optional fixed-lag smoother of 2 to 5 s.
2. [ ] **Calibration.**
   * Fit the temperature on the training split (it is hand set in `factory.py` today).
   * Split-conformal step sets: when a set holds more than one step, abstain or escalate. This replaces the ad hoc `GateConfig` thresholds.
3. [ ] **Temporal context.** Pool SigLIP embeddings over 4 to 8 s windows, or train a tiny causal head over frozen features.
4. [ ] **Encoder sweep.** SigLIP2 as a drop-in replacement, EgoVLPv2, InternVideo2-small. The EgoPER I3D and VideoCLIP features serve as reference points.
5. [ ] **Hand and object crop embeddings**, concatenated with the full-frame embedding.
6. [ ] **Async VLM** (local Qwen2.5-VL-3B 4-bit or SmolVLM2). Late answers update the state at the frame they describe, instead of blocking the tick.
7. [ ] **Evaluation protocol.**
   * full videos and official splits;
   * alert-level scoring with a tolerance window;
   * false alerts per minute and detection delay;
   * per-task results with confidence intervals;
   * EDA and AUC for comparison with EgoPED.

## Experiments and figures

* **Headline figure:** alert F1 against injected recognition noise, rule tracker vs HMM.
* Accuracy against the share of frames escalated, for each gate type.
* Reliability diagrams before and after calibration.
* Ablations:
  * graph source: LLM-parsed vs learned (DTGL style) vs annotated;
  * Teach mode one-shot vs cross-subject vs zero-shot;
  * with and without hand crops.
* Compute table: FPS, VRAM, and dollars per minute.

## Rough six-week plan

1. Protocol and baselines (including the time-rule and never-alert baselines).
2. Encoders, temporal pooling, calibration.
3. HMM and the noise study.
4. Conformal gate and cascade.
5. Ablations, plus all 5 EgoPER tasks through the I3D features.
6. Error analysis and writing.

## Demo week (Dec 1 to 5), from the MVP plan

* [ ] Tea evaluation: text, proto and hybrid scorers; `--no-graph` and `--no-anomaly` ablations; oracle upper bound (`OracleScorer` + `scripts/run_oracle_eval.py`).
* [ ] `scripts/make_results_table.py` with the EgoPED tea reference (EDA 56.0, AUC 66.0).
* [ ] Tune `TrackerConfig` and the temperatures on validation and on taught runs, and expose them in the app.
* [ ] Optional Ollama-backed recipe parsing and recovery advice.
* [ ] Rehearsal, backup recording, 2 replay videos ready, code freeze Dec 4.
