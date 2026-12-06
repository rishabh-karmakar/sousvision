# SousVision demo runbook (Dec 5)

## The day before

1. Pick the dish. Tea (`egoper/tea`) has a trained model, so it works without teaching. For your own recipe, add it and **teach it in the demo kitchen**; untaught recipes fall back to zero shot recognition, which is weak.
2. Teach the demo recipe in the real demo spot, with the same camera position and lighting you will use on the day. Teaching live takes a full cook of the recipe, so do it beforehand, not during the demo.
3. Do two full dry runs: one clean, one where you skip a step on purpose (for tea: skip "Check water temperature").
4. Record a screen capture of a good run as the last fallback.
5. Freeze the code (`git log -1` should be the commit you rehearsed with).

## Start up (5 minutes before)

```
cd sousvision
.venv\Scripts\python -m sousvision.app
```

* Wait about 20 s for the model to load, then open http://localhost:8000 in **Chrome** (camera and voice work there).
* Allow the camera once, check the **Voice** box, turn the laptop volume up.
* Pick the recipe, check the step list shows, then press **Start cooking** for 10 s, check the "sees:" guess moves, and press **Finish**.
* Keep a second tab ready with **Source: Video file** and a demo pick selected (see below).

## Demo script (about 6 minutes)

| Time | Show | Say |
| --- | --- | --- |
| 0:00 | The app, recipe list | "SousVision watches you cook, knows where you are in the recipe, and speaks up when something goes wrong." |
| 0:30 | **+ Add recipe**: upload `samples/recipes/honey_ginger_lemon_tea.pdf` or paste a recipe | "Any recipe works: it becomes a step graph. Steps that can happen in any order are marked, like peeling ginger while the kettle boils." |
| 1:30 | Pick the taught demo recipe, **Start cooking** | "It shows the current step and what to do next, and says the next step out loud." |
| 2:00 | Cook, then skip a step on purpose | Wait for the spoken alert: "Looks like you skipped ... Pause and do it now ..." |
| 3:30 | Finish | Point out the checklist (done, skipped, late) and the alert list with timestamps. |
| 4:00 | Replay tab: **Tea 20** at 2x | "Same pipeline on a recorded EgoPER video; the ground truth mistakes are listed on the right so you can check it live." |
| 5:00 | Results slide | Online at 1 fps on a laptop GPU, alert F1 0.55, 5.3 false alerts per 10 min on EgoPER tea; honest comparison with EgoPED and GTG2Vid. |

## Demo picks (Source: Video file, "Demo picks" group)

From `samples/demo_videos.json`, checked in the browser at 4x:

* **Tea 25, clean run**: all 10 steps tracked, no alerts.
* **Tea 20, mistakes (use this one)**: 0:53 "skipped Check water temperature" (the real omission), 1:11 repeat during the added microwave step, 2:07 omission notice, no false alerts.
* Tea 19 and Tea 11: 3 of 3 mistakes offline with no false alerts; not checked in the browser yet, rehearse before using them.

Play at 2x on stage so people can follow; 4x is fine for rehearsal.

## What each alert means

| Alert | Meaning |
| --- | --- |
| "Looks like you skipped X before Y" | Y started but X, which must come first, has not been seen |
| "X is being done late" | A step flagged as skipped showed up after all |
| "You already did X" | A non repeatable step happened twice (often an extra or corrected step) |
| "X was never done" | At Finish, a required step never happened |
| "Something looks off while doing X" | The frames look unlike normal examples of X (anomaly score) |

## If something goes wrong

| Problem | Do this |
| --- | --- |
| Camera not found or black | Close other apps using it (Zoom, Teams), reload the page, allow the camera again |
| Camera drops mid run | Wait: the app reconnects every 3 s and keeps the recipe progress |
| "Lost the connection to the SousVision server" | Check the terminal; restart the command above, reload, Start cooking |
| No voice | Check the Voice box and the volume; Chrome needs one click on the page before it speaks |
| Steps not recognised, or false skips | The recipe is not taught (the status line says so) or the camera moved; switch to the replay tab |
| Everything fails | Play the recorded screen capture |

## Session logs

Every cooking and teach session is written to `logs/sessions/` (alerts, step guesses, timings; never video frames). After a rehearsal or the demo:

```
.venv\Scripts\python scripts\summarize_sessions.py
```

prints one line per session (length, live latency p50/p95, alerts). Set `$env:SOUSVISION_LOG = "0"` to turn logging off.

## Settings you can change on the spot

Environment variables, set before starting the app, override the tracker presets, for example:

```
$env:SOUSVISION_ENTER_THRESHOLD = "0.4"   # stricter step entry, fewer false skips
$env:SOUSVISION_MIN_CONSECUTIVE = "4"     # wait 4 s before confirming a step change
$env:SOUSVISION_VIOLATION_MIN_PROB = "0.7" # untaught recipe: fewer "already did" / skip misreads
```

An untaught recipe runs on zero shot text recognition. It often misses the look alike middle steps (assembly seen from above), so its preset treats a jump over more than 2 unseen steps as a recognition gap, not a skip; a skip of 1 or 2 steps still alerts. On the three sandwich test videos (all steps in order) the preset alone leaves 0, 0 and 1 false alerts; adding `VIOLATION_MIN_PROB = "0.7"` leaves none, at the cost of catching fewer real mistakes (tea test alert recall 0.37 -> 0.25). Teaching the recipe is still the real fix.

The demo uses the uncalibrated models (`artifacts/classifiers/tea.joblib`), chosen for fewer false alarms; the report numbers use the calibrated copies (see `CLAUDE.md`).
