// SousVision browser client.
// Source is the camera or a video file. Either way the page grabs one JPEG per
// second (of video time) and sends it over the WebSocket; the server runs the
// shared pipeline and sends back the recipe state and new alerts.
const $ = (id) => document.getElementById(id);
const SHORT_SIDE = 384;   // downscale before sending

let ws = null, timer = null, stream = null;
let mode = null;          // "cook" | "teach" | null
let teachLabel = 0;       // label tapped in Teach mode (0 = between steps)
let recipe = null;        // current recipe JSON
let nextT = 0;            // next video time to send a frame at (replay)
let truth = null;         // known mistakes for sample videos
let sent = [];            // frames sent this session (video source), to rebuild after seeking back
let rebuilding = 0;       // replies still due from a rebuild; alerts stay quiet meanwhile
let videos = [];
let llmOn = false;        // server reads recipes with an LLM (slow, better ordering)

// ------------------------------------------------------------------ recipes
async function loadRecipes(select, quiet) {
  const r = await fetch("/api/recipes").then((x) => x.json());
  $("recipe").innerHTML = r.recipes.map((k) =>
    `<option value="${k}">${recipeLabel(k)}${r.taught.includes(k) ? " (taught)" : ""}</option>`).join("");
  if (select) $("recipe").value = select;
  llmOn = r.llm;
  if (!quiet) setStatus(`Scorer: ${r.scorer}${r.vlm ? " + VLM" : ""}${r.llm ? ", recipes read by LLM" : ""}`);
}

// Friendly names: "egoper/tea" -> "Tea (sample)", "custom/garlic_pasta" -> "Garlic pasta"
function recipeLabel(key) {
  const [group, name] = key.includes("/") ? key.split("/") : ["", key];
  const nice = name.replace(/[_-]+/g, " ").replace(/^./, (c) => c.toUpperCase());
  return nice + ({ egoper: " (sample)", demo: " (demo)" }[group] || "");
}

// "tea_u1_a1_error_017" -> "Tea 17, with mistakes"
function videoLabel(v) {
  const n = Number(v.id.split("_").pop());
  const task = v.task.replace(/^./, (c) => c.toUpperCase());
  return `${task} ${isNaN(n) ? v.id : n}${v.error ? ", with mistakes" : ", clean run"}`;
}

async function showRecipe(key) {
  recipe = await fetch(`/api/recipes/${key}`).then((x) => x.json());
  renderSteps(recipe.steps.map((s) => ({ ...s, status: "todo" })));
}

function renderSteps(steps) {
  const n = steps.length;
  const fin = steps.filter((s) => s.status === "done" || s.status === "late").length;
  const act = steps.findIndex((s) => s.status === "active");
  $("progress").textContent = n ? (act >= 0 ? `Step ${act + 1} of ${n}` : `${fin} of ${n} done`) : "";
  $("meterFill").style.width = n ? `${(100 * fin) / n}%` : "0";
  ui.ring(n ? fin / n : 0);
  const isDone = (s) => s.status === "done" || s.status === "late";
  const fresh = steps.filter((s) => isDone(s) && prevStatus[s.id] && !isDone({ status: prevStatus[s.id] })).map((s) => s.id);
  $("steps").innerHTML = steps.map((s) => `<li class="${s.status}${fresh.includes(s.id) ? " just" : ""}" data-id="${s.id}" tabindex="0" role="button" aria-expanded="${ui.open === s.id}"><span class="st-name">${s.name}</span><span class="st-tag">${({todo:"",active:"now",done:"done",skipped:"skipped",late:"late"})[s.status] || ""}</span>${ui.open === s.id ? ui.detail(s) : ""}</li>`).join("");
  if (!quietNow && mode === "cook") {
    for (const s of steps) if (s.status === "skipped" && prevStatus[s.id] && prevStatus[s.id] !== "skipped") ui.mark("skip", s.name);
    const done = fresh.map((id) => steps.find((x) => x.id === id));
    for (const s of done) ui.mark(s.status === "late" ? "late" : "done", s.name);
    // one celebration per update, even when several steps finish at once
    if (done.length) {
      const last = done[done.length - 1];
      const li = $("steps").querySelector(`[data-id="${last.id}"]`);
      if (n && fin === n) ui.celebrate(null, true, "Recipe complete. Lovely work!");
      else ui.celebrate(li, false, done.length > 1 ? `${done.length} steps done` : `${last.name}: done`);
    }
  }
  prevStatus = Object.fromEntries(steps.map((s) => [s.id, s.status]));
}
let prevStatus = {};

function renderEvents(events) {
  $("events").innerHTML = events.slice().reverse().map((e) =>
    `<li><b>${fmt(e.t)}</b> ${e.message}${e.suggestion ? `<small>${e.suggestion}</small>` : ""}</li>`).join("");
}

const fmt = (t) => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, "0")}`;
const setStatus = (s) => { $("status").textContent = s; };

let quietNow = false;     // true while handling a reply to a rebuild after seeking back
function say(text, interrupt) {
  if (quietNow || !$("voice").checked || !("speechSynthesis" in window)) return;
  if (interrupt) speechSynthesis.cancel();
  speechSynthesis.speak(new SpeechSynthesisUtterance(text));
}

// "Next:" guidance. Steps owed because they were skipped come first.
let doneIds = new Set();
function renderNext(msg) {
  const next = msg.next || [];
  const box = $("next");
  if (!next.length) {
    box.innerHTML = msg.steps.every((s) => s.status === "done" || s.status === "late")
      ? "All steps done." : "";
    box.classList.toggle("hidden", !box.innerHTML);
  } else {
    box.innerHTML = `<span class="next-label">Next</span> ` + next.map((s) =>
      `<span class="${s.owed ? "owed" : ""}">${s.owed ? "go back and " : ""}${s.name}</span>`).join(" or ");
    box.classList.remove("hidden");
  }
  const done = new Set(msg.steps.filter((s) => s.status === "done" || s.status === "late").map((s) => s.id));
  const finished = [...done].some((id) => !doneIds.has(id));
  doneIds = done;
  const hasAlert = (msg.events_new || []).some((e) => e.is_error);
  if (finished && !hasAlert && mode === "cook") {
    say(next.length ? `Next, ${next[0].owed ? "go back and " : ""}${next[0].name}.` : "All steps done.", false);
  }
}

function alertUser(e) {
  if (quietNow) return;
  const b = $("banner");
  b.innerHTML = `${e.message}${e.suggestion ? `<small>${e.suggestion}</small>` : ""}`;
  b.classList.add("hidden"); void b.offsetWidth;   // restart the drop-in and shake
  b.classList.remove("hidden");
  ui.mark("bad", e.message);
  clearTimeout(b._t);
  b._t = setTimeout(() => b.classList.add("hidden"), 8000);
  say(`${e.message} ${e.suggestion || ""}`, true);
}

// ------------------------------------------------------------------ server messages
function onMessage(msg) {
  if (msg.type && msg.type.startsWith("phone_")) return onPhoneMessage(msg);  // phone-dash.js
  if (msg.type === "teach_state") {
    if (mode === "teach") setStatus("Teach mode: do the recipe and tap each step as you start it.");
    return renderTeachCounts(msg.counts);
  }
  if (msg.type === "teach_done") {
    const miss = msg.missing.length ? ` No frames for: ${msg.missing.join(", ")}.` : "";
    setStatus(`Learned this kitchen from ${msg.n_frames} frames.${miss} Press Start cooking.`);
    stopSource();
    loadRecipes($("recipe").value, true);
    return;
  }
  if (msg.type === "teach_error") return setStatus(`Teaching failed: ${msg.detail}`);

  quietNow = rebuilding > 0;
  if (quietNow) rebuilding--;
  renderSteps(msg.steps);
  renderEvents(msg.events);
  renderNext(msg);
  if (msg.scorer) {
    // an untaught recipe falls back to zero shot text, which recognises few steps
    if (!quietNow) setStatus(msg.scorer.startsWith("text") && mode === "cook" && !usingVideo()
      ? "This recipe isn't taught yet, so step recognition will be weak. For a demo, press Finish, then Teach and cook it once first."
      : `Scorer: ${msg.scorer}`);
    doneIds = new Set();
    if (msg.next && msg.next.length) say(`Let's start. First, ${msg.next[0].name}.`, true);
  }
  const active = msg.steps.find((s) => s.status === "active");
  ui.setNow(active ? active.name : "Waiting for the next step");
  if (msg.tick) {
    const l = msg.tick.latency_ms;
    $("latency").textContent = `${(l.encode + l.decide).toFixed(0)} ms${msg.tick.escalated ? " (VLM)" : ""}`;
    $("guess").textContent = `sees: ${msg.tick.guess} ${(100 * msg.tick.guess_prob).toFixed(0)}%`;
  }
  for (const e of msg.events_new || []) if (e.is_error) alertUser(e);
  if (msg.type === "summary") {
    ui.setNow("Session finished");
    if (!(msg.events_new || []).some((e) => e.is_error) && !msg.events.length) {
      setStatus("Session finished with no mistakes found.");
    }
  }
}

// ------------------------------------------------------------------ sources
const usingVideo = () => $("source").value === "video";

// what the session log records as the source (never the frames themselves)
function sourceInfo() {
  const src = $("source").value;
  const file = $("videoFile").files[0];
  return { source: src, video: src === "video" ? ($("videoList").value || (file && file.name) || null) : null };
}

function grabFrame() {
  const v = $("video"), c = $("grab");
  if (!v.videoWidth) return null;
  const s = SHORT_SIDE / Math.min(v.videoWidth, v.videoHeight);
  c.width = Math.round(v.videoWidth * s);
  c.height = Math.round(v.videoHeight * s);
  c.getContext("2d").drawImage(v, 0, 0, c.width, c.height);
  return c.toDataURL("image/jpeg", 0.92);  // closer to the frames the models were trained on
}

async function startSource() {
  const v = $("video");
  if (usingPhone()) return;  // frames come from the paired phone (phone-dash.js)
  if (usingVideo()) {
    const file = $("videoFile").files[0];
    const pick = videos.find((x) => x.id === $("videoList").value);
    if (file) v.src = URL.createObjectURL(file);
    else if (pick) v.src = pick.url;
    else throw new Error("pick a video first");
    v.srcObject = null;
    v.controls = true;
    v.playbackRate = Number($("speed").value);
    nextT = 0;
    await v.play();
  } else {
    await openCamera();
  }
}

const CAMERA = { video: { facingMode: { ideal: "environment" }, width: { ideal: 1280 } }, audio: false };
let cameraLost = false, cameraRetry = null;

async function openCamera() {
  const v = $("video");
  stream = await navigator.mediaDevices.getUserMedia(CAMERA);
  v.removeAttribute("src");
  v.controls = false;
  v.srcObject = stream;
  cameraLost = false;
  // a camera that is unplugged, taken by another app or put to sleep ends its
  // track: stop sending frozen frames, keep the session, and reconnect
  stream.getVideoTracks().forEach((t) => { t.onended = onCameraLost; });
}

function onCameraLost() {
  if (!mode || cameraLost) return;
  cameraLost = true;
  setStatus("The camera stopped. Reconnecting... (the recipe progress is kept)");
  clearInterval(cameraRetry);
  cameraRetry = setInterval(async () => {
    if (!mode) return clearInterval(cameraRetry);
    try {
      await openCamera();
      clearInterval(cameraRetry);
      setStatus("Camera back. Carry on cooking.");
    } catch (e) { /* still unavailable, try again */ }
  }, 3000);
}

function stopSource() {
  clearInterval(timer);
  clearInterval(cameraRetry);
  timer = null;
  const v = $("video");
  if (stream) stream.getTracks().forEach((t) => t.stop());
  stream = null;
  if (usingVideo()) v.pause();
}

function sendFrame(extra) {
  const jpeg = grabFrame();
  if (jpeg && ws && ws.readyState === 1 && ws.bufferedAmount < 2e6) {
    ws.send(JSON.stringify({ jpeg, ...extra }));
    return jpeg;
  }
  return null;
}

// Seeking a video. Back: restart the session and silently resend the frames
// already seen before the new position, so the checklist matches it. Forward:
// just continue from there (the skipped part was not watched).
function onSeeked() {
  const v = $("video");
  if (mode !== "cook" || !usingVideo() || !ws || ws.readyState !== 1) return;
  const target = v.currentTime;
  const last = sent.length ? sent[sent.length - 1].t : 0;
  if (target < last - 0.5) {
    sent = sent.filter((f) => f.t < target);
    rebuilding = sent.length + 1;  // one reply for "start", one per frame
    ws.send(JSON.stringify({ type: "start", recipe: $("recipe").value, ...sourceInfo() }));
    for (const f of sent) ws.send(JSON.stringify({ type: "frame", t: f.t, jpeg: f.jpeg }));
    $("banner").classList.add("hidden");
    ui.trimTimeline(target);
    setStatus(`Jumped back to ${fmt(target)}. Tracking restarted from there.`);
  }
  nextT = Math.floor(target);
}

// One frame per second of source time. For video files this follows the video
// clock, so 2x playback sends 2 frames per wall second and pausing pauses SousVision.
function startFrameLoop() {
  const v = $("video");
  if (usingPhone()) return;  // phone frames are sent as they arrive
  timer = setInterval(() => {
    if (usingVideo()) {
      if (v.ended) return finishSession();
      if (v.paused || v.currentTime < nextT) return;
      nextT = Math.floor(v.currentTime) + 1;
      const t = v.currentTime;
      if (mode === "teach") sendFrame({ type: "teach_frame", label: teachLabel });
      else {
        const jpeg = sendFrame({ type: "frame", t });
        if (jpeg) sent.push({ t, jpeg });
      }
      markTruth(t);
    } else if (cameraLost) {
      return;  // no frozen frames while the camera is reconnecting
    } else if (mode === "teach") {
      sendFrame({ type: "teach_frame", label: teachLabel });
    } else {
      sendFrame({ type: "frame" });
    }
  }, usingVideo() ? 100 : 1000);
}

function openSocket(onOpen) {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${location.host}/ws`);
  ws.onmessage = (m) => onMessage(JSON.parse(m.data));
  ws.onopen = () => { onOpen(); phonePair(); };
  ws.onclose = () => {
    if (mode) setStatus("Lost the connection to the SousVision server. Check it is still running, then press Finish and Start cooking again.");
  };
}

function setRunning(running) {
  $("start").disabled = running;
  $("teach").disabled = running;
  $("stop").disabled = !running || mode === "teach";
  $("recipe").disabled = running;
  $("source").disabled = running;
  document.body.classList.toggle("running", running);
}

// ------------------------------------------------------------------ cooking
async function startCooking() {
  mode = "cook";
  sent = []; rebuilding = 0;
  ui.resetTimeline();
  await startSource();
  openSocket(() => {
    ws.send(JSON.stringify({ type: "start", recipe: $("recipe").value, ...sourceInfo() }));
    startFrameLoop();
  });
  setRunning(true);
}

function finishSession() {
  if (mode !== "cook") return;
  stopSource();
  const v = $("video");
  const msg = { type: "end" };
  if (usingVideo()) msg.t = v.currentTime;
  if (ws && ws.readyState === 1) ws.send(JSON.stringify(msg));
  const sock = ws;
  setTimeout(() => sock && sock.close(), 1500);
  mode = null;
  setRunning(false);
}

// ------------------------------------------------------------------ teach mode
function renderTeachButtons() {
  const opts = [{ id: 0, name: "Between steps" }, ...recipe.steps];
  $("teachSteps").innerHTML = opts.map((s) =>
    `<button data-id="${s.id}" class="${s.id === teachLabel ? "on" : ""}">${s.name}<span data-count="${s.id}">0</span></button>`).join("");
  $("teachSteps").querySelectorAll("button").forEach((b) => {
    b.onclick = () => {
      teachLabel = Number(b.dataset.id);
      $("teachSteps").querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
    };
  });
}

function renderTeachCounts(counts) {
  let total = 0;
  for (const [id, n] of Object.entries(counts)) {
    total += n;
    const el = $("teachSteps").querySelector(`[data-count="${id}"]`);
    if (el) el.textContent = n;
  }
  $("teachInfo").textContent = `${total} frames`;
}

async function startTeach() {
  mode = "teach";
  teachLabel = 0;
  renderTeachButtons();
  $("teachPanel").classList.remove("hidden");
  setStatus("Teach mode: loading the model...");
  await startSource();
  openSocket(() => {
    ws.send(JSON.stringify({ type: "teach_start", recipe: $("recipe").value, ...sourceInfo() }));
    startFrameLoop();
  });
  setRunning(true);
}

function endTeach(save) {
  if (ws && ws.readyState === 1) {
    ws.send(JSON.stringify({ type: save ? "teach_finish" : "teach_cancel" }));
  }
  if (!save) { stopSource(); setStatus("Teaching cancelled."); }
  else { clearInterval(timer); setStatus("Learning..."); }
  $("teachPanel").classList.add("hidden");
  mode = null;
  setRunning(false);
}

// ------------------------------------------------------------------ replay videos
async function loadVideos() {
  videos = (await fetch("/api/videos").then((x) => x.json())).videos;
  // demo picks (samples/demo_videos.json) first, with what each one shows
  const opt = (v) => `<option value="${v.id}" title="${esc(v.demo || "")}">${
    v.demo ? `${videoLabel(v).split(",")[0]}: ${esc(v.demo.split(":")[0])}` : videoLabel(v)}</option>`;
  const picks = videos.filter((v) => v.demo), rest = videos.filter((v) => !v.demo);
  $("videoList").innerHTML = `<option value="">Sample video...</option>` +
    (picks.length ? `<optgroup label="Demo picks">${picks.map(opt).join("")}</optgroup>` : "") +
    `<optgroup label="All videos">${rest.map(opt).join("")}</optgroup>`;
}

async function pickVideo() {
  truth = null;
  $("truthBox").classList.add("hidden");
  const pick = videos.find((x) => x.id === $("videoList").value);
  if (!pick) return;
  $("videoFile").value = "";
  $("videoFileName").textContent = "Own video";
  if ([...$("recipe").options].some((o) => o.value === pick.recipe)) {
    $("recipe").value = pick.recipe;
    await showRecipe(pick.recipe);
  }
  const r = await fetch(`/api/truth/${pick.id}`);
  if (!r.ok) return;
  truth = await r.json();
  const rows = truth.errors.map((e, i) =>
    `<li data-i="${i}"><b>${fmt(e.start)}-${fmt(e.end)}</b> ${e.type}: ${e.description || e.step}</li>`);
  for (const s of truth.omitted) rows.push(`<li><b>omitted</b> ${s}</li>`);
  $("truth").innerHTML = rows.join("") || "<li>No errors in this video.</li>";
  $("truthBox").classList.remove("hidden");
}

function markTruth(t) {
  if (!truth) return;
  truth.errors.forEach((e, i) => {
    const li = $("truth").querySelector(`[data-i="${i}"]`);
    if (li) li.classList.toggle("now", t >= e.start && t <= e.end + 2);
  });
}

// ------------------------------------------------------------------ misc
// ------------------------------------------------------------------ add / edit a recipe
// Upload or paste -> server parses into a draft -> the cook checks and edits the
// steps -> saved to recipes/custom/ and selected.
let edSource = "manual";
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

function openAddPanel() {
  $("addPanel").classList.remove("hidden");
  $("addPanel").scrollIntoView({ behavior: "smooth" });
}
const closeAddPanel = () => $("addPanel").classList.add("hidden");

// A recipe file: JSON in our format goes straight to the editor; PDF, .txt and
// .md become text in the paste box (so the cook sees what was read), then parse.
async function readRecipeFile(f) {
  f = f || $("recipeFile").files[0];
  if (!f) return;
  if (!$("newName").value) $("newName").value = f.name.replace(/\.[^.]+$/, "").replace(/[_-]+/g, " ");
  if (f.name.toLowerCase().endsWith(".json")) {
    try { return parseRecipe({ recipe: JSON.parse(await f.text()) }); }
    catch (e) { return setStatus(`That JSON file could not be read: ${e.message}`); }
  }
  setStatus(`Reading ${f.name}...`);
  const form = new FormData();
  form.append("file", f);
  const r = await fetch("/api/recipe_text", { method: "POST", body: form });
  const d = await r.json();
  if (!r.ok) return setStatus(d.detail);
  $("newText").value = d.text;
  await parseRecipe();
}

async function parseRecipe(body) {
  body = body || { text: $("newText").value };
  if (!body.recipe && !body.text.trim()) return setStatus("Paste a recipe or choose a file first.");
  setStatus(llmOn && !body.recipe ? "Reading the recipe with the language model (can take a minute)..."
                                  : "Reading the recipe...");
  $("parse").disabled = true;
  const r = await fetch("/api/parse", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name: $("newName").value || "my recipe", ...body }),
  });
  const d = await r.json();
  $("parse").disabled = false;
  if (!r.ok) return setStatus(d.detail);
  const how = d.source === "llm" ? " (read by the language model)" : "";
  setStatus(`Found ${d.steps.length} steps${how}. Check them, then save.`);
  openEditor(d);
}

function openEditor(d) {
  edSource = d.source || "manual";
  $("edName").value = d.name;
  $("edSteps").innerHTML = "";
  d.steps.forEach(addEditorRow);
  $("editor").classList.remove("hidden");
  closeAddPanel();
  $("editor").scrollIntoView({ behavior: "smooth" });
}

function addEditorRow(s) {
  s = s || { name: "", description: "", repeatable: false, any_order: false };
  const li = document.createElement("li");
  li.innerHTML = `<input class="ed-name" value="${esc(s.name)}" placeholder="What the cook does">
    <span class="ed-row">
      <label class="ed-any-label"><input type="checkbox" class="ed-any" ${s.any_order ? "checked" : ""}> any order</label>
      <label><input type="checkbox" class="ed-rep" ${s.repeatable ? "checked" : ""}> repeats</label>
      <button class="ed-up" title="Move up">↑</button><button class="ed-down" title="Move down">↓</button>
      <button class="ed-del" title="Remove">✕</button>
    </span>
    <details class="ed-recovery"${s.if_skipped || s.fix ? " open" : ""}>
      <summary>If this goes wrong</summary>
      <input class="ed-ifskip" value="${esc(s.if_skipped || "")}" placeholder="What happens if it's skipped (e.g. the pasta tastes flat)">
      <input class="ed-fix" value="${esc(s.fix || "")}" placeholder="How to save the dish if it's too late (e.g. salt the sauce instead)">
    </details>`;
  li.dataset.description = s.description && s.description !== s.name ? s.description : "";
  // recovery knowledge (not editable here yet) travels with the row through reorders
  li.dataset.extra = JSON.stringify({ key: s.key ?? s.id ?? null, if_skipped: s.if_skipped || "",
                                      fix: s.fix || "", fixable_until: s.fixable_until ?? null });
  li.querySelector(".ed-up").onclick = () => li.previousElementSibling && li.parentNode.insertBefore(li, li.previousElementSibling);
  li.querySelector(".ed-down").onclick = () => li.nextElementSibling && li.parentNode.insertBefore(li.nextElementSibling, li);
  li.querySelector(".ed-del").onclick = () => li.remove();
  $("edSteps").appendChild(li);
  return li;
}

async function saveRecipe() {
  const steps = [...$("edSteps").children].map((li, i) => ({
    ...JSON.parse(li.dataset.extra || "{}"),
    if_skipped: li.querySelector(".ed-ifskip").value,
    fix: li.querySelector(".ed-fix").value,
    name: li.querySelector(".ed-name").value,
    description: li.dataset.description || "",
    repeatable: li.querySelector(".ed-rep").checked,
    any_order: i > 0 && li.querySelector(".ed-any").checked,
  })).filter((s) => s.name.trim());
  if (!steps.length) return setStatus("Add at least one step.");
  const r = await fetch("/api/recipes", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name: $("edName").value || "my recipe", source: edSource, steps }),
  });
  const d = await r.json();
  if (!r.ok) return setStatus(d.detail);
  $("editor").classList.add("hidden");
  $("newText").value = ""; $("newName").value = ""; $("recipeFile").value = "";
  await loadRecipes(d.key, true);
  await showRecipe(d.key);
  setStatus(`Saved as ${d.key}. Press Teach once in your kitchen, then Start cooking.`);
}

async function editCurrent(ev) {
  ev.preventDefault();
  const key = $("recipe").value;
  const g = await fetch(`/api/recipes/${key}`).then((x) => x.json());
  openEditor({ name: g.name, source: g.source,
               steps: g.steps.map((s, i) => ({ ...s, any_order: g.any_order[i] })) });
  if (!g.editable) setStatus("Saving makes an editable copy under custom/.");
}

async function forget(ev) {
  ev.preventDefault();
  const key = $("recipe").value;
  const r = await fetch(`/api/teach/${key}`, { method: "DELETE" }).then((x) => x.json());
  setStatus(r.removed ? `Forgot what was taught for ${key}.` : `Nothing taught for ${key}.`);
  loadRecipes(key);
}

const fail = (e) => { mode = null; setRunning(false); alert(`Could not start: ${e.message}`); };
$("start").onclick = () => startCooking().catch(fail);
$("teach").onclick = () => startTeach().catch(fail);
$("stop").onclick = finishSession;
$("teachFinish").onclick = () => endTeach(true);
$("teachCancel").onclick = () => endTeach(false);
$("parse").onclick = () => parseRecipe();
$("recipeFile").onchange = () => readRecipeFile();
$("addRecipe").onclick = openAddPanel;
$("addCancel").onclick = closeAddPanel;
$("drop").ondragover = (e) => { e.preventDefault(); $("drop").classList.add("over"); };
$("drop").ondragleave = () => $("drop").classList.remove("over");
$("drop").ondrop = (e) => { e.preventDefault(); $("drop").classList.remove("over"); readRecipeFile(e.dataTransfer.files[0]); };
$("edAdd").onclick = () => addEditorRow().querySelector(".ed-name").focus();
$("edSave").onclick = saveRecipe;
$("edCancel").onclick = () => $("editor").classList.add("hidden");
$("editRecipe").onclick = editCurrent;
$("forget").onclick = forget;
$("recipe").onchange = (e) => showRecipe(e.target.value);
$("source").onchange = () => $("videoPick").classList.toggle("hidden", !usingVideo());
$("videoList").onchange = pickVideo;
$("videoFile").onchange = () => {
  const f = $("videoFile").files[0];
  $("videoFileName").textContent = f ? f.name : "Own video";
  $("videoList").value = ""; truth = null; $("truthBox").classList.add("hidden"); };
$("speed").onchange = () => { $("video").playbackRate = Number($("speed").value); };
$("video").addEventListener("seeked", onSeeked);

// A replayed video must keep playing after an alert. The video is muted, and the
// browser pauses muted video when its window is hidden or covered (e.g. switching
// windows when an alert speaks), which froze the session mid recipe. Pauses the user
// did not ask for (Space, or a click on the video or its controls) are undone, at
// once if the page is visible, else as soon as it is shown again.
let userPauseAt = -1e9, autoPaused = false, heldByUser = false;
const userPaused = () => performance.now() - userPauseAt < 1500;

// What the video element did, sent to the server's session log (no frames), so a
// frozen replay says why: paused by the browser or the user, or a stalled player.
function reportVideo(event, extra) {
  const v = $("video");
  if (!mode || !usingVideo() || !ws || ws.readyState !== 1) return;
  ws.send(JSON.stringify({
    type: "video_event", event, t: +v.currentTime.toFixed(2), paused: v.paused,
    ready: v.readyState, network: v.networkState, hidden: document.hidden,
    by_user: userPaused() || heldByUser, error: v.error ? v.error.code : null, ...extra }));
}
["pause", "play", "waiting", "stalled", "error"].forEach((ev) =>
  $("video").addEventListener(ev, () => reportVideo(ev)));

// Watchdog: a replay that has not moved for STUCK_S seconds, with nobody pausing
// it, is restarted. A pause the pause handler missed gets play(); a player stuck
// without pausing (waiting or stalled, which fire no pause) is nudged one frame on,
// which makes the browser decode again.
const STUCK_S = 2;
let lastPos = -1, stuckSince = 0;
setInterval(() => {
  const v = $("video");
  const watching = mode && timer && usingVideo() && v.src && !v.ended && !v.seeking
    && !heldByUser && !document.hidden && v.playbackRate > 0;
  if (!watching || v.currentTime !== lastPos) {
    lastPos = v.currentTime; stuckSince = performance.now();
    return;
  }
  if (performance.now() - stuckSince < STUCK_S * 1000) return;
  stuckSince = performance.now();  // one attempt per STUCK_S
  const how = v.paused ? "play" : "nudge";
  reportVideo("watchdog", { action: how });
  if (!v.paused) v.currentTime = Math.min(v.currentTime + 1 / 30, Math.max(0, v.duration - 0.05));
  v.play().then(() => setStatus("The video froze; restarted it. Press Space to pause it yourself."))
    .catch(() => { /* retried on the next check */ });
}, 500);
function resumeVideo() {
  const v = $("video");
  if (!mode || !timer || !usingVideo() || !v.paused || v.ended) { autoPaused = false; return; }
  if (document.hidden) return;  // the browser would pause it again; retry when shown
  v.play().then(() => {
    autoPaused = false;
    setStatus("The browser paused the video; resumed. Press Space to pause it yourself.");
  }).catch(() => { /* not allowed yet; retried when the page is shown */ });
}
$("video").addEventListener("pointerdown", () => { userPauseAt = performance.now(); });
$("video").addEventListener("pause", () => {
  const v = $("video");
  if (!mode || !timer || !usingVideo() || v.ended || v.seeking) return;
  if (userPaused()) { heldByUser = true; return setStatus("Paused. Press Space or play to carry on."); }
  autoPaused = true;
  resumeVideo();
});
$("video").addEventListener("play", () => {
  heldByUser = false;
  if ($("status").textContent.startsWith("Paused.")) setStatus("Playing.");
});
document.addEventListener("visibilitychange", () => { if (!document.hidden && autoPaused) resumeVideo(); });

// ------------------------------------------------------------------ UI delight (display only; sends nothing)
const calm = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
const ui = {
  open: null,
  ring(frac) {
    const c = $("ringFg"), full = 169.6, off = full * (1 - frac);
    if (c.style.strokeDashoffset && Number(c.style.strokeDashoffset) > off + 0.5) {
      const r = c.closest("svg"); r.classList.remove("bump"); void r.getBBox(); r.classList.add("bump");
    }
    c.style.strokeDashoffset = off;
  },
  detail(s) {
    const r = recipe && recipe.steps.find((x) => x.id === s.id);
    const d = (r && r.description && r.description !== r.name) ? r.description : "";
    const say = { todo: "Not started yet.", active: "Happening now.", done: "Done.", late: "Done, but later than expected.",
                  skipped: "Looks skipped. Go back to it if you can." }[s.status] || "";
    return `<span class="st-more">${d ? esc(d) + " " : ""}${say}</span>`;
  },
  setNow(text) {
    const el = $("now");
    if (el.textContent === text) return;
    el.textContent = text;
    el.classList.remove("swap"); void el.offsetWidth; el.classList.add("swap");
  },
  clock() { const v = $("video"); return usingVideo() ? v.currentTime : (Date.now() - (ui.t0 || Date.now())) / 1000; },
  resetTimeline() { ui.t0 = Date.now(); $("timeline").innerHTML = ""; $("timeline").classList.add("hidden"); },
  trimTimeline(t) { $("timeline").querySelectorAll(".tl").forEach((x) => Number(x.dataset.t) >= t && x.remove());
    $("timeline").classList.toggle("hidden", !$("timeline").children.length); },
  mark(kind, label) {
    if (quietNow) return;
    const t = ui.clock(), el = document.createElement("span");
    el.className = `tl ${kind}`; el.dataset.t = t;
    el.textContent = kind === "done" ? "✓" : kind === "late" ? "✓" : "!";
    el.title = `${fmt(t)} ${label}`;
    $("timeline").appendChild(el); $("timeline").classList.remove("hidden");
    el.scrollIntoView({ block: "nearest", inline: "end" });
  },
  celebrate(anchor, big, text) {
    const ch = $("cheer");
    ch.textContent = text; ch.classList.toggle("big", big);
    ch.classList.add("hidden"); void ch.offsetWidth; ch.classList.remove("hidden");
    clearTimeout(ch._t); ch._t = setTimeout(() => ch.classList.add("hidden"), big ? 4000 : 1800);
    if (calm()) return;
    const box = (anchor || $("ringFg")).getBoundingClientRect();
    const x0 = big ? innerWidth / 2 : box.left + 22, y0 = big ? innerHeight * 0.4 : box.top + box.height / 2;
    const colors = ["var(--basil)", "var(--sun)", "var(--tomato)", "#7c5cff", "#2bb7e8"];
    const n = big ? 90 : 18;
    for (let i = 0; i < n; i++) {
      const b = document.createElement("i"), a = Math.random() * Math.PI * 2, d = (big ? 180 : 60) + Math.random() * (big ? 260 : 70);
      b.className = "bit";
      b.style.cssText = `left:${x0}px;top:${y0}px;background:${colors[i % colors.length]};--x:${Math.cos(a) * d}px;` +
        `--y:${Math.sin(a) * d + (big ? 160 : 30)}px;--r:${Math.random() * 720 - 360}deg;--d:${big ? 1400 + Math.random() * 600 : 700 + Math.random() * 300}ms`;
      $("fx").appendChild(b);
      setTimeout(() => b.remove(), 2200);
    }
  },
};

// checklist: tap a step to see its details
const toggleStep = (li) => {
  if (!li) return;
  const id = Number(li.dataset.id);
  ui.open = ui.open === id ? null : id;
  const s = { id, status: [...li.classList].find((c) => ["todo", "active", "done", "skipped", "late"].includes(c)) || "todo" };
  $("steps").querySelectorAll(".st-more").forEach((x) => x.remove());
  $("steps").querySelectorAll("li").forEach((x) => x.setAttribute("aria-expanded", "false"));
  if (ui.open === id) { li.insertAdjacentHTML("beforeend", ui.detail(s)); li.setAttribute("aria-expanded", "true"); }
};
$("steps").addEventListener("click", (e) => toggleStep(e.target.closest("li")));
$("steps").addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") { e.preventDefault(); toggleStep(e.target.closest("li")); }
});

// shortcuts + help popover
const help = (show) => {
  const on = show ?? $("helpPop").classList.contains("hidden");
  $("helpPop").classList.toggle("hidden", !on);
  $("helpBtn").setAttribute("aria-expanded", String(on));
};
$("helpBtn").onclick = (e) => { e.stopPropagation(); help(); };
document.addEventListener("click", (e) => { if (!e.target.closest("#helpPop")) help(false); });
document.addEventListener("keydown", (e) => {
  if (e.target.closest?.("input, textarea, select, [contenteditable]") || e.ctrlKey || e.metaKey || e.altKey) return;
  const v = $("video");
  if (e.key === " " && !e.target.closest?.("button, li, a")) {
    if (usingVideo() && v.src) { e.preventDefault(); userPauseAt = performance.now(); v.paused ? v.play() : v.pause(); }
  } else if (e.key === "n" || e.key === "N") {
    $("voice").checked = !$("voice").checked;
    if (!$("voice").checked && "speechSynthesis" in window) speechSynthesis.cancel();
    setStatus(`Voice ${$("voice").checked ? "on" : "off"}.`);
  } else if ((e.key === "s" || e.key === "S") && !$("start").disabled) {
    $("start").click();
  } else if (e.key === "?") help();
  else if (e.key === "Escape") help(false);
});

loadRecipes().then(() => $("recipe").value && showRecipe($("recipe").value));
loadVideos();
