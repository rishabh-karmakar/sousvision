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
let truth = null;         // ground truth for EgoPER replays
let videos = [];
let llmOn = false;        // server reads recipes with an LLM (slow, better ordering)

// ------------------------------------------------------------------ recipes
async function loadRecipes(select, quiet) {
  const r = await fetch("/api/recipes").then((x) => x.json());
  $("recipe").innerHTML = r.recipes.map((k) =>
    `<option value="${k}">${k}${r.taught.includes(k) ? " (taught)" : ""}</option>`).join("");
  if (select) $("recipe").value = select;
  llmOn = r.llm;
  if (!quiet) setStatus(`Scorer: ${r.scorer}${r.vlm ? " + VLM" : ""}${r.llm ? ", recipes read by LLM" : ""}`);
}

async function showRecipe(key) {
  recipe = await fetch(`/api/recipes/${key}`).then((x) => x.json());
  renderSteps(recipe.steps.map((s) => ({ ...s, status: "todo" })));
}

function renderSteps(steps) {
  $("steps").innerHTML = steps.map((s) => `<li class="${s.status}">${s.name}</li>`).join("");
}

function renderEvents(events) {
  $("events").innerHTML = events.slice().reverse().map((e) =>
    `<li><b>${fmt(e.t)}</b> ${e.message}${e.suggestion ? `<small>${e.suggestion}</small>` : ""}</li>`).join("");
}

const fmt = (t) => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, "0")}`;
const setStatus = (s) => { $("status").textContent = s; };

function say(text, interrupt) {
  if (!$("voice").checked || !("speechSynthesis" in window)) return;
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
    box.innerHTML = "Next: " + next.map((s) =>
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
  const b = $("banner");
  b.innerHTML = `${e.message}${e.suggestion ? `<small>${e.suggestion}</small>` : ""}`;
  b.classList.remove("hidden");
  clearTimeout(b._t);
  b._t = setTimeout(() => b.classList.add("hidden"), 8000);
  say(`${e.message} ${e.suggestion || ""}`, true);
}

// ------------------------------------------------------------------ server messages
function onMessage(msg) {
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

  renderSteps(msg.steps);
  renderEvents(msg.events);
  renderNext(msg);
  if (msg.scorer) {
    setStatus(`Scorer: ${msg.scorer}`);
    doneIds = new Set();
    if (msg.next && msg.next.length) say(`Let's start. First, ${msg.next[0].name}.`, true);
  }
  const active = msg.steps.find((s) => s.status === "active");
  $("now").textContent = active ? `Now: ${active.name}` : "Waiting for the next step";
  if (msg.tick) {
    const l = msg.tick.latency_ms;
    $("latency").textContent = `${(l.encode + l.decide).toFixed(0)} ms${msg.tick.escalated ? " (VLM)" : ""}`;
    $("guess").textContent = `sees: ${msg.tick.guess} ${(100 * msg.tick.guess_prob).toFixed(0)}%`;
  }
  for (const e of msg.events_new || []) if (e.is_error) alertUser(e);
  if (msg.type === "summary") {
    $("now").textContent = "Session finished";
    if (!(msg.events_new || []).some((e) => e.is_error) && !msg.events.length) {
      setStatus("Session finished with no mistakes found.");
    }
  }
}

// ------------------------------------------------------------------ sources
const usingVideo = () => $("source").value === "video";

function grabFrame() {
  const v = $("video"), c = $("grab");
  if (!v.videoWidth) return null;
  const s = SHORT_SIDE / Math.min(v.videoWidth, v.videoHeight);
  c.width = Math.round(v.videoWidth * s);
  c.height = Math.round(v.videoHeight * s);
  c.getContext("2d").drawImage(v, 0, 0, c.width, c.height);
  return c.toDataURL("image/jpeg", 0.8);
}

async function startSource() {
  const v = $("video");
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
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: "environment" }, width: { ideal: 1280 } }, audio: false,
    });
    v.removeAttribute("src");
    v.controls = false;
    v.srcObject = stream;
  }
}

function stopSource() {
  clearInterval(timer);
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
  }
}

// One frame per second of source time. For video files this follows the video
// clock, so 2x playback sends 2 frames per wall second and pausing pauses SousVision.
function startFrameLoop() {
  const v = $("video");
  timer = setInterval(() => {
    if (usingVideo()) {
      if (v.ended) return finishSession();
      if (v.paused || v.currentTime < nextT) return;
      nextT = Math.floor(v.currentTime) + 1;
      const t = v.currentTime;
      if (mode === "teach") sendFrame({ type: "teach_frame", label: teachLabel });
      else sendFrame({ type: "frame", t });
      markTruth(t);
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
  ws.onopen = onOpen;
  ws.onclose = () => { if (mode) setStatus("Connection closed."); };
}

function setRunning(running) {
  $("start").disabled = running;
  $("teach").disabled = running;
  $("stop").disabled = !running || mode === "teach";
  $("recipe").disabled = running;
  $("source").disabled = running;
}

// ------------------------------------------------------------------ cooking
async function startCooking() {
  mode = "cook";
  await startSource();
  openSocket(() => {
    ws.send(JSON.stringify({ type: "start", recipe: $("recipe").value }));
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
    ws.send(JSON.stringify({ type: "teach_start", recipe: $("recipe").value }));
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
  $("videoList").innerHTML = `<option value="">EgoPER video...</option>` + videos.map((v) =>
    `<option value="${v.id}">${v.id}${v.error ? " (has errors)" : ""}</option>`).join("");
}

async function pickVideo() {
  truth = null;
  $("truthBox").classList.add("hidden");
  const pick = videos.find((x) => x.id === $("videoList").value);
  if (!pick) return;
  $("videoFile").value = "";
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

async function readRecipeFile() {
  const f = $("recipeFile").files[0];
  if (!f) return;
  if (!$("newName").value) $("newName").value = f.name.replace(/\.[^.]+$/, "").replace(/[_-]+/g, " ");
  const text = await f.text();
  if (f.name.toLowerCase().endsWith(".json")) {
    try { return parseRecipe({ recipe: JSON.parse(text) }); }
    catch (e) { return setStatus(`That JSON file could not be read: ${e.message}`); }
  }
  $("newText").value = text;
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
  $("addBox").open = false;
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
    </span>`;
  li.dataset.description = s.description && s.description !== s.name ? s.description : "";
  li.querySelector(".ed-up").onclick = () => li.previousElementSibling && li.parentNode.insertBefore(li, li.previousElementSibling);
  li.querySelector(".ed-down").onclick = () => li.nextElementSibling && li.parentNode.insertBefore(li.nextElementSibling, li);
  li.querySelector(".ed-del").onclick = () => li.remove();
  $("edSteps").appendChild(li);
  return li;
}

async function saveRecipe() {
  const steps = [...$("edSteps").children].map((li, i) => ({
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
$("recipeFile").onchange = readRecipeFile;
$("edAdd").onclick = () => addEditorRow().querySelector(".ed-name").focus();
$("edSave").onclick = saveRecipe;
$("edCancel").onclick = () => $("editor").classList.add("hidden");
$("editRecipe").onclick = editCurrent;
$("forget").onclick = forget;
$("recipe").onchange = (e) => showRecipe(e.target.value);
$("source").onchange = () => $("videoPick").classList.toggle("hidden", !usingVideo());
$("videoList").onchange = pickVideo;
$("videoFile").onchange = () => { $("videoList").value = ""; truth = null; $("truthBox").classList.add("hidden"); };
$("speed").onchange = () => { $("video").playbackRate = Number($("speed").value); };

loadRecipes().then(() => $("recipe").value && showRecipe($("recipe").value));
loadVideos();
