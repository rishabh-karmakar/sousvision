// SousVision browser client: camera -> 1 JPEG/s over WebSocket -> render state, speak alerts.
const $ = (id) => document.getElementById(id);
const FPS = 1;            // frames sent per second
const SHORT_SIDE = 384;   // downscale before sending

let ws = null, timer = null, stream = null;

async function loadRecipes(select) {
  const r = await fetch("/api/recipes").then((x) => x.json());
  $("recipe").innerHTML = r.recipes.map((k) => `<option>${k}</option>`).join("");
  if (select) $("recipe").value = select;
  $("now").textContent = `Scorer: ${r.scorer}${r.vlm ? " + VLM" : ""}`;
}

async function showRecipe(key) {
  const g = await fetch(`/api/recipes/${key}`).then((x) => x.json());
  renderSteps(g.steps.map((s) => ({ ...s, status: "todo" })));
}

function renderSteps(steps) {
  $("steps").innerHTML = steps.map((s) => `<li class="${s.status}">${s.name}</li>`).join("");
}

function renderEvents(events) {
  $("events").innerHTML = events.slice().reverse().map((e) =>
    `<li>${e.message}${e.suggestion ? `<small>${e.suggestion}</small>` : ""}</li>`).join("");
}

function alertUser(e) {
  const b = $("banner");
  b.innerHTML = `${e.message}${e.suggestion ? `<small>${e.suggestion}</small>` : ""}`;
  b.classList.remove("hidden");
  clearTimeout(b._t);
  b._t = setTimeout(() => b.classList.add("hidden"), 8000);
  if ($("voice").checked && "speechSynthesis" in window) {
    speechSynthesis.cancel();
    speechSynthesis.speak(new SpeechSynthesisUtterance(`${e.message} ${e.suggestion || ""}`));
  }
}

function onState(msg) {
  renderSteps(msg.steps);
  renderEvents(msg.events);
  const active = msg.steps.find((s) => s.status === "active");
  $("now").textContent = active ? `Now: ${active.name}` : "Waiting for the next step";
  if (msg.tick) {
    const l = msg.tick.latency_ms;
    $("latency").textContent = `${(l.encode + l.decide).toFixed(0)} ms${msg.tick.escalated ? " (VLM)" : ""}`;
  }
  for (const e of msg.events_new || []) if (e.is_error) alertUser(e);
  if (msg.type === "summary") $("now").textContent = "Session finished";
}

function grabFrame() {
  const v = $("video"), c = $("grab");
  if (!v.videoWidth) return null;
  const s = SHORT_SIDE / Math.min(v.videoWidth, v.videoHeight);
  c.width = Math.round(v.videoWidth * s);
  c.height = Math.round(v.videoHeight * s);
  c.getContext("2d").drawImage(v, 0, 0, c.width, c.height);
  return c.toDataURL("image/jpeg", 0.8);
}

async function start() {
  stream = await navigator.mediaDevices.getUserMedia({
    video: { facingMode: { ideal: "environment" }, width: { ideal: 1280 } }, audio: false,
  });
  $("video").srcObject = stream;
  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${location.host}/ws`);
  ws.onmessage = (m) => onState(JSON.parse(m.data));
  ws.onopen = () => {
    ws.send(JSON.stringify({ type: "start", recipe: $("recipe").value }));
    timer = setInterval(() => {
      const jpeg = grabFrame();
      if (jpeg && ws.readyState === 1 && ws.bufferedAmount < 2e6) {
        ws.send(JSON.stringify({ type: "frame", jpeg }));
      }
    }, 1000 / FPS);
  };
  $("start").disabled = true;
  $("stop").disabled = false;
}

function stop() {
  clearInterval(timer);
  if (ws && ws.readyState === 1) ws.send(JSON.stringify({ type: "end" }));
  setTimeout(() => ws && ws.close(), 1500);
  if (stream) stream.getTracks().forEach((t) => t.stop());
  $("start").disabled = false;
  $("stop").disabled = true;
}

async function parseRecipe() {
  const r = await fetch("/api/parse", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name: $("newName").value || "my recipe", text: $("newText").value }),
  });
  if (!r.ok) return alert((await r.json()).detail);
  const { key } = await r.json();
  await loadRecipes(key);
  await showRecipe(key);
}

$("start").onclick = () => start().catch((e) => alert(`Camera error: ${e.message}`));
$("stop").onclick = stop;
$("parse").onclick = parseRecipe;
$("recipe").onchange = (e) => showRecipe(e.target.value);
loadRecipes().then(() => $("recipe").value && showRecipe($("recipe").value));
