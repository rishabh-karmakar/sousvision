// SousVision phone camera: film the counter, send 1 JPEG per second to the
// laptop, show Now / Next and speak alerts. All recognition runs on the laptop.
const $ = (id) => document.getElementById(id);
const SHORT_SIDE = 384;
const code = (new URLSearchParams(location.search).get("code") || "").toUpperCase();
let ws = null, timer = null, wakeLock = null, retry = 0, stopped = false;

$("codeLine").textContent = code ? `Pairing code ${code}` : "Open the link shown on the laptop.";

function setConn(text, cls) {
  $("conn").textContent = text;
  $("dot").className = "dot " + (cls || "");
}

function say(text, interrupt) {
  if (!$("voice").checked || !("speechSynthesis" in window)) return;
  if (interrupt) speechSynthesis.cancel();
  speechSynthesis.speak(new SpeechSynthesisUtterance(text));
}

function showAlert(e) {
  const a = $("alert");
  a.innerHTML = `${e.message}${e.suggestion ? `<small>${e.suggestion}</small>` : ""}`;
  a.classList.remove("hidden");
  clearTimeout(a._t);
  a._t = setTimeout(() => a.classList.add("hidden"), 8000);
  say(`${e.message} ${e.suggestion || ""}`, true);
}

let doneIds = new Set();
function onState(msg) {
  if (msg.type === "teach_state") { $("now").textContent = "Teaching: follow the laptop"; return; }
  if (msg.type === "teach_done") { $("now").textContent = "Learned this kitchen"; return; }
  if (!msg.steps) return;
  const active = msg.steps.find((s) => s.status === "active");
  $("now").textContent = active ? `Now: ${active.name}` : (msg.type === "summary" ? "Finished" : "Waiting for the next step");
  const next = msg.next || [];
  $("next").innerHTML = next.length ? "Next: " + next.map((s) =>
    `<span class="${s.owed ? "owed" : ""}">${s.owed ? "go back and " : ""}${s.name}</span>`).join(" or ") : "";
  const alerts = (msg.events_new || []).filter((e) => e.is_error);
  alerts.forEach(showAlert);
  const done = new Set(msg.steps.filter((s) => s.status === "done" || s.status === "late").map((s) => s.id));
  if (!alerts.length && [...done].some((id) => !doneIds.has(id)) && next.length) {
    say(`Next, ${next[0].owed ? "go back and " : ""}${next[0].name}.`, false);
  }
  doneIds = done;
}

function grab() {
  const v = $("video"), c = $("grab");
  if (!v.videoWidth) return null;
  const s = SHORT_SIDE / Math.min(v.videoWidth, v.videoHeight);
  c.width = Math.round(v.videoWidth * s);
  c.height = Math.round(v.videoHeight * s);
  c.getContext("2d").drawImage(v, 0, 0, c.width, c.height);
  return c.toDataURL("image/jpeg", 0.8);
}

function connect() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${location.host}/ws/phone?code=${encodeURIComponent(code)}`);
  setConn("Connecting...");
  ws.onopen = () => { retry = 0; };
  ws.onmessage = (m) => {
    const msg = JSON.parse(m.data);
    if (msg.type === "phone_error") { stopped = true; setConn(msg.detail, "bad"); return; }
    if (msg.type === "phone_paired") { setConn(`Streaming to laptop (${msg.code})`, "on"); return; }
    onState(msg);
  };
  ws.onclose = () => {
    if (stopped) return;
    setConn("Reconnecting...", "bad");
    setTimeout(connect, Math.min(1000 * 2 ** retry++, 8000));  // Wi-Fi blips, laptop restarts
  };
}

async function keepAwake() {
  try { if ("wakeLock" in navigator) wakeLock = await navigator.wakeLock.request("screen"); } catch (_) {}
}
document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "visible") keepAwake();
  else setConn("Paused: keep this tab open", "bad");
});

$("go").onclick = async () => {
  $("err").textContent = "";
  if (!code) { $("err").textContent = "No pairing code in the link."; return; }
  if (!window.isSecureContext || !navigator.mediaDevices) {
    $("err").textContent = "The camera needs HTTPS. Open the https:// link from the laptop, and trust the laptop's certificate (see docs/phone.md).";
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: "environment" }, width: { ideal: 1280 } }, audio: false });
    $("video").srcObject = stream;
  } catch (e) {
    $("err").textContent = `Camera error: ${e.message}`;
    return;
  }
  say("", false);  // iOS only allows speech after a tap; this unlocks it
  $("start").classList.add("hidden");
  keepAwake();
  connect();
  timer = setInterval(() => {
    const jpeg = grab();
    if (jpeg && ws && ws.readyState === 1 && ws.bufferedAmount < 1e6) {
      ws.send(JSON.stringify({ type: "frame", jpeg }));
    }
  }, 1000);
};
