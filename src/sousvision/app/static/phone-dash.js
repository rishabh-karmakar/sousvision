// Dashboard side of "Phone camera" (see app/phone.py). Loaded after app.js and
// uses its globals (ws, mode, teachLabel, setStatus, $).
// Frames arrive from the phone as {"type": "phone_frame"}; they are shown here
// and sent on as ordinary frames, so cooking and Teach mode work unchanged.
const usingPhone = () => $("source").value === "phone";
let phoneCode = localStorage.getItem("sousvisionPhoneCode") || "";
let phoneFrames = 0;

function phonePanel() {
  let p = document.getElementById("phonePanel");
  if (p) return p;
  p = document.createElement("div");
  p.id = "phonePanel";
  p.className = "card phone-panel hidden";
  p.innerHTML = `
    <div class="phone-row">
      <img id="phoneQR" alt="QR code for the phone link">
      <div>
        <b>Phone camera</b>
        <p id="phoneState" class="small">Press Start cooking or Teach to show the phone link.</p>
        <p class="small">Scan with the phone (same Wi-Fi), tap <b>Start camera</b>, and keep the tab open.
          Code <b id="phoneCodeTxt">-</b></p>
        <div id="phoneUrls" class="small"></div>
      </div>
    </div>`;
  const cam = document.querySelector(".camera");
  cam.parentNode.insertBefore(p, cam.nextSibling);
  const img = document.createElement("img");
  img.id = "phoneView";
  img.alt = "";
  img.style.cssText = "position:absolute;inset:0;width:100%;height:100%;object-fit:cover;display:none";
  cam.querySelector("video").after(img);  // above the video, below banner and HUD
  return p;
}

function showPhonePanel() {
  phonePanel().classList.toggle("hidden", !usingPhone());
  const view = document.getElementById("phoneView");
  if (view && !usingPhone()) view.style.display = "none";
  if (usingPhone() && location.protocol !== "https:" && !["localhost", "127.0.0.1"].includes(location.hostname)) {
    setStatus("Open the dashboard on the laptop itself (localhost) or over HTTPS.");
  }
}

function phonePair() {
  if (!usingPhone() || !ws || ws.readyState !== 1) return;
  ws.send(JSON.stringify({ type: "pair_phone", code: phoneCode }));
}

function onPhoneMessage(msg) {
  if (msg.type === "phone_pair") {
    phoneCode = msg.code;
    localStorage.setItem("sousvisionPhoneCode", phoneCode);
    $("phoneCodeTxt").textContent = msg.code;
    const url = msg.urls[0];
    $("phoneQR").src = url ? `/api/qr?data=${encodeURIComponent(url)}` : "";
    $("phoneUrls").innerHTML = msg.urls.length
      ? msg.urls.map((u) => `<div><code>${u}</code></div>`).join("")
      : "No network address found. Is the laptop on Wi-Fi or its hotspot?";
    if (!msg.secure) {
      $("phoneUrls").innerHTML += `<div class="warn">This server runs without HTTPS, so the phone will refuse the camera. Restart with <code>python -m sousvision.app --https</code>.</div>`;
    }
    setPhoneState(msg.phone ? "Phone connected." : "Waiting for the phone...");
  } else if (msg.type === "phone_status") {
    setPhoneState(msg.connected ? "Phone connected." : "Phone disconnected. It reconnects by itself while its tab stays open.");
    if (!msg.connected) document.getElementById("phoneView").style.display = "none";
  } else if (msg.type === "phone_frame") {
    const view = document.getElementById("phoneView");
    view.src = msg.jpeg;
    view.style.display = "block";
    if (++phoneFrames === 1) setPhoneState("Phone connected, frames arriving.");
    if (!ws || ws.readyState !== 1 || ws.bufferedAmount > 2e6) return;
    if (mode === "teach") ws.send(JSON.stringify({ type: "teach_frame", label: teachLabel, jpeg: msg.jpeg }));
    else if (mode === "cook") ws.send(JSON.stringify({ type: "frame", jpeg: msg.jpeg }));
  }
}

function setPhoneState(text) {
  const el = document.getElementById("phoneState");
  if (el) el.textContent = text;
}

(function addPhoneSource() {
  const sel = $("source");
  if (![...sel.options].some((o) => o.value === "phone")) {
    sel.add(new Option("Phone camera", "phone"));
  }
  phonePanel();
  sel.addEventListener("change", showPhonePanel);
  showPhonePanel();
})();
