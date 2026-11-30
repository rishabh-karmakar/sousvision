# Phone as camera

The phone only films and sends about one frame per second over Wi-Fi. The laptop runs SigLIP, the classifier, the tracker and any LLM, and shows the full dashboard. The phone shows "Now / Next" and speaks the alerts too.

Phone browsers allow the camera only over HTTPS, so the laptop serves HTTPS with a certificate from **mkcert**, and the phone trusts mkcert's local certificate authority once.

## One time setup

### On the laptop (Windows)

```powershell
winget install FiloSottile.mkcert
mkcert -install
```

Open a new terminal afterwards so `mkcert` is on the PATH. `mkcert -install` makes your laptop's own browsers trust the certificates too.

### On the iPhone (Chrome and Safari both use iOS's trust store)

1. Find the root certificate on the laptop: `mkcert -CAROOT` prints a folder; the file is `rootCA.pem` in it.
2. Send `rootCA.pem` to the iPhone, for example by AirDrop or email to yourself, and open it. iOS says "Profile Downloaded".
3. **Settings → General → VPN & Device Management** → tap the mkcert profile → **Install**.
4. **Settings → General → About → Certificate Trust Settings** → turn on full trust for the mkcert root.

Treat `rootCA-key.pem` (same folder, stays on the laptop) like a password: anyone with it can make certificates your phone trusts. Never share or commit it. `.certs/` is gitignored.

## Each time

```powershell
cd sousvision
.venv\Scripts\python -m sousvision.app --https
```

The first run makes a certificate for `localhost` and the laptop's current network addresses, in `.certs/`. It is remade automatically when the laptop gets a new address, for example on the hotspot.

1. On the **laptop**, open `https://localhost:8443`.
2. Pick the recipe, set **Source: Phone camera**, and press **Teach** or **Start cooking**. A QR code and the phone link appear.
3. On the **phone**, scan the QR code with the camera app, open it in Chrome, tap **Start camera**, and allow the camera. Leave the tab in front: iOS pauses the camera in background tabs.
4. Mount the phone above or beside the counter. It sends frames until you press Finish on the laptop.

The pairing code stays the same between sessions. After Teach, just press Start cooking; the phone reconnects within a few seconds.

Windows may ask whether Python can accept connections. Allow it on **private** networks, which covers home Wi-Fi and the laptop hotspot.

## When the phone cannot connect (campus Wi-Fi)

Campus networks such as Columbia's often block phone-to-laptop traffic, even on the same Wi-Fi. Use the laptop as the hotspot instead:

1. Laptop: **Settings → Network & internet → Mobile hotspot** → On. It can share any connection, or nothing.
2. Phone: join the laptop's hotspot.
3. Restart the app (`--https`) so the certificate covers the hotspot address, usually `192.168.137.1`, then use the new QR code.

Quick check: if `https://<laptop-ip>:8443/phone?code=TEST` opens on the phone and says "unknown code" after **Start camera**, the network and certificate are fine.

## Troubleshooting

| Symptom on the phone | Fix |
|---|---|
| "The camera needs HTTPS" | Open the `https://` link, and finish the four iPhone trust steps above |
| Certificate warning page | Full trust is not on yet (step 4), or the certificate predates a network change: restart with `--https` |
| Page does not load at all | Not on the same network, the network blocks it (use the hotspot), or the Windows firewall prompt was declined |
| "unknown code" | Press Start cooking or Teach on the laptop first, then reopen the link |
| No voice on the phone | Tap **Start camera** again (iOS needs a tap before speech), and check the Voice switch and the silent switch |
