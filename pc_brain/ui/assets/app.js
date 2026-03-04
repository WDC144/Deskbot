const faceEl = document.getElementById("face");
const subEl = document.getElementById("subtitle");
const audioEl = document.getElementById("tts");

let muted = false;
let ws = null;

const MODE_TO_ASSET = {
  neutral: "assets/neutral.gif",
  sparkle_smile: "assets/sparkle_smile.gif",
  concerned: "assets/concerned.gif",
  hype: "assets/hype.gif",
};

function setFace(mode) {
  faceEl.src = MODE_TO_ASSET[mode] || MODE_TO_ASSET.neutral;
}

function playAudio(url) {
  if (muted || !url) return;
  audioEl.src = url;
  audioEl.play().catch(() => {});
}

function connectWS() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${location.host}/ws`);

  ws.onopen = () => (subEl.textContent = "Connected ✅");
  ws.onclose = () => {
    subEl.textContent = "Disconnected… retrying";
    setTimeout(connectWS, 1000);
  };

  ws.onmessage = (evt) => {
    const msg = JSON.parse(evt.data);
    const mode = msg?.screen?.mode || "neutral";
    const subtitle = msg?.screen?.subtitle || msg?.response?.text || "";

    setFace(mode);
    subEl.textContent = subtitle;

    const audioUrl = msg?.audio?.url || "";
    playAudio(audioUrl);
  };
}

document.getElementById("muteBtn").onclick = () => {
  muted = !muted;
  document.getElementById("muteBtn").textContent = muted ? "Unmute" : "Mute";
  if (ws?.readyState === 1) ws.send(JSON.stringify({ type: "mute", value: muted }));
};

document.getElementById("neutralBtn").onclick = () => {
  setFace("neutral");
  subEl.textContent = "Neutral";
  if (ws?.readyState === 1) ws.send(JSON.stringify({ type: "mode", value: "neutral" }));
};

document.getElementById("hypeBtn").onclick = () => {
  setFace("hype");
  subEl.textContent = "Hype!";
  if (ws?.readyState === 1) ws.send(JSON.stringify({ type: "mode", value: "hype" }));
};

connectWS();
