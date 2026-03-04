let recording = false;

const btn = document.getElementById("pttBtn");
const state = document.getElementById("pttState");

function setUI(rec) {
  recording = rec;
  if (recording) {
    btn.textContent = "⏹ Stop (Listening…)";
    state.textContent = "listening";
  } else {
    btn.textContent = "🎙️ Push to Talk";
    state.textContent = "idle";
  }
}

btn.addEventListener("click", async () => {
  try {
    const r = await fetch("/voice/ptt", { method: "POST" });
    const j = await r.json();
    setUI(!!j.recording);
  } catch (e) {
    console.error(e);
    state.textContent = "error";
  }
});