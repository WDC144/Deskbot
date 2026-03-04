(() => {
  const faceEl = document.getElementById("face");
  const subtitleEl = document.getElementById("subtitle");
  const statusDot = document.getElementById("statusDot");
  const statusText = document.getElementById("statusText");

  const MODE_TO_ASSET = {
    neutral: "neutral_x8.png",
    happy: "happy_x8.png",
    laughing: "laughing_x8.png",
    angry: "angry_x8.png",
    sad: "sad_x8.png",
    surprised: "surprised_x8.png",
    sleepy: "sleepy_x8.png",
    blushing: "blushing_x8.png",
    hype: "hype_x8.png",
    worried: "worried_x8.png",
    blink: "blink_x8.gif",
    thinking: "thinking_x8.gif",
  };

  // ===== Browser fallback TTS (VOICE ONLY) =====
  function speakBrowserTTS(text) {
    try {
      if (!("speechSynthesis" in window)) return;
      window.speechSynthesis.cancel();
      const u = new SpeechSynthesisUtterance(text);
      u.rate = 1.0;
      u.pitch = 1.0;
      window.speechSynthesis.speak(u);
    } catch (e) {
      console.warn("Browser TTS failed:", e);
    }
  }

  function setConnected(isOn) {
    statusDot.className = "dot " + (isOn ? "on" : "off");
    statusText.textContent = "WS: " + (isOn ? "connected" : "disconnected");
  }

  function setFace(mode) {
    const asset = MODE_TO_ASSET[mode] || MODE_TO_ASSET["neutral"];
    const url = `/ui/assets/${asset}`;
    const bust = Date.now();
    faceEl.src = url.includes(".gif") ? `${url}?v=${bust}` : url;
  }

  let currentAudio = null;

  async function playAudioIfAny(audioUrl) {
    if (!audioUrl) return false;
    try {
      if (currentAudio) {
        try {
          currentAudio.pause();
          currentAudio.currentTime = 0;
        } catch {}
      }

      const a = new Audio(audioUrl + "?v=" + Date.now());
      a.volume = 1.0;
      currentAudio = a;

      await a.play();
      return true;
    } catch (e) {
      console.log("Audio play blocked or failed:", e);
      return false;
    }
  }

  async function handlePacket(pkt) {
    const mode = pkt?.screen?.mode || "neutral";
    const subtitle = pkt?.screen?.subtitle || "";

    setFace(mode);
    subtitleEl.textContent = subtitle;

    const audioUrl = pkt?.audio?.url || "";
    const played = await playAudioIfAny(audioUrl);

    // Only fallback-speak for VOICE packets (prevents random constant speaking)
    const style = pkt?.response?.style || "";
    const text = pkt?.response?.text || "";

    if (style === "voice" && (!audioUrl || !played) && text) {
      speakBrowserTTS(text);
    }
  }

  function connectWS() {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const wsUrl = `${proto}://${location.host}/ws`;
    const ws = new WebSocket(wsUrl);

    ws.onopen = () => {
      setConnected(true);
      subtitleEl.textContent = "Connected ✅";
    };

    ws.onmessage = (ev) => {
      try {
        const pkt = JSON.parse(ev.data);
        handlePacket(pkt);
      } catch (e) {
        console.log("Bad JSON:", e);
      }
    };

    ws.onclose = () => {
      setConnected(false);
      subtitleEl.textContent = "Disconnected — retrying…";
      setTimeout(connectWS, 800);
    };

    ws.onerror = () => {
      setConnected(false);
      try { ws.close(); } catch {}
    };
  }

  setFace("neutral");
  connectWS();
})();