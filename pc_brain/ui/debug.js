async function tick() {
  try {
    const r = await fetch("/debug/status", { cache: "no-store" });
    const j = await r.json();

    const em = j.emotion || {};
    const cs = j.cosmos || {};

    document.getElementById("bbox").textContent = em.bbox ? JSON.stringify(em.bbox) : "—";
    document.getElementById("emo1").textContent = em.label ? `${em.label} (${(em.conf ?? 0).toFixed(2)})` : "—";
    document.getElementById("top2").textContent = em.top2 ? em.top2.join(", ") : "—";

    document.getElementById("event").textContent = cs.event || "—";
    document.getElementById("mode").textContent = cs.mode || "—";
    document.getElementById("subtitle").textContent = cs.subtitle || "—";
    document.getElementById("text").textContent = cs.text || "—";

    document.getElementById("raw").textContent = JSON.stringify(j, null, 2);
  } catch (e) {
    document.getElementById("raw").textContent = `Error: ${e}`;
  }
}

setInterval(tick, 500);
tick();