/* Enregistre les vidéos de la page « Vidéos » à partir du vrai simulateur (simulation.html).

   node web/videos/record.js            (depuis la racine du dépôt ; toutes les vidéos)
   node web/videos/record.js ramp jump  (seulement celles-ci)

   Besoins : Node, Playwright (avec Chromium) et ffmpeg (encodeur libx264).
   Pour chaque scénario, la page est ouverte avec les réglages dans l'adresse, mise en
   « mode vidéo » (titre, cartes, graphiques, bandeau de légende), puis avancée image par image :
   chaque image est une capture d'écran, et ffmpeg assemble le tout en MP4 (H.264, 25 i/s).
   Aux moments clés (début de l'attaque, sortie de voie, alarmes) l'image est tenue quelques
   secondes avec une explication. Résultat : web/videos/<id>.mp4 et l'affiche <id>.jpg. */

const { chromium } = require("playwright");
const { execFileSync } = require("child_process");
const fs = require("fs");
const os = require("os");
const path = require("path");

const ROOT = path.resolve(__dirname, "..", "..");
const OUT = __dirname;
const FPS = 25;
const SEED = 1; // même bruit pour toutes les vidéos (choisi : comportement typique, aucune fausse alarme)

const SCENARIOS = [
  {
    id: "sans-attaque",
    title: "1 · Sans attaque",
    params: { attack: "none" },
    intro: "Un trajet normal : aucune attaque. On vérifie que les détecteurs ne crient pas au loup.",
    end: () => "Aucun détecteur ne s'est déclenché : leurs seuils sont réglés pour ne se tromper que sur environ 5 % des trajets sains.",
  },
  {
    id: "saut",
    title: "2 · Saut brutal de 10 m",
    params: { attack: "jump", jump: 10 },
    intro: "À 40 s, l'attaquant décale d'un coup la position GPS de 10 m vers la gauche de la route.",
    end: (d) => `Un saut se voit tout de suite : tous les détecteurs alertent en moins d'une seconde (${d}), avant que la voiture n'ait eu le temps de dévier.`,
  },
  {
    id: "rampe",
    title: "3 · Dérive lente : rampe de 0,3 m/s",
    params: { attack: "ramp", ramp: 0.3 },
    intro: "À 40 s, le décalage du GPS se met à grandir de 0,3 m chaque seconde. Aucune mesure ne paraît aberrante.",
    end: (d) => `Sur une dérive, le NIS, sans mémoire, réagit tard. CUSUM et le LSTM donnent l'alerte bien avant (${d}).`,
  },
  {
    id: "escalier",
    title: "4 · Escalier : 1 m toutes les 3 s",
    params: { attack: "staircase", stepsize: 1, stepint: 3 },
    intro: "À 40 s, le GPS est décalé par petites marches de 1 m, chacune noyée dans le bruit du capteur.",
    end: (d) => `Sur l'escalier, le LSTM sur les résidus alerte le premier (${d}) : sa mémoire reconnaît l'accumulation des marches.`,
  },
  {
    id: "derive-tres-lente",
    title: "5 · Cas difficile : rampe de 0,1 m/s",
    params: { attack: "ramp", ramp: 0.1 },
    intro: "Une dérive trois fois plus lente : le décalage ne grandit que de 0,1 m par seconde.",
    end: (d) => `Plus la dérive est lente, plus elle est discrète : les détections arrivent tard (${d}). C'est la limite de l'approche.`,
  },
  {
    id: "conduite-vraie-position",
    title: "6 · Même attaque, voiture guidée par sa vraie position",
    params: { attack: "ramp", ramp: 0.3, fromest: 0 },
    intro: "La même rampe de 0,3 m/s, mais la voiture se dirige d'après sa vraie position et non d'après son estimation.",
    end: (d) => `Les détecteurs voient l'attaque (${d}), mais la voiture reste sur sa route : c'est la boucle fermée, braquer d'après l'estimation, qui rend l'attaque dangereuse.`,
  },
];

const VIDEO_CSS = `
  .site, .page-head, .controls, .site-foot, .player, #callout, .card:has(#alarm-body), .card:has(#events) { display: none !important; }
  body { background: #f5f6f8; overflow: hidden; }
  main.wrap { max-width: none; padding: 52px 14px 0 !important; }
  .sim-layout { grid-template-columns: minmax(0, 1fr) !important; gap: 0; }
  .sim-main { gap: 8px; }
  .kpis { grid-template-columns: repeat(4, 1fr) !important; gap: 8px; }
  .kpi { padding: 4px 12px; }
  .kpi-label { font-size: .75rem; }
  .kpi-value { font-size: 1.15rem; }
  .maps, .charts { gap: 8px; grid-template-columns: 1.6fr 1fr !important; }
  .charts { grid-template-columns: 1fr 1fr !important; }
  .card { padding: 8px 12px; }
  figcaption { margin-bottom: 2px; font-size: .78rem; }
  .legend { font-size: .7rem; gap: 2px 10px; margin: 0; }
  #vbar { position: fixed; top: 0; left: 0; right: 0; height: 44px; background: #0f172a; color: #fff; display: flex;
          align-items: center; justify-content: space-between; padding: 0 16px; font: 600 17px system-ui, sans-serif; z-index: 50; }
  #vbar small { color: #93c5fd; font-weight: 600; font-size: 13px; }
  #vcap { position: fixed; left: 0; right: 0; bottom: 0; min-height: 66px; background: rgba(15,23,42,.94); color: #e5e7eb;
          padding: 9px 18px; font: 15px/1.45 system-ui, sans-serif; z-index: 50; display: grid; gap: 2px; }
  #vcap .t { color: #fbbf24; font-weight: 700; font-size: 13px; }
  #vcap .w { color: #cbd5e1; font-size: 14px; }
  #vcap b { color: #fff; }
  #vcap.hold { background: rgba(120,53,15,.96); }
  #vcap.hold .w { color: #fde68a; }
`;

async function record(page, sc, tmp) {
  const q = new URLSearchParams({ seed: SEED, guided: 0, ...sc.params }).toString();
  await page.goto(`file://${ROOT}/simulation.html?${q}`);
  await page.addStyleTag({ content: VIDEO_CSS });
  await page.evaluate((title) => {
    const set = (id, h) => document.getElementById(id).setAttribute("height-css", h);
    set("map", 196); set("zoom", 196); set("dev", 172); set("scores", 172);
    const bar = document.createElement("div");
    bar.id = "vbar";
    bar.innerHTML = `<span>${title}</span><small>Simulateur de leurrage GPS · filtre de Kalman + LSTM</small>`;
    const cap = document.createElement("div");
    cap.id = "vcap";
    document.body.append(bar, cap);
  }, sc.title);
  await page.evaluate(() => window.dispatchEvent(new Event("resize")));
  await page.waitForTimeout(300);

  // le déroulé : événements commentés et texte de fin
  const info = await page.evaluate(() => {
    const s = window.GPSApp.sim;
    return {
      n: s.n,
      start: s.startIdx,
      t: s.out.t,
      events: s.events.filter((e) => e.kind).map((e) => ({ i: e.i, kind: e.kind, det: e.det || null, html: e.html })),
      delays: Object.fromEntries(
        Object.entries(s.alarms).map(([k, a]) => [k, a.hitAt === null ? null : s.out.t[a.hitAt] - s.cfg.attack_start])
      ),
    };
  });
  const fmt = (v) => v.toFixed(1).replace(".", ",");
  const delays = Object.entries(info.delays)
    .filter(([, v]) => v !== null)
    .sort((a, b) => a[1] - b[1])
    .map(([k, v]) => `${k} ${fmt(v)} s`)
    .join(", ");
  const endText = sc.end(delays || "aucune alarme");

  let frame = 0;
  const shot = async () => {
    const f = path.join(tmp, String(frame++).padStart(5, "0") + ".png");
    await page.screenshot({ path: f });
    return f;
  };
  const hold = (file, seconds) => {
    for (let k = 1; k < seconds * FPS; k++) fs.copyFileSync(file, path.join(tmp, String(frame++).padStart(5, "0") + ".png"));
  };
  const caption = (html, cls = "") =>
    page.evaluate(([h, c]) => {
      const el = document.getElementById("vcap");
      el.className = c;
      el.innerHTML = h;
    }, [html, cls]);
  const show = (i) => page.evaluate((k) => window.GPSApp.setIdx(k), i);

  // ouverture
  await show(0);
  await caption(`<span class="t">Le scénario</span><span>${sc.intro}</span>`, "hold");
  hold(await shot(), 4);

  // lecture : ×10 avant l'attaque, ×5 ensuite ; pause commentée à chaque événement
  let last = `<span class="w">${sc.intro}</span>`;
  const stops = [...new Set(info.events.map((e) => e.i))].sort((a, b) => a - b);
  let i = 0;
  while (i < info.n - 1) {
    const stepsPerFrame = i < info.start - 20 ? 4 : 2;
    let next = Math.min(info.n - 1, i + stepsPerFrame);
    const stop = stops.find((s) => s > i && s <= next);
    if (stop !== undefined) next = stop;
    i = next;
    await show(i);
    if (stop !== undefined) {
      const evs = info.events.filter((e) => e.i === stop);
      const texts = evs.map((e) => e.html);
      const whyTxt = await page.evaluate((k) => {
        window.GPSApp.showCallout(k);
        const t = [...document.querySelectorAll("#gc-text .gc-why")].map((p) => p.textContent);
        window.GPSApp.hideCallout();
        return t;
      }, stop);
      const tlabel = `t = ${fmt(info.t[stop])} s`;
      await caption(`<span class="t">${tlabel}</span><span>${texts.join(" ")}</span><span class="w">${whyTxt.join(" ")}</span>`, "hold");
      hold(await shot(), evs.length > 1 ? 5 : 4);
      last = `<span>${texts[texts.length - 1]}</span>`;
      await caption(`<span class="t">${tlabel}</span>${last}`);
    } else {
      await caption(`<span class="t">t = ${fmt(info.t[i])} s</span>${last}`);
      await shot();
    }
  }
  await caption(`<span class="t">À retenir</span><span>${endText}</span>`, "hold");
  hold(await shot(), 5);

  return { frames: frame, delays: info.delays, endText };
}

(async () => {
  const only = process.argv.slice(2);
  const list = SCENARIOS.filter((s) => !only.length || only.includes(s.id));
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1280, height: 720 }, deviceScaleFactor: 1 });
  page.on("pageerror", (e) => console.error("page error:", e.message));
  const summary = {};
  for (const sc of list) {
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "gps-video-"));
    const t0 = Date.now();
    const r = await record(page, sc, tmp);
    const mp4 = path.join(OUT, `${sc.id}.mp4`);
    execFileSync("ffmpeg", ["-y", "-loglevel", "error", "-framerate", String(FPS), "-i", path.join(tmp, "%05d.png"),
      "-c:v", "libx264", "-preset", "slow", "-crf", "27", "-pix_fmt", "yuv420p", "-movflags", "+faststart", mp4]);
    // affiche : dernière image (tout le trajet et les alarmes sont visibles)
    const last = path.join(tmp, String(r.frames - 1).padStart(5, "0") + ".png");
    execFileSync("ffmpeg", ["-y", "-loglevel", "error", "-i", last, "-vf", "scale=960:-1", "-q:v", "4", path.join(OUT, `${sc.id}.jpg`)]);
    fs.rmSync(tmp, { recursive: true, force: true });
    const mb = (fs.statSync(mp4).size / 1e6).toFixed(1);
    console.log(`${sc.id}: ${(r.frames / FPS).toFixed(0)} s, ${mb} Mo (${((Date.now() - t0) / 1000).toFixed(0)} s)`, r.delays);
    summary[sc.id] = { seconds: Math.round(r.frames / FPS), delays: r.delays, end: r.endText };
  }
  fs.writeFileSync(path.join(OUT, "summary.json"), JSON.stringify(summary, null, 1));
  await browser.close();
})();
