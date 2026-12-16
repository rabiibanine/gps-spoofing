/* Interface du simulateur : commandes, lecture animée, cartes, graphiques et journal. */
(function () {
  "use strict";

  const M = window.GPS_MODEL;
  const S = window.GPSSim;
  const C = window.Charts;
  const $ = (id) => document.getElementById(id);
  const K = M.alarm_k;

  const DETS = [
    { key: "D1 NIS", color: "#d62728", what: "chaque résidu de Kalman, isolément" },
    { key: "D2 CUSUM", color: "#f08c00", what: "la somme cumulée des petits résidus" },
    { key: "D4 LSTM", color: "#1c7ed6", what: "la suite des résidus, avec une mémoire apprise" },
  ];
  const COL = { route: "#9aa1ad", truth: "#111827", belief: "#9c36b5", gps: "#adb5bd", attack: "#e8590c" };
  const LANE_HALF = 1.75; // demi-largeur d'une voie de 3,5 m

  const fr = (v, d = 1) => v.toFixed(d).replace(".", ",").replace("-", "−");
  const ATTACK_TXT = {
    jump: (c) => `saut de ${fr(c.jump_size)} m`,
    ramp: (c) => `rampe de ${fr(c.ramp_rate, 2)} m/s`,
    staircase: (c) => `escalier de ${fr(c.step_size)} m toutes les ${fr(c.step_interval)} s`,
    none: () => "aucune attaque",
  };

  let sim = null; // résultat de la dernière simulation
  let idx = 0; // pas de temps affiché
  let playing = false;
  let lastFrame = 0;
  let acc = 0;

  // ------------------------------------------------------------------ commandes
  const sliders = {
    start: (v) => `${fr(+v, 0)} s`,
    jump: (v) => `${fr(+v)} m`,
    ramp: (v) => `${fr(+v, 2)} m/s`,
    stepsize: (v) => `${fr(+v)} m`,
    stepint: (v) => `${fr(+v)} s`,
  };
  function refreshControls() {
    for (const [id, f] of Object.entries(sliders)) $(id + "-v").textContent = f($(id).value);
    const a = $("attack").value;
    document.querySelectorAll("[data-attack]").forEach((el) => (el.hidden = el.dataset.attack !== a));
    document.querySelector('[data-for="start"]').hidden = a === "none";
    document.querySelectorAll("[data-attack-value]").forEach((c) => c.setAttribute("aria-checked", String(c.dataset.attackValue === a)));
    $("recap").innerHTML = recapText();
  }
  function setAttack(v) {
    $("attack").value = v;
    refreshControls();
  }
  Object.keys(sliders).forEach((id) => $(id).addEventListener("input", refreshControls));
  ["fromest", "seed"].forEach((id) => $(id).addEventListener("input", refreshControls));
  document.querySelectorAll("[data-attack-value]").forEach((c) =>
    c.addEventListener("click", () => {
      setAttack(c.dataset.attackValue);
      if (mode === "quick") launch(true);
    })
  );
  $("dice").addEventListener("click", () => {
    $("seed").value = Math.floor(Math.random() * 100000);
    refreshControls();
    if (mode === "quick") launch(true);
  });
  $("run").addEventListener("click", () => launch(true));

  /** Le scénario choisi, en une phrase. */
  function recapText() {
    const a = $("attack").value;
    const cfg = {
      jump_size: +$("jump").value,
      ramp_rate: +$("ramp").value,
      step_size: +$("stepsize").value,
      step_interval: +$("stepint").value,
    };
    const drive = $("fromest").checked
      ? "La voiture se dirige d'après son <b>estimation Kalman</b>"
      : "La voiture se dirige d'après sa <b>vraie position</b>";
    const atk =
      a === "none"
        ? "<b>Aucune attaque</b> : un trajet normal de 1,3 km à 10 m/s."
        : `<b>${ATTACK_TXT[a](cfg)[0].toUpperCase() + ATTACK_TXT[a](cfg).slice(1)}</b> sur le GPS, à partir de ${fr(+$("start").value, 0)} s.`;
    return `${atk} ${drive} ; graine du bruit : ${Math.max(0, Math.floor(+$("seed").value || 0))}.`;
  }

  // ------------------------------------------------------------------ réglage pas à pas
  let mode = "steps";
  let step = 1;
  function showStep(n) {
    step = Math.max(1, Math.min(4, n));
    const panel = $("controls");
    panel.querySelectorAll(".wstep").forEach((el) => (el.hidden = mode === "steps" && +el.dataset.step !== step));
    panel.querySelectorAll("[data-goto-step]").forEach((b) => {
      const k = +b.dataset.gotoStep;
      b.classList.toggle("current", k === step);
      b.classList.toggle("done", k < step);
      if (k === step) b.setAttribute("aria-current", "step");
      else b.removeAttribute("aria-current");
    });
    $("prev").disabled = step === 1;
    $("next").hidden = step === 4;
  }
  function setMode(m) {
    mode = m;
    $("controls").classList.toggle("mode-steps", m === "steps");
    $("controls").classList.toggle("mode-quick", m === "quick");
    document.querySelectorAll("[data-mode]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.mode === m)));
    showStep(m === "steps" ? step : 4);
  }
  document.querySelectorAll("[data-mode]").forEach((b) => b.addEventListener("click", () => setMode(b.dataset.mode)));
  document.querySelectorAll("[data-goto-step]").forEach((b) => b.addEventListener("click", () => showStep(+b.dataset.gotoStep)));
  $("prev").addEventListener("click", () => showStep(step - 1));
  $("next").addEventListener("click", () => showStep(step + 1));

  const PRESETS = {
    ramp: { attack: "ramp", ramp: 0.3, start: 40 },
    jump: { attack: "jump", jump: 10, start: 40 },
    staircase: { attack: "staircase", stepsize: 1, stepint: 3, start: 40 },
    none: { attack: "none" },
  };
  document.querySelectorAll("[data-preset]").forEach((b) =>
    b.addEventListener("click", () => {
      const p = PRESETS[b.dataset.preset];
      for (const [id, v] of Object.entries(p)) $(id).value = v;
      $("fromest").checked = true;
      refreshControls();
      launch(true);
    })
  );

  $("thr-note").textContent =
    `Seuils fixés une fois pour toutes : ${Math.round(M.target_fa * 100)} % de fausses alarmes sur des trajets sains, ` +
    `alarme après ${K} pas consécutifs au-dessus du seuil. Les plages des curseurs sont celles vues à l'entraînement du LSTM.`;

  // ------------------------------------------------------------------ simulation
  function launch(play) {
    const cfg = Object.assign({}, M.config, {
      attack_type: $("attack").value,
      attack_start: +$("start").value,
      jump_size: +$("jump").value,
      ramp_rate: +$("ramp").value,
      step_size: +$("stepsize").value,
      step_interval: +$("stepint").value,
      seed: Math.max(0, Math.floor(+$("seed").value || 0)),
      control_from_estimate: $("fromest").checked,
    });
    const out = S.runSimulation(cfg);
    const n = out.t.length;
    const scores = {
      "D1 NIS": out.nis,
      "D2 CUSUM": S.cusumScore(out, M.kappa),
      "D4 LSTM": S.lstmScore(out, M),
    };
    const attacked = cfg.attack_type !== "none";
    // premier pas où l'attaque est active (même règle que l'étiquette : t >= début)
    const startIdx = attacked ? out.label.indexOf(1) : n;
    const alarms = {};
    for (const d of DETS) {
      const thr = M.thresholds[d.key];
      const first = S.firstAlarm(scores[d.key], thr, K, 0);
      alarms[d.key] = {
        falseAt: first !== null && first < startIdx ? first : null, // alarme alors qu'il n'y a pas d'attaque
        hitAt: attacked && startIdx < n ? S.firstAlarm(scores[d.key], thr, K, startIdx) : null,
      };
    }
    sim = { cfg, out, n, scores, alarms, startIdx, attacked, events: buildEvents(cfg, out, alarms, startIdx) };
    guideShown = new Set();
    hideCallout();
    sim.ranges = computeRanges(sim);
    $("scrub").max = n - 1;
    setIdx(play ? 0 : n - 1);
    if (play) startPlaying();
    else stopPlaying();
  }

  function computeRanges(s) {
    const o = s.out;
    const maxAbs = (a) => a.reduce((m, v) => Math.max(m, Math.abs(v)), 0);
    const yMap = Math.max(32, maxAbs(o.y) + 4, maxAbs(o.est_y) + 4);
    const devVals = o.attack_offset.concat(o.cte.map((v) => -v), o.est_cte.map((v) => -v));
    const devLo = Math.min(-2, ...devVals);
    const devHi = Math.max(4, ...devVals);
    return { yMap, dev: [devLo - 0.5, devHi * 1.08 + 0.5] };
  }

  // ------------------------------------------------------------------ journal
  function buildEvents(cfg, out, alarms, startIdx) {
    const ev = [];
    const n = out.t.length;
    ev.push({
      i: 0,
      cls: "",
      html: cfg.control_from_estimate
        ? "Départ : la voiture suit un itinéraire de 1,3 km à 10 m/s en se fiant à son <b>estimation Kalman</b>."
        : "Départ : la voiture se dirige d'après sa <b>vraie</b> position. L'attaque pourra fausser l'estimation, pas la conduite.",
    });
    if (cfg.attack_type !== "none") {
      ev.push({ i: startIdx, kind: "attack", cls: "attack", html: `Début de l'attaque : <b>${ATTACK_TXT[cfg.attack_type](cfg)}</b> sur la position GPS.` });
      const out1 = out.cte.findIndex((v, i) => i >= startIdx && Math.abs(v) > LANE_HALF);
      if (out1 >= 0)
        ev.push({
          i: out1,
          kind: "lane",
          cls: "warn",
          html: `La voiture <b>sort de sa voie</b> (écart réel &gt; ${fr(LANE_HALF, 2)} m), ${fr(out.t[out1] - cfg.attack_start)} s après le début de l'attaque, alors qu'elle se croit à ${fr(Math.abs(out.est_cte[out1]))} m de sa route.`,
        });
    }
    for (const d of DETS) {
      const a = alarms[d.key];
      if (a.falseAt !== null)
        ev.push({ i: a.falseAt, kind: "false", det: d.key, cls: "bad", html: `<b style="color:${d.color}">${d.key}</b> : fausse alarme (aucune attaque en cours).` });
      if (a.hitAt !== null)
        ev.push({
          i: a.hitAt,
          kind: "alarm",
          det: d.key,
          cls: "good",
          html: `<b style="color:${d.color}">${d.key}</b> donne l'alerte ${fr(out.t[a.hitAt] - cfg.attack_start)} s après le début de l'attaque ; la voiture est alors à ${fr(Math.abs(out.cte[a.hitAt]))} m de sa route.`,
        });
    }
    const missed = DETS.filter((d) => cfg.attack_type !== "none" && alarms[d.key].hitAt === null).map((d) => d.key);
    let endTxt = `Arrivée. Écart réel final : <b>${fr(Math.abs(out.cte[n - 1]))} m</b>`;
    if (cfg.attack_type !== "none") endTxt += `, décalage GPS final : ${fr(out.attack_offset[n - 1])} m`;
    endTxt += ".";
    if (missed.length) endTxt += ` Attaque jamais détectée par : ${missed.join(", ")}.`;
    ev.push({ i: n - 1, cls: "", html: endTxt });
    return ev.sort((a, b) => a.i - b.i);
  }

  // ------------------------------------------------------------------ lecture
  function setIdx(i) {
    idx = Math.max(0, Math.min(sim.n - 1, Math.round(i)));
    $("scrub").value = idx;
    draw();
  }
  function startPlaying() {
    if (idx >= sim.n - 1) {
      setIdx(0);
      guideShown = new Set();
    }
    hideCallout();
    playing = true;
    acc = 0;
    lastFrame = performance.now();
    $("play").textContent = "❚❚";
    $("play").setAttribute("aria-label", "Pause");
    requestAnimationFrame(tick);
  }
  function stopPlaying() {
    playing = false;
    $("play").textContent = "▶";
    $("play").setAttribute("aria-label", "Lecture");
  }
  function tick(now) {
    if (!playing) return;
    acc += (((now - lastFrame) / 1000) * +$("speed").value) / sim.cfg.dt;
    lastFrame = now;
    if (acc >= 1) {
      const step = Math.floor(acc);
      acc -= step;
      const from = idx;
      const stop = nextGuideStop(from, Math.min(sim.n - 1, idx + step));
      if (stop !== null) {
        setIdx(stop);
        stopPlaying();
        return showCallout(stop);
      }
      setIdx(idx + step);
    }
    if (idx >= sim.n - 1) return stopPlaying();
    requestAnimationFrame(tick);
  }

  // ------------------------------------------------------------------ pauses commentées
  let guideShown = new Set();
  /** Premier événement commenté dans ]from, to], ou null. */
  function nextGuideStop(from, to) {
    if (!$("guided").checked) return null;
    const ev = sim.events.find((e) => e.kind && e.i > from && e.i <= to && !guideShown.has(e));
    return ev ? ev.i : null;
  }
  const WHY = {
    attack: (cfg) =>
      ({
        jump: "Le décalage arrive d'un coup : la mesure GPS « saute » loin de ce que le filtre de Kalman attendait. C'est le cas le plus facile à détecter.",
        ramp: "Le décalage grandit lentement : à chaque pas, la mesure ne s'écarte presque pas de ce que le filtre attend, et le filtre suit la dérive.",
        staircase: "De petites marches régulières : chacune reste noyée dans le bruit du GPS (1 m), mais elles s'additionnent.",
      })[cfg.attack_type] +
      (cfg.control_from_estimate
        ? " La voiture ne sait rien : regardez la courbe orange (ce que l'attaquant injecte) dans le graphique du bas."
        : " Ici la voiture se dirige d'après sa vraie position : l'estimation sera trompée, mais pas la conduite."),
    lane: () =>
      "Sa position estimée (en violet) est restée sur la route : en « corrigeant » une erreur qui n'existe pas, la voiture s'est réellement déportée. C'est la boucle fermée qui transforme le mensonge en écart physique.",
    alarm: (cfg, det) =>
      ({
        "D1 NIS": "Le test du NIS ne regarde qu'un pas à la fois : il réagit quand un résidu isolé devient trop grand pour être du bruit.",
        "D2 CUSUM": "Le CUSUM additionne les petits résidus qui penchent toujours du même côté : une dérive finit par dépasser son seuil.",
        "D4 LSTM": "Le LSTM lit toute la suite des résidus avec une mémoire : il a appris à reconnaître la « signature » d'une attaque.",
      })[det],
    false: () =>
      "Aucune attaque n'est en cours : c'est une fausse alarme. Les seuils sont réglés pour que cela arrive sur environ 5 % des trajets sains.",
  };
  function showCallout(i) {
    const evs = sim.events.filter((e) => e.kind && e.i === i && !guideShown.has(e));
    evs.forEach((e) => guideShown.add(e));
    $("gc-time").textContent = `t = ${fr(sim.out.t[i])} s`;
    $("gc-text").innerHTML = evs.map((e) => `<p class="gc-what">${e.html}</p><p class="gc-why">${WHY[e.kind](sim.cfg, e.det)}</p>`).join("");
    $("callout").hidden = false;
  }
  function hideCallout() {
    $("callout").hidden = true;
  }
  $("gc-next").addEventListener("click", startPlaying);
  $("gc-skip").addEventListener("click", () => {
    $("guided").checked = false;
    startPlaying();
  });

  $("play").addEventListener("click", () => (playing ? stopPlaying() : startPlaying()));
  $("end").addEventListener("click", () => {
    stopPlaying();
    setIdx(sim.n - 1);
  });
  $("scrub").addEventListener("input", (e) => {
    stopPlaying();
    hideCallout();
    setIdx(+e.target.value);
  });

  // ------------------------------------------------------------------ dessin
  function draw() {
    if (!sim || $("simulateur").hidden) return;
    const o = sim.out;
    $("k-time").textContent = `${fr(o.t[idx])} s`;
    $("k-offset").textContent = `${fr(o.attack_offset[idx])} m`;
    $("k-cte").textContent = `${fr(Math.abs(o.cte[idx]))} m`;
    $("k-cte").classList.toggle("alert", Math.abs(o.cte[idx]) > LANE_HALF);
    $("k-belief").textContent = `${fr(Math.hypot(o.est_x[idx] - o.x[idx], o.est_y[idx] - o.y[idx]))} m`;
    drawMap();
    drawZoom();
    drawDeviation();
    drawScores();
    drawTable();
    drawEvents();
  }

  function alarmMarkers(sizeR) {
    const o = sim.out;
    const m = [];
    for (const d of DETS) {
      const a = sim.alarms[d.key];
      for (const i of [a.falseAt, a.hitAt])
        if (i !== null && i <= idx) m.push({ x: o.x[i], y: o.y[i], color: d.color, r: sizeR });
    }
    return m;
  }

  function drawMap() {
    const { ctx, w, h } = C.setup($("map"));
    const o = sim.out;
    const y = sim.ranges.yMap;
    const markers = alarmMarkers(6);
    if (sim.attacked && sim.startIdx <= idx)
      markers.unshift({ x: o.x[sim.startIdx], y: o.y[sim.startIdx], color: "#fff", stroke: COL.attack, r: 5, hollow: true });
    const p = C.panel(ctx, { x: 0, y: 0, w, h }, {
      xlim: [0, 1300],
      ylim: [-y, y],
      xlabel: "x (m)",
      ylabel: "y (m)",
      series: [
        { x: o.route.x, y: o.route.y, color: COL.route, width: 1.2, dash: [6, 4] },
        { x: o.gnss_x, y: o.gnss_y, color: COL.gps, dots: true, upto: idx, alpha: 0.6 },
        { x: o.est_x, y: o.est_y, color: COL.belief, width: 1.4, upto: idx },
        { x: o.x, y: o.y, color: COL.truth, width: 2, upto: idx },
      ],
      markers,
    });
    drawCar(ctx, p, o.x[idx], o.y[idx], o.theta[idx], 1);
  }

  function drawZoom() {
    const { ctx, w, h } = C.setup($("zoom"));
    const o = sim.out;
    const cx = o.x[idx];
    const cy = o.y[idx];
    const from = Math.max(0, idx - 400);
    const p = C.panel(ctx, { x: 0, y: 0, w, h }, {
      xlim: [cx - 30, cx + 30],
      ylim: [cy - 30, cy + 30],
      equal: true,
      xlabel: "x (m)",
      series: [
        { x: o.route.x, y: o.route.y, color: COL.route, width: 1.2, dash: [6, 4] },
        { x: o.gnss_x, y: o.gnss_y, color: COL.gps, dots: true, from: Math.max(0, idx - 60), upto: idx },
        { x: o.est_x, y: o.est_y, color: COL.belief, width: 1.6, from, upto: idx },
        { x: o.x, y: o.y, color: COL.truth, width: 2.2, from, upto: idx },
      ],
      markers: alarmMarkers(7).concat([{ x: o.est_x[idx], y: o.est_y[idx], color: "#fff", stroke: COL.belief, r: 7, hollow: true }]),
    });
    drawCar(ctx, p, cx, cy, o.theta[idx], 1.6);
    // trait entre position réelle et position crue
    ctx.save();
    ctx.strokeStyle = COL.belief;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(p.X(cx), p.Y(cy));
    ctx.lineTo(p.X(o.est_x[idx]), p.Y(o.est_y[idx]));
    ctx.stroke();
    ctx.restore();
  }

  function drawCar(ctx, p, x, y, theta, scale) {
    ctx.save();
    ctx.translate(p.X(x), p.Y(y));
    ctx.rotate(-theta); // l'axe y de l'écran est inversé
    ctx.scale(scale, scale);
    ctx.fillStyle = COL.truth;
    ctx.strokeStyle = "#fff";
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(9, 0);
    ctx.lineTo(-6, -5.5);
    ctx.lineTo(-3, 0);
    ctx.lineTo(-6, 5.5);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
    ctx.restore();
  }

  function timeVlines(withCursor) {
    const o = sim.out;
    const v = [];
    if (sim.attacked) v.push({ x: sim.cfg.attack_start, color: COL.attack, dash: [2, 3], width: 1.2 });
    if (withCursor) v.push({ x: o.t[idx], color: "#ced4da", width: 1 });
    return v;
  }

  function drawDeviation() {
    const { ctx, w, h } = C.setup($("dev"));
    const o = sim.out;
    const neg = (a) => a.map((v) => -v);
    const v = timeVlines(true);
    for (const d of DETS) {
      const i = sim.alarms[d.key].hitAt ?? sim.alarms[d.key].falseAt;
      if (i !== null && i <= idx) v.push({ x: o.t[i], color: d.color, width: 1.6 });
    }
    C.panel(ctx, { x: 0, y: 0, w, h }, {
      xlim: [0, o.t[sim.n - 1]],
      ylim: sim.ranges.dev,
      xlabel: "temps (s)",
      ylabel: "mètres",
      vlines: v,
      hlines: [{ y: LANE_HALF, color: "#e9a5a5", dash: [2, 3], width: 1 }],
      series: [
        { x: o.t, y: o.attack_offset, color: COL.attack, width: 1.6, upto: idx },
        { x: o.t, y: neg(o.est_cte), color: COL.belief, width: 1.3, upto: idx },
        { x: o.t, y: neg(o.cte), color: COL.truth, width: 2, upto: idx },
      ],
    });
  }

  function scoreRange(key, s, thr) {
    let lo = Infinity;
    let hi = -Infinity;
    for (const v of s) {
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
    if (key === "D4 LSTM") return [Math.max(lo, -15) - 0.5, Math.min(Math.max(hi, thr + 2), 40) + 1];
    return [0, Math.max(thr * 2, Math.min(hi * 1.05, thr * 5))];
  }

  function drawScores() {
    const { ctx, w, h } = C.setup($("scores"));
    const o = sim.out;
    const ph = (h - 18) / 3;
    DETS.forEach((d, k) => {
      const thr = M.thresholds[d.key];
      const s = sim.scores[d.key];
      const v = timeVlines(true);
      const a = sim.alarms[d.key];
      for (const i of [a.falseAt, a.hitAt]) if (i !== null && i <= idx) v.push({ x: o.t[i], color: d.color, width: 2 });
      const p = C.panel(ctx, { x: 0, y: k * ph, w, h: ph + (k === 2 ? 18 : 0) }, {
        xlim: [0, o.t[sim.n - 1]],
        ylim: scoreRange(d.key, s, thr),
        xlabel: k === 2 ? "temps (s)" : null,
        pad: { b: k === 2 ? 34 : 16 },
        vlines: v,
        hlines: [{ y: thr, color: "#111" }],
        series: [{ x: o.t, y: s, color: d.color, width: 1, upto: idx }],
      });
      C.tag(ctx, p, d.key, d.color);
    });
  }

  function drawTable() {
    const o = sim.out;
    const atEnd = idx >= sim.n - 1;
    const rows = DETS.map((d) => {
      const a = sim.alarms[d.key];
      const fa = a.falseAt !== null && a.falseAt <= idx;
      const hit = a.hitAt !== null && a.hitAt <= idx;
      let first = "–";
      let delay = "–";
      let dev = "–";
      // colonnes : la vraie détection si elle a eu lieu, sinon la fausse alarme
      const shown = hit ? a.hitAt : fa ? a.falseAt : null;
      if (shown !== null) {
        first = `${fr(o.t[shown])} s`;
        dev = `${fr(Math.abs(o.cte[shown]))} m`;
      }
      if (hit) delay = `<b>${fr(o.t[a.hitAt] - sim.cfg.attack_start)} s</b>`;

      let verdict;
      if (hit) verdict = `<span class="badge good">Attaque détectée</span>`;
      else if (!sim.attacked && fa) verdict = "";
      else if (!sim.attacked || idx < sim.startIdx)
        verdict = atEnd && !sim.attacked ? `<span class="badge good">Correct : aucune alarme</span>` : `<span class="badge">En surveillance</span>`;
      else verdict = atEnd ? `<span class="badge bad">Attaque manquée</span>` : `<span class="badge warn">Attaque en cours, pas encore vue</span>`;
      if (fa) verdict = `<span class="badge bad">Fausse alarme à ${fr(o.t[a.falseAt])} s</span> ` + verdict;
      return `<tr><td><span class="dot" style="background:${d.color}"></span><b>${d.key}</b></td><td>${d.what}</td><td>${first}</td><td>${delay}</td><td>${dev}</td><td>${verdict}</td></tr>`;
    });
    $("alarm-body").innerHTML = rows.join("");
  }

  function drawEvents() {
    const o = sim.out;
    $("events").innerHTML = sim.events
      .filter((e) => e.i <= idx)
      .map((e) => `<li class="${e.cls}"><time>${fr(o.t[e.i])} s</time><span>${e.html}</span></li>`)
      .join("");
  }

  // ------------------------------------------------------------------ légende
  $("map-legend").innerHTML = [
    `<span><i class="ln dash" style="border-color:${COL.route}"></i>itinéraire prévu</span>`,
    `<span><i class="ln" style="border-color:${COL.truth}"></i>trajet <b>réel</b> de la voiture</span>`,
    `<span><i class="ln" style="border-color:${COL.belief}"></i>position <b>crue</b> (estimation Kalman)</span>`,
    `<span><i class="pt" style="background:${COL.gps}"></i>mesures GPS reçues</span>`,
    `<span><i class="ln" style="border-color:${COL.attack}"></i>décalage injecté par l'attaquant</span>`,
    `<span><i class="ln" style="border-color:#e9a5a5;border-top-style:dotted"></i>bord de la voie (1,75 m)</span>`,
    ...DETS.map((d) => `<span><i class="pt round" style="background:${d.color}"></i>alarme ${d.key}</span>`),
  ].join("");

  let resizeTimer = null;
  window.addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(draw, 100);
  });

  // ------------------------------------------------------------------ démarrage
  /** Réglages passés dans l'adresse, ex. simulation.html?attack=ramp&ramp=0.3&seed=7 (liens de la page Vidéos). */
  function applyUrl() {
    const q = new URLSearchParams(location.search);
    if (![...q.keys()].length) return false;
    if (["ramp", "staircase", "jump", "none"].includes(q.get("attack"))) $("attack").value = q.get("attack");
    for (const id of ["start", "jump", "ramp", "stepsize", "stepint", "seed"]) if (q.has(id)) $(id).value = q.get(id);
    if (q.has("fromest")) $("fromest").checked = q.get("fromest") !== "0";
    if (q.has("guided")) $("guided").checked = q.get("guided") !== "0";
    if (q.has("speed")) $("speed").value = q.get("speed");
    if (q.get("mode") === "quick") setMode("quick");
    return true;
  }

  // accès pour le script d'enregistrement des vidéos (web/videos/record.js)
  window.GPSApp = {
    get sim() { return sim; },
    get idx() { return idx; },
    setIdx: (i) => { stopPlaying(); setIdx(i); },
    showCallout,
    hideCallout,
  };

  const fromUrl = applyUrl();
  refreshControls();
  showStep(fromUrl ? 4 : 1);
  launch(false);
})();
