/* Petit traceur de courbes sur <canvas>, sans bibliothèque externe. */
(function (root) {
  "use strict";

  const FONT = '12px system-ui, -apple-system, "Segoe UI", Roboto, sans-serif';

  /** Prépare le canvas pour un écran haute densité. Rend le contexte et la taille CSS. */
  function setup(canvas) {
    const dpr = root.devicePixelRatio || 1;
    const w = canvas.clientWidth;
    const h = Number(canvas.getAttribute("height-css") || canvas.getAttribute("height"));
    if (!canvas.getAttribute("height-css")) canvas.setAttribute("height-css", h);
    canvas.style.height = h + "px";
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.font = FONT;
    return { ctx, w, h };
  }

  /** Graduations « rondes » entre a et b. */
  function ticks(a, b, n) {
    const span = b - a;
    if (!(span > 0)) return [a];
    const raw = span / n;
    const mag = Math.pow(10, Math.floor(Math.log10(raw)));
    const step = [1, 2, 5, 10].map((m) => m * mag).find((s) => s >= raw);
    const out = [];
    for (let v = Math.ceil(a / step) * step; v <= b + 1e-9; v += step) out.push(Math.abs(v) < 1e-9 ? 0 : v);
    return out;
  }

  function fmt(v) {
    const s = Math.abs(v) >= 100 || Number.isInteger(v) ? v.toFixed(0) : v.toFixed(1);
    return s.replace(".", ",").replace("-", "−");
  }

  /**
   * Dessine un panneau de graphique dans la zone {x, y, w, h} du contexte.
   * opts : xlim, ylim, series[{x, y, color, width, dash, upto, dots, alpha}],
   *        hlines[{y, color, dash}], vlines[{x, color, dash, width}],
   *        markers[{x, y, color, r}], xlabel, ylabel, equal, grid.
   * Rend la fonction de projection (données -> pixels).
   */
  function panel(ctx, box, opts) {
    const pad = Object.assign({ l: 46, r: 10, t: 8, b: opts.xlabel ? 34 : 18 }, opts.pad || {});
    const px0 = box.x + pad.l;
    const py0 = box.y + pad.t;
    const pw = box.w - pad.l - pad.r;
    const ph = box.h - pad.t - pad.b;
    let [x0, x1] = opts.xlim;
    let [y0, y1] = opts.ylim;
    if (opts.equal) {
      // même échelle en x et en y : on élargit l'axe trop court
      const sx = pw / (x1 - x0);
      const sy = ph / (y1 - y0);
      if (sx > sy) {
        const c = (x0 + x1) / 2;
        const half = pw / sy / 2;
        x0 = c - half;
        x1 = c + half;
      } else {
        const c = (y0 + y1) / 2;
        const half = ph / sx / 2;
        y0 = c - half;
        y1 = c + half;
      }
    }
    const X = (v) => px0 + ((v - x0) / (x1 - x0)) * pw;
    const Y = (v) => py0 + ph - ((v - y0) / (y1 - y0)) * ph;

    // fond, grille, axes
    ctx.save();
    ctx.fillStyle = "#fff";
    ctx.fillRect(px0, py0, pw, ph);
    ctx.strokeStyle = "#eceef2";
    ctx.lineWidth = 1;
    ctx.fillStyle = "#6b7280";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (const v of ticks(y0, y1, Math.max(2, Math.floor(ph / 40)))) {
      ctx.beginPath();
      ctx.moveTo(px0, Y(v));
      ctx.lineTo(px0 + pw, Y(v));
      ctx.stroke();
      ctx.fillText(fmt(v), px0 - 6, Y(v));
    }
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (const v of ticks(x0, x1, Math.max(2, Math.floor(pw / 80)))) {
      ctx.beginPath();
      ctx.moveTo(X(v), py0);
      ctx.lineTo(X(v), py0 + ph);
      ctx.stroke();
      ctx.fillText(fmt(v), X(v), py0 + ph + 4);
    }
    ctx.strokeStyle = "#c4c8d0";
    ctx.strokeRect(px0, py0, pw, ph);
    if (opts.xlabel) ctx.fillText(opts.xlabel, px0 + pw / 2, py0 + ph + 19);
    if (opts.ylabel) {
      ctx.save();
      ctx.translate(box.x + 11, py0 + ph / 2);
      ctx.rotate(-Math.PI / 2);
      ctx.textBaseline = "middle";
      ctx.fillStyle = "#374151";
      ctx.fillText(opts.ylabel, 0, 0);
      ctx.restore();
    }

    // tout ce qui suit est découpé à la zone de tracé
    ctx.beginPath();
    ctx.rect(px0, py0, pw, ph);
    ctx.clip();

    for (const l of opts.hlines || []) {
      ctx.strokeStyle = l.color || "#111";
      ctx.lineWidth = l.width || 1.2;
      ctx.setLineDash(l.dash || [5, 4]);
      ctx.beginPath();
      ctx.moveTo(px0, Y(l.y));
      ctx.lineTo(px0 + pw, Y(l.y));
      ctx.stroke();
    }
    for (const l of opts.vlines || []) {
      ctx.strokeStyle = l.color || "#111";
      ctx.lineWidth = l.width || 1;
      ctx.setLineDash(l.dash || []);
      ctx.beginPath();
      ctx.moveTo(X(l.x), py0);
      ctx.lineTo(X(l.x), py0 + ph);
      ctx.stroke();
    }
    ctx.setLineDash([]);

    for (const s of opts.series || []) {
      const n = Math.min(s.upto == null ? s.x.length : s.upto + 1, s.x.length);
      const from = s.from || 0;
      ctx.globalAlpha = s.alpha == null ? 1 : s.alpha;
      if (s.dots) {
        ctx.fillStyle = s.color;
        for (let i = from; i < n; i++) ctx.fillRect(X(s.x[i]) - 1, Y(s.y[i]) - 1, 2, 2);
      } else {
        ctx.strokeStyle = s.color;
        ctx.lineWidth = s.width || 1.5;
        ctx.setLineDash(s.dash || []);
        ctx.beginPath();
        for (let i = from; i < n; i++) {
          // les valeurs hors cadre sont ramenées au bord (sinon les traits partent à l'infini)
          const yy = Math.max(y0 - (y1 - y0), Math.min(y1 + (y1 - y0), s.y[i]));
          if (i === from) ctx.moveTo(X(s.x[i]), Y(yy));
          else ctx.lineTo(X(s.x[i]), Y(yy));
        }
        ctx.stroke();
        ctx.setLineDash([]);
      }
      ctx.globalAlpha = 1;
    }

    for (const m of opts.markers || []) {
      ctx.fillStyle = m.color;
      ctx.strokeStyle = m.stroke || "#111";
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.arc(X(m.x), Y(m.y), m.r || 6, 0, 2 * Math.PI);
      if (!m.hollow) ctx.fill();
      ctx.stroke();
    }
    ctx.restore();
    return { X, Y, x0, x1, y0, y1, px0, py0, pw, ph };
  }

  /** Petite étiquette en haut à gauche d'un panneau. */
  function tag(ctx, proj, text, color) {
    ctx.save();
    ctx.font = "600 " + FONT;
    const w = ctx.measureText(text).width + 10;
    ctx.fillStyle = "rgba(255,255,255,.85)";
    ctx.fillRect(proj.px0 + 4, proj.py0 + 4, w, 18);
    ctx.fillStyle = color || "#111";
    ctx.textBaseline = "middle";
    ctx.fillText(text, proj.px0 + 9, proj.py0 + 13);
    ctx.restore();
  }

  root.Charts = { setup, panel, tag, ticks };
})(window);
