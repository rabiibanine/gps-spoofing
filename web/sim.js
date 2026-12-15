/*
 * Portage JavaScript de la simulation Python (src/gps_spoofing/*.py).
 * Même modèle, mêmes équations, même ordre de calcul : véhicule (modèle bicyclette),
 * suivi de trajectoire (pure pursuit), capteurs bruités, attaque sur le GPS,
 * filtre de Kalman étendu (EKF), puis détecteurs D1 (NIS), D2 (CUSUM) et D4 (LSTM).
 *
 * Seul le générateur aléatoire diffère de NumPy : une même « graine » ne donne donc
 * pas exactement le même bruit qu'en Python, mais le bruit a la même loi, si bien que
 * les seuils calibrés en Python restent valables. Le portage a été vérifié en lui
 * donnant le bruit exact de NumPy : mêmes trajectoires et mêmes scores qu'en Python.
 */
(function (root) {
  "use strict";

  // ------------------------------------------------------------ hasard reproductible
  /** Générateur pseudo-aléatoire (mulberry32) + loi normale (Box-Muller). */
  function makeRng(seed) {
    let a = seed >>> 0;
    let spare = null;
    function uniform() {
      a = (a + 0x6d2b79f5) >>> 0;
      let t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    }
    return function standardNormal() {
      if (spare !== null) {
        const s = spare;
        spare = null;
        return s;
      }
      let u = 0;
      while (u === 0) u = uniform();
      const v = uniform();
      const r = Math.sqrt(-2 * Math.log(u));
      spare = r * Math.sin(2 * Math.PI * v);
      return r * Math.cos(2 * Math.PI * v);
    };
  }

  // ------------------------------------------------------------ itinéraire (route.py)
  function makeSineRoute(cfg) {
    const px = [];
    const py = [];
    for (let x = 0; x < cfg.route_length; x += cfg.route_spacing) {
      px.push(x);
      py.push(cfg.route_amplitude * Math.sin((2 * Math.PI * x) / cfg.route_wavelength));
    }
    const n = px.length;
    const s = new Float64Array(n);
    for (let i = 1; i < n; i++) s[i] = s[i - 1] + Math.hypot(px[i] - px[i - 1], py[i] - py[i - 1]);

    function nearestIndex(x, y) {
      let best = 0;
      let bestD = Infinity;
      for (let i = 0; i < n; i++) {
        const d = (px[i] - x) ** 2 + (py[i] - y) ** 2;
        if (d < bestD) {
          bestD = d;
          best = i;
        }
      }
      return best;
    }
    function targetPoint(x, y, lookahead) {
      const i = nearestIndex(x, y);
      const goal = s[i] + lookahead;
      let j = i; // premier j tel que s[j] >= goal (np.searchsorted, côté gauche)
      while (j < n && s[j] < goal) j++;
      j = Math.min(j, n - 1);
      return [px[j], py[j]];
    }
    function crossTrackError(x, y) {
      const i = Math.min(nearestIndex(x, y), n - 2);
      const tx = px[i + 1] - px[i];
      const ty = py[i + 1] - py[i];
      const ox = x - px[i];
      const oy = y - py[i];
      return (tx * oy - ty * ox) / Math.hypot(tx, ty);
    }
    function leftNormal(x, y) {
      const i = Math.min(nearestIndex(x, y), n - 2);
      const tx = px[i + 1] - px[i];
      const ty = py[i + 1] - py[i];
      const norm = Math.hypot(tx, ty);
      return [-ty / norm, tx / norm];
    }
    return {
      px,
      py,
      n,
      nearestIndex,
      targetPoint,
      crossTrackError,
      leftNormal,
      initialHeading: () => Math.atan2(py[1] - py[0], px[1] - px[0]),
      isFinished: (x, y) => nearestIndex(x, y) >= n - 2,
    };
  }

  // ------------------------------------------------------------ commande (controller.py)
  function wrapAngle(a) {
    const m = 2 * Math.PI;
    let r = (a + Math.PI) % m; // même résultat que l'opérateur % de Python
    if (r < 0) r += m;
    return r - Math.PI;
  }

  function purePursuit(x, y, theta, v, route, cfg) {
    const lookahead = cfg.lookahead_gain * v + cfg.lookahead_min;
    const [tx, ty] = route.targetPoint(x, y, lookahead);
    const alpha = wrapAngle(Math.atan2(ty - y, tx - x) - theta);
    const steer = Math.atan2(2 * cfg.wheelbase * Math.sin(alpha), lookahead);
    return Math.min(Math.max(steer, -cfg.max_steer), cfg.max_steer);
  }

  // ------------------------------------------------------------ attaque (attacks.py)
  function attackOffset(cfg, t) {
    if (cfg.attack_type === "none" || t < cfg.attack_start) return 0;
    const since = t - cfg.attack_start;
    if (cfg.attack_type === "jump") return cfg.jump_size;
    if (cfg.attack_type === "ramp") return cfg.ramp_rate * since;
    if (cfg.attack_type === "staircase") return cfg.step_size * (Math.floor(since / cfg.step_interval) + 1);
    throw new Error("type d'attaque inconnu : " + cfg.attack_type);
  }

  // ------------------------------------------------------------ petites matrices 4x4
  const mat = {
    mul(A, B) {
      const r = A.length;
      const c = B[0].length;
      const k = B.length;
      const out = [];
      for (let i = 0; i < r; i++) {
        const row = new Array(c).fill(0);
        for (let j = 0; j < c; j++) {
          let acc = 0;
          for (let l = 0; l < k; l++) acc += A[i][l] * B[l][j];
          row[j] = acc;
        }
        out.push(row);
      }
      return out;
    },
    T(A) {
      return A[0].map((_, j) => A.map((row) => row[j]));
    },
    add(A, B) {
      return A.map((row, i) => row.map((v, j) => v + B[i][j]));
    },
    diag(d) {
      return d.map((v, i) => d.map((_, j) => (i === j ? v : 0)));
    },
    sym(A) {
      return A.map((row, i) => row.map((v, j) => (v + A[j][i]) / 2));
    },
  };

  // ------------------------------------------------------------ filtre de Kalman (ekf.py)
  function makeEKF(x0, cfg) {
    const rStd = cfg.ekf_gnss_std != null ? cfg.ekf_gnss_std : cfg.gnss_std;
    const ekf = {
      x: x0.slice(),
      P: mat.diag([rStd ** 2, rStd ** 2, 0.05 ** 2, 0.1 ** 2]),
      Q: mat.diag([cfg.q_pos ** 2, cfg.q_pos ** 2, cfg.q_theta ** 2, cfg.q_speed ** 2]),
      R: rStd ** 2,
      Rv: cfg.speed_std ** 2,
    };
    const dt = cfg.dt;

    ekf.predict = function (yawRate) {
      const [x, y, th, v] = ekf.x;
      ekf.x = [x + v * Math.cos(th) * dt, y + v * Math.sin(th) * dt, th + yawRate * dt, v];
      const F = [
        [1, 0, -v * dt * Math.sin(th), dt * Math.cos(th)],
        [0, 1, v * dt * Math.cos(th), dt * Math.sin(th)],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
      ];
      ekf.P = mat.add(mat.mul(mat.mul(F, ekf.P), mat.T(F)), ekf.Q);
    };

    ekf.updateGnss = function (zx, zy) {
      const P = ekf.P;
      const nu = [zx - ekf.x[0], zy - ekf.x[1]]; // innovation (la « surprise »)
      const S = [
        [P[0][0] + ekf.R, P[0][1]],
        [P[1][0], P[1][1] + ekf.R],
      ];
      const det = S[0][0] * S[1][1] - S[0][1] * S[1][0];
      const Si = [
        [S[1][1] / det, -S[0][1] / det],
        [-S[1][0] / det, S[0][0] / det],
      ];
      // K = P H^T S^-1 ; H sélectionne x et y, donc P H^T = les deux premières colonnes de P
      const K = P.map((row) => [row[0] * Si[0][0] + row[1] * Si[1][0], row[0] * Si[0][1] + row[1] * Si[1][1]]);
      ekf.x = ekf.x.map((v, i) => v + K[i][0] * nu[0] + K[i][1] * nu[1]);
      const IKH = [0, 1, 2, 3].map((i) => [0, 1, 2, 3].map((j) => (i === j ? 1 : 0) - (j < 2 ? K[i][j] : 0)));
      ekf.P = mat.sym(mat.mul(IKH, P));
      const sx = Si[0][0] * nu[0] + Si[0][1] * nu[1];
      const sy = Si[1][0] * nu[0] + Si[1][1] * nu[1];
      return { nu, S, nis: nu[0] * sx + nu[1] * sy };
    };

    ekf.updateSpeed = function (vMeas) {
      const P = ekf.P;
      const nu = vMeas - ekf.x[3];
      const S = P[3][3] + ekf.Rv;
      const K = P.map((row) => row[3] / S);
      ekf.x = ekf.x.map((v, i) => v + K[i] * nu);
      ekf.P = mat.sym(P.map((row, i) => row.map((v, j) => v - K[i] * P[3][j])));
    };
    return ekf;
  }

  // ------------------------------------------------------------ boucle (simulation.py)
  /**
   * Simule un trajet complet. `normal` (optionnel) remplace le générateur de bruit :
   * une fonction qui rend un tirage N(0, 1) à chaque appel.
   */
  function runSimulation(cfg, normal) {
    normal = normal || makeRng(cfg.seed);
    const route = makeSineRoute(cfg);
    let st = { x: route.px[0], y: route.py[0], theta: route.initialHeading(), v: cfg.speed };
    const ekf = makeEKF([st.x, st.y, st.theta, st.v], cfg);
    const keys = ["t", "x", "y", "theta", "cte", "est_cte", "gnss_x", "gnss_y", "est_x", "est_y", "nu_x", "nu_y", "S_xx", "S_yy", "nis", "attack_offset", "label"];
    const log = {};
    keys.forEach((k) => (log[k] = []));
    const nSteps = Math.trunc(cfg.max_duration / cfg.dt);

    for (let k = 0; k < nSteps; k++) {
      // 1. le contrôleur choisit l'angle de braquage
      const c = cfg.control_from_estimate ? { x: ekf.x[0], y: ekf.x[1], theta: ekf.x[2], v: ekf.x[3] } : st;
      const steer = purePursuit(c.x, c.y, c.theta, c.v, route, cfg);

      // 2. la voiture avance (état VRAI)
      st = {
        x: st.x + st.v * Math.cos(st.theta) * cfg.dt,
        y: st.y + st.v * Math.sin(st.theta) * cfg.dt,
        theta: st.theta + (st.v / cfg.wheelbase) * Math.tan(steer) * cfg.dt,
        v: st.v,
      };

      // 3. les capteurs lisent l'état vrai, avec du bruit (même ordre de tirage qu'en Python)
      const trueYawRate = (st.v / cfg.wheelbase) * Math.tan(steer);
      let gx = st.x + cfg.gnss_std * normal();
      let gy = st.y + cfg.gnss_std * normal();
      const speed = st.v + cfg.speed_std * normal();
      const yawRate = trueYawRate + cfg.yaw_rate_std * normal();

      // 4. l'attaquant décale la mesure GPS, perpendiculairement à la route
      const t = k * cfg.dt;
      const offset = attackOffset(cfg, t);
      const [nx, ny] = route.leftNormal(st.x, st.y);
      gx += offset * nx;
      gy += offset * ny;

      // 5. filtre de Kalman : prédiction, puis correction par le GPS et l'odomètre
      ekf.predict(yawRate);
      const { nu, S, nis } = ekf.updateGnss(gx, gy);
      ekf.updateSpeed(speed);

      // 6. journal
      log.t.push(t);
      log.x.push(st.x);
      log.y.push(st.y);
      log.theta.push(st.theta);
      log.cte.push(route.crossTrackError(st.x, st.y));
      log.est_cte.push(route.crossTrackError(ekf.x[0], ekf.x[1])); // écart que la voiture CROIT avoir
      log.gnss_x.push(gx);
      log.gnss_y.push(gy);
      log.est_x.push(ekf.x[0]);
      log.est_y.push(ekf.x[1]);
      log.nu_x.push(nu[0]);
      log.nu_y.push(nu[1]);
      log.S_xx.push(S[0][0]);
      log.S_yy.push(S[1][1]);
      log.nis.push(nis);
      log.attack_offset.push(offset);
      log.label.push(cfg.attack_type !== "none" && t >= cfg.attack_start ? 1 : 0);

      if (route.isFinished(st.x, st.y)) break;
    }
    log.route = { x: route.px, y: route.py };
    return log;
  }

  // ------------------------------------------------------------ détecteurs
  /** D2 : CUSUM bilatéral sur les résidus normalisés (detectors.py). */
  function cusumScore(out, kappa) {
    const gp = [0, 0];
    const gn = [0, 0];
    return out.nu_x.map((_, i) => {
      const r = [out.nu_x[i] / Math.sqrt(out.S_xx[i]), out.nu_y[i] / Math.sqrt(out.S_yy[i])];
      for (let a = 0; a < 2; a++) {
        gp[a] = Math.max(0, gp[a] + r[a] - kappa);
        gn[a] = Math.max(0, gn[a] - r[a] - kappa);
      }
      return Math.max(gp[0], gp[1], gn[0], gn[1]);
    });
  }

  /** D4 : le LSTM lit, pas à pas, les résidus de Kalman normalisés (models.py). */
  function lstmScore(out, model) {
    const L = model.lstm;
    const H = L.hidden;
    let h = new Array(H).fill(0);
    let c = new Array(H).fill(0);
    const sig = (z) => 1 / (1 + Math.exp(-z));
    const logits = [];
    for (let i = 0; i < out.nis.length; i++) {
      const raw = [out.nu_x[i] / Math.sqrt(out.S_xx[i]), out.nu_y[i] / Math.sqrt(out.S_yy[i]), out.nis[i]];
      const x = raw.map((v, j) => (v - model.norm_mean[j]) / model.norm_std[j]);
      const g = new Array(4 * H);
      for (let r = 0; r < 4 * H; r++) {
        let acc = L.b_ih[r] + L.b_hh[r];
        const wi = L.w_ih[r];
        for (let j = 0; j < 3; j++) acc += wi[j] * x[j];
        const wh = L.w_hh[r];
        for (let j = 0; j < H; j++) acc += wh[j] * h[j];
        g[r] = acc;
      }
      const hNew = new Array(H);
      for (let j = 0; j < H; j++) {
        const ig = sig(g[j]); // porte d'entrée
        const fg = sig(g[H + j]); // porte d'oubli
        const gg = Math.tanh(g[2 * H + j]); // candidat
        const og = sig(g[3 * H + j]); // porte de sortie
        c[j] = fg * c[j] + ig * gg;
        hNew[j] = og * Math.tanh(c[j]);
      }
      h = hNew;
      let logit = L.b_head;
      for (let j = 0; j < H; j++) logit += L.w_head[j] * h[j];
      logits.push(logit);
    }
    return logits;
  }

  /** Règle d'alarme (metrics.py) : k pas consécutifs au-dessus du seuil. */
  function firstAlarm(score, threshold, k, start) {
    let run = 0;
    for (let i = start || 0; i < score.length; i++) {
      run = score[i] > threshold ? run + 1 : 0;
      if (run >= k) return i;
    }
    return null;
  }

  const api = { makeRng, makeSineRoute, wrapAngle, attackOffset, runSimulation, cusumScore, lstmScore, firstAlarm };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.GPSSim = api;
})(typeof window !== "undefined" ? window : this);
