# Leurrage GPS d'un véhicule autonome : filtre de Kalman + Deep Learning

Projet de module Cybersécurité, sujet 28 (fiabilité de la navigation autonome).
Un attaquant falsifie la position GPS d'une voiture autonome pour la dévier de son
itinéraire ; un filtre de Kalman étendu fusionne les capteurs et trois détecteurs
(NIS, CUSUM, LSTM sur les résidus de Kalman) tentent de repérer l'attaque.

## Site web (à ouvrir en premier)

Ouvrir **`index.html`** (à la racine) dans un navigateur. Aucun serveur, aucune
installation : le site fonctionne en local (double-clic) comme sur GitHub Pages. Cinq pages :

- **Accueil** (`index.html`) : le projet en bref, ses fonctionnalités et les résultats clés ;
- **Simulateur** (`simulation.html`) : régler l'attaque **pas à pas** (1. type d'attaque,
  2. paramètres, 3. voiture et bruit, 4. lancer) ou en **mode rapide**, puis lancer, rejouer et voir
  les alarmes des détecteurs. En **lecture guidée**, la lecture s'arrête à chaque événement
  (début de l'attaque, sortie de voie, alarme) avec une explication. La simulation tourne
  entièrement dans la page (portage JavaScript du code Python, avec les poids du LSTM entraîné).
  Les réglages peuvent être passés dans l'adresse, par exemple
  `simulation.html?attack=staircase&stepsize=1&stepint=3&seed=1` (paramètres : `attack` =
  `none|jump|ramp|staircase`, `start`, `jump`, `ramp`, `stepsize`, `stepint`, `seed`,
  `fromest=0|1`, `guided=0|1`, `speed`, `mode=quick`) ;
- **Vidéos** (`videos.html`) : six cas filmés dans le simulateur (sans attaque, saut, rampe,
  escalier, rampe très lente, voiture guidée par sa vraie position), chacun avec un lien qui le
  rejoue dans le simulateur ;
- **Article** (`article.html`) : l'article de synthèse (en anglais), avec le PDF à télécharger ;
- **Guide** (`guide.html`) : problématique, objectifs, architecture, conception, cas
  d'utilisation, organigramme, algorithmes et vue de test (résultats, limites), et comment
  reproduire les résultats.

Fichiers : `web/style.css` (mise en forme commune), `web/site.js` (sommaire), `web/sim.js`
(simulation), `web/charts.js` (graphiques), `web/app.js` (interface du simulateur),
`web/model.js` (poids et seuils générés), `web/img/` (figures), `web/article/` (PDF et figures
de l'article, générés), `web/fonts/` (police de l'article).

Les vidéos (`web/videos/*.mp4` et leurs affiches `*.jpg`) sont enregistrées à partir du
simulateur lui-même, image par image :

```bash
node web/videos/record.js            # les six vidéos (≈ 3 min)
node web/videos/record.js saut rampe # seulement celles-ci
```

Besoins : Node, Playwright avec Chromium (`npm i playwright && npx playwright install chromium`)
et ffmpeg avec l'encodeur libx264. Le script écrit aussi `web/videos/summary.json` (délais de
détection de chaque vidéo) ; si le modèle ou les seuils changent, reporter ces délais dans
`videos.html`.

**GitHub Pages** : Settings → Pages → *Deploy from a branch*, branche voulue, dossier `/ (root)`.
Le fichier `.nojekyll` désactive le traitement Jekyll, inutile ici.

## Article

Sources LaTeX (XeLaTeX) dans `article/`. Après une modification de l'article :

```bash
uv run python article/build_web.py   # recompile le PDF, les figures et article.html
```

Il faut `xelatex`, `bibtex`, `pdftocairo` (poppler-utils) et `pandoc` 3, ainsi que les polices
Inter, DejaVu Sans Mono et Latin Modern Math (Lora est fournie dans `article/fonts/`). Le script
ne réécrit dans `article.html` que ce qui se trouve entre les marqueurs `<!-- ARTICLE:... -->`.

## Code Python

```
src/gps_spoofing/   simulation, EKF, attaques, détecteurs, LSTM, métriques
scripts/stepN_*.py  les étapes du projet, dans l'ordre
```

Installation et reproduction (avec [uv](https://docs.astral.sh/uv/)) :

```bash
uv sync
uv run python scripts/step6_make_dataset.py        # 450 trajets -> data/dataset.pkl
uv run python scripts/step8_multiseed_experiment.py # D4 sur 10 graines
uv run python scripts/step9_d3_vs_d4.py             # D3 (données brutes) vs D4
uv run python scripts/step10_scarcity.py            # hypothèse A avec peu de données
uv run python scripts/step11_final_results.py       # modèle final, seuils, tableaux
uv run python scripts/step12_export_web.py          # met à jour web/model.js et web/img/
```

Interface Streamlit d'origine (optionnelle) : `uv run streamlit run src/gps_spoofing/app.py`.

`data/` (jeu de données, modèles) n'est pas versionné. Les résultats finaux (`results/*.json`, `final_table.md`,
figures) le sont, pour garder la trace exacte des chiffres affichés ; le site n'a besoin d'aucun des deux.
