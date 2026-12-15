# Leurrage GPS d'un véhicule autonome : filtre de Kalman + Deep Learning

Projet de module Cybersécurité, sujet 28 (fiabilité de la navigation autonome).
Un attaquant falsifie la position GPS d'une voiture autonome pour la dévier de son
itinéraire ; un filtre de Kalman étendu fusionne les capteurs et trois détecteurs
(NIS, CUSUM, LSTM sur les résidus de Kalman) tentent de repérer l'attaque.

## Interface web (à ouvrir en premier)

Ouvrir **`index.html`** (à la racine) dans un navigateur. Aucun serveur, aucune
installation : la simulation tourne entièrement dans la page (portage JavaScript du
code Python, avec les poids du LSTM entraîné). Trois onglets :

- **Simulateur** : choisir l'attaque, lancer, rejouer, voir les alarmes des détecteurs ;
- **Comment ça marche** : problématique, objectifs, architecture, conception, cas
  d'utilisation, organigramme, algorithmes, vue de test ;
- **Résultats** : tableaux finaux, figures et limites.

Fichiers : `index.html`, `web/` (`sim.js` = simulation, `charts.js` = graphiques,
`app.js` = interface, `model.js` = poids et seuils générés, `img/` = figures).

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

`data/` et `results/` ne sont pas versionnés ; l'interface web n'en a pas besoin.
