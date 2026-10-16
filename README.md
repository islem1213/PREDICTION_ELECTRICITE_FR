# Prévision de la consommation mensuelle d'électricité en France

Projet complet de prévision à moyen terme (1 à 12 mois) de la consommation France (RTE eCO2mix, 2012-2020). Il s'appuie sur deux références :
- **Barbier (2017)**, thèse PSL / MINES ParisTech : thermosensibilité, signature énergétique, facteurs influents ;
- **Devaine**, mémoire dirigé par Y. Goude (EDF R&D) et G. Stoltz : agrégation séquentielle d'experts intermittents.

## Résultats clés

| | Résultat |
|---|---|
| Correction de la cible | Janvier 2020 de l'export RTE = mois provisoire incomplet. La ligne `0000-00` est le vrai janvier, validé par une source indépendante (écart 0,04 %) |
| Thermosensibilité | Seuil de chauffage 14,5 °C, gradient ≈ 2,5 GW/°C (Barbier : 2,4), inertie thermique α = 0,6 |
| Meilleur expert (météo réalisée) | GAM journalier agrégé : **MAPE 0,71 %** contre 4,67 % pour le naïf saisonnier (backtest 50 mois) |
| Agrégation EWA en ligne | **MAPE 0,66 %**, au niveau du meilleur expert ou au-dessus, sans le connaître à l'avance |
| Prévision ex ante (météo normale) | MAPE ≈ 3,2-3,6 % quel que soit l'horizon : ≈ 97 % de l'erreur vient de l'aléa climatique |
| Intervalles à 90 % | Couverture vérifiée hors échantillon : 88 % |
| Confinement mars 2020 | −14 % par rapport au contrefactuel, ≈ 5,4 TWh non consommés en 4 semaines |

## Structure

```
projet/
├── data/
│   ├── raw/consommation.xls              export RTE eCO2mix mensuel (texte tabulé Latin-1)
│   ├── external/edf_journalier_*.csv     conso + température journalières (challenge du cours de Y. Goude)
│   └── processed/mensuel.csv             table mensuelle enrichie (créée par le notebook 01)
├── src/
│   ├── data.py          chargement, correction de la cible, DJU, calendrier
│   ├── experts.py       17 experts (naïf, ETS, SARIMA, régressions DJU, GAM, boosting, RF, GAM journaliers…)
│   ├── evaluation.py    backtest à origine glissante, normales climatiques, métriques, Diebold-Mariano
│   ├── aggregation.py   EWA, EG, Fixed-Share, Ridge, ML-Poly (cadre intermittent), calibration en ligne, oracles
│   └── pipeline.py      agrégation journalière à poids mensuels figés
├── notebooks/
│   ├── 01_donnees_thermosensibilite.ipynb
│   ├── 02_experts_backtest.ipynb         (≈ 3 min : lance le backtest)
│   ├── 03_agregation_experts.ipynb
│   └── 04_prevision_scenarios_covid.ipynb
└── outputs/
    ├── figures/   graphiques
    ├── tables/    backtest, scores, poids, prévision 2020-2021
    └── html/      notebooks exportés en HTML (lisibles sans Python)
```

## Exécution

```bash
pip install pandas numpy scipy statsmodels pygam lightgbm scikit-learn holidays matplotlib seaborn
cd notebooks
# exécuter les notebooks dans l'ordre 01 -> 04
```

## Démarche

1. **Données** : audit, correction de la cible, ajout de la température (source journalière), estimation de la signature énergétique **sur 2012-2015 uniquement** (aucune fuite vers la période de test).
2. **Experts** : 17 modèles de familles différentes, ré-estimés à chaque origine (origine glissante, 50 origines × 12 horizons), évalués dans deux régimes : météo **réalisée** (qualité du modèle) et météo **normale** (situation opérationnelle). Tests de Diebold-Mariano et diagnostics des résidus.
3. **Agrégation** : algorithmes de Devaine en cadre intermittent, calibration en ligne sur une grille, comparaison aux oracles (ME, MCC, MCL). L'agrégation au pas journalier, avec poids figés sur le mois, dépasse le meilleur expert.
4. **Prévision finale** : 12 mois ex ante, 8 scénarios climatiques historiques, intervalles empiriques par saison à couverture vérifiée, puis contrefactuel du confinement de mars 2020.

## Données externes

Consommation et température journalières France, 01/01/2012 → 15/04/2020 (températures jusqu'au 15/01/2021) : jeu `Data0` / `Data1` du challenge de prévision du cours de Yannig Goude, récupéré dans le dépôt public `github.com/AngelReyero/Predictive-models-`. Concordance avec la base RTE vérifiée (ratio constant de 1,006 sur 97 mois).
