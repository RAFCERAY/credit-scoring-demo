# Scoring Crédit

Premier projet de modélisation prédictive de Rafika Cervera. Cette application de portfolio compare une régression logistique et une forêt aléatoire.

## Résultats de l’étude

L’étude initiale a porté sur un jeu de données fictif de 468 observations et 315 identifiants distincts. Le protocole révisé réserve 95 observations au test et groupe les données par identifiant avant leur séparation. Les deux modèles atteignent 78,9 % d’exactitude sur ce test. L’AUC ROC est de 0,855 pour la régression logistique et de 0,854 pour la forêt aléatoire. Le fichier `study_summary.json` contient uniquement des résultats agrégés.

La méthode de calcul des deux scores du jeu d’étude reste à documenter. Les résultats décrivent une étude pédagogique et son protocole.

## Démonstration sur des profils fictifs

`synthetic_demo.py` génère 800 nouveaux profils indépendamment du jeu d’étude initial, à partir de plages et de catégories définies pour la démonstration, avec une graine fixe. Une règle de simulation combine ces variables et un terme aléatoire pour attribuer les classes « Profil A » et « Profil B ». L’application entraîne et compare les deux modèles à partir de ces profils générés. Les scores et probabilités de la démonstration s’interprètent dans le cadre de ce scénario fictif.

## Lancer l’application

Environnement testé avec Python 3.12.16.

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```
