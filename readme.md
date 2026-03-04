## Contexte expérimental

- `d` = distance entre le routeur et le tableau blanc.
- `x_y` = position de l'objet IoT sur la grille de cellules du tableau blanc.
- Le routeur est orienté pour limiter les obstacles entre routeur et tableau (orientation de référence), avec variantes d'orientation dans `circulaire` (`front`, `back`, `left`, `right`).

### Salle D005

- Dimensions du tableau blanc : 2.35 m (largeur) x 1.15 m (hauteur).
- Grille de cellules : hauteur de grille = 1 m (du haut de la première ligne au bas de la dernière ligne).
- Taille d'une cellule : 30 cm de haut x 25 cm de large.

### Salle E101

- Configuration différente de D005.
- Tableau blanc : 3.95 m de large, 1.18 m de haut.
- Hauteur sol -> table : 75.5 cm.
- Hauteur sol -> haut du tableau : 2.20 m.

## Résultats de généralisation

### Mode recommandé (actuel)

- Le mode `aggregate=mean_std` est actuellement le meilleur mode observé dans les tests de tuning.
- Ce mode agrège chaque fichier CSV en statistiques (`mean`, `std`, `min`, `max`, `sample_count`) avant apprentissage.
- Effet constaté : baisse de l'erreur inter-salles en distance et en cellule.

### Avant vs Après `mean_std`

| Métrique | Avant (`aggregate=none`) | Après (`aggregate=mean_std`) | Évolution |
|---|---:|---:|---:|
| Distance inter-salles MAE (m) | 0.8846 | 0.6585 | -0.2261 |
| Distance intra-salle MAE (m) | 0.6957 | 0.6517 | -0.0440 |
| Cellule inter-salles MAE position (m) | 1.1454 | 0.9714 | -0.1740 |
| Score global (plus bas = mieux) | 0.9890 | 0.7836 | -0.2054 |

Intra-salle (généraliser dans la même salle) :
- MAE moyen = 0.6517 m
- within_1m = 69.44%

Inter-salles (généraliser vers salle jamais vue) :
- MAE moyen = 0.6585 m
- within_1m = 66.67%

## Que veulent dire ces métriques ?

### Pourquoi il n'y a pas "accuracy" partout ?

- La distance est traitée en **régression** (valeur continue en mètres), donc on utilise surtout `MAE`, `RMSE`, `R2` et `within_1m`.
- La métrique `accuracy` est normalement associée à la **classification** (classes discrètes).
- Pour la cellule, l'équivalent de l'accuracy existe déjà :
  - `exact_cell_accuracy_percent` = pourcentage de cellules (`x_y`) exactement bien prédites.
- Pour la distance, on utilise une accuracy "à tolérance" :
  - `within_1m` = % de prédictions à ±1 m de la vérité.
  - Option recommandée à ajouter dans les futurs runs : `within_0.5m` pour une mesure plus stricte.

### MAE (Mean Absolute Error)
Le MAE est l'erreur moyenne en mètres entre la distance prédite et la distance réelle.

Formule :  
MAE = moyenne(|distance_predite - distance_reelle|)

Exemple :
- vrai = 3.0 m, prédit = 2.4 m -> erreur = 0.6 m
- vrai = 5.0 m, prédit = 4.2 m -> erreur = 0.8 m
- MAE moyen ici ≈ 0.65 m à 0.66 m selon le scénario courant

Interprétation :
- plus le MAE est petit, mieux c'est
- MAE = 0 voudrait dire des prédictions parfaites

### within_1m
`within_1m` est le pourcentage de prédictions dont l'erreur absolue est <= 1 m.

Formule :  
within_1m = (nombre de prédictions avec erreur <= 1 m) / (nombre total) * 100

Interprétation :
- `within_1m = 69.44%` signifie qu'environ 69 prédictions sur 100 tombent à moins de 1 m de la vraie distance (intra-salle)
- plus ce pourcentage est grand, mieux c'est

## Lecture rapide de nos résultats

- Intra-salle : erreur moyenne d'environ 0.65 m, et ~69% des prédictions dans une marge de 1 m.
- Inter-salles : erreur moyenne d'environ 0.66 m, et ~67% des prédictions dans une marge de 1 m.

## Gestion des warnings

- Les warnings non bloquants Khiops les plus fréquents sont filtrés dans les scripts :
  - `Sample datasets location does not exist`
  - `Khiops ended correctly but there were minor issues`
  - `There are no informative variables` (cas limite)
- Si ce dernier warning apparait souvent, cela indique surtout un problème de qualité/variété des features, pas un bug d'exécution.

## Dernières mises à jour

- `train_khiops_wifi.py` : mode `aggregate=mean_std` ajouté et activé par défaut.
- `train_khiops_cellule.py` : mode `aggregate=mean_std` ajouté et activé par défaut.
- `tune_khiops.py` : tuning enrichi (distance + cellule), meilleur setup actuel:
  - `n_features=100`
  - `n_trees=0`
  - `n_selected_features=0`
  - `n_evaluated_features=0`
  - `auto_sort=True`
  - `aggregate=mean_std`
  - `feature_set=basic`
- `tune_khiops_augmentation.py` : script séparé pour tester la data augmentation (jitter gaussien).
  - Résultat actuel: le baseline `none:0:0.0` reste meilleur que les variantes jitter testées.

## Résultats cellule (dernier run)

- Split: `group_room` (test sur `E101`)
- `exact_cell_accuracy_percent`: 1.39%
- `within_1_cell_percent`: 6.94%
- `mae_cell_euclid`: 4.1188 cellules
- `mae_position_m`: 1.1989 m

## Visualisations

Les graphes sont générés par `plot_results.py` dans `outputs/plots/`.

Distance / généralisation :
- `outputs/plots/generalization_mae_m.png`
- `outputs/plots/generalization_rmse_m.png`
- `outputs/plots/generalization_within_1m_percent.png`

Cellule / position :
- `outputs/plots/cell_error_hist_meters.png`
- `outputs/plots/cell_x_pred_vs_true.png`
- `outputs/plots/cell_y_pred_vs_true.png`
- `outputs/plots/cell_error_heatmap_true_grid.png`

Comparatif de préparation des données :
- `outputs/plots/before_after_meanstd.png`

## Conclusion

- Le meilleur levier observé est la **préparation des données** avec `aggregate=mean_std`.
- Ce mode améliore nettement la robustesse en généralisation, surtout en inter-salles (distance et cellule).
- Les hyperparamètres Khiops testés autour de ce mode ont eu un impact limité par rapport au gain apporté par l'agrégation.
- La data augmentation par jitter gaussien testée (`tune_khiops_augmentation.py`) n'a pas amélioré les résultats sur ce dataset ; le baseline sans augmentation reste meilleur.
- La prédiction de distance devient exploitable (MAE ~0.66 m), tandis que la prédiction exacte de cellule reste difficile en inter-salles et doit encore être améliorée (plus de données variées, équilibrage spatial, stratégies d'augmentation ciblées).

## Citation

Si vous utilisez ce projet dans un rapport/mémoire/publication, vous pouvez citer le dépôt avec ce format (à adapter):

```text
Avenel, T., & Pilet, B. (2026). Estimation de distance et localisation cellule par RSSI avec Khiops (version locale). Dépôt Git.
```

Pour citer Khiops lui-même, utiliser les références officielles du projet:
- Site officiel: https://khiops.org/
- Documentation Python API: https://khiops.org/api-docs/python-api/

## Comparatif avec vs sans `circulaire`

Runs effectués :
- Avec `circulaire` : `outputs/compare_circulaire/wifi_with/*` et `outputs/compare_circulaire/cell_with/*`
- Sans `circulaire` : `outputs/compare_circulaire/wifi_without/*` et `outputs/compare_circulaire/cell_without/*`

### Distance (benchmark intra/inter-salles)

| Métrique (moyenne) | Avec circulaire | Sans circulaire | Lecture |
|---|---:|---:|---|
| Intra-salle MAE (m) | 0.6517 | 1.0000 | Amélioration nette avec circulaire |
| Inter-salles MAE (m) | 0.6585 | 1.0069 | Amélioration nette avec circulaire |
| Intra-salle within_1m (%) | 69.44 | 50.00 | Gain clair |
| Inter-salles within_1m (%) | 66.67 | 50.00 | Gain clair |

### Cellule (`group_room`, test sur `E101`)

| Métrique | Avec circulaire | Sans circulaire |
|---|---:|---:|
| exact_cell_accuracy_percent | 1.39 | 1.39 |
| within_1_cell_percent | 6.94 | 6.94 |
| mae_position_m | 1.1989 | 1.1989 |

Interprétation:
- En **distance**, `circulaire` aide clairement.
- En **cellule**, les résultats sont identiques dans ce protocole, car en `group_room` avec test sur `E101`, le modèle est entraîné sur `D005` uniquement; les données `circulaire` de `E101` restent dans le test (jamais vues en train), donc pas de bénéfice d'apprentissage.
- Pour mesurer l'effet de `circulaire` sur la cellule, utiliser un protocole où `E101` contribue aussi à l'entraînement (ex: split `random` ou inter-salles en testant `D005`).

### Cellule (`random`, E101 + D005 en train/test)

| Métrique | Avec circulaire | Sans circulaire |
|---|---:|---:|
| exact_cell_accuracy_percent | 0.00 | 4.65 |
| within_1_cell_percent | 7.00 | 11.63 |
| mae_cell_euclid | 4.0129 | 3.7874 |
| mae_position_m | 1.1751 | 1.1140 |

Lecture:
- Sur ce split random précis, le mode **sans circulaire** est meilleur pour la prédiction cellule.
- Attention à la comparaison directe: `avec circulaire` utilise plus d'échantillons (`rows_total=500`) que `sans circulaire` (`rows_total=212`), donc la difficulté n'est pas strictement identique.
- Conclusion pratique: l'impact de `circulaire` sur la cellule n'est pas encore stabilisé; il faut confirmer par des runs répétés (plusieurs seeds) et/ou par un protocole équilibré.

### Cellule (`random`) - validation multi-seeds (10 seeds)

Source: `outputs/compare_circulaire/multiseed/multiseed_summary.txt`

| Métrique | Avec circulaire (mean ± std) | Sans circulaire (mean ± std) | Delta (avec - sans) |
|---|---:|---:|---:|
| exact_cell_accuracy_percent | 2.30 ± 1.16 | 3.72 ± 2.73 | -1.42 |
| within_1_cell_percent | 8.20 ± 2.25 | 11.40 ± 4.83 | -3.20 |
| mae_cell_euclid | 3.830 ± 0.188 | 3.492 ± 0.300 | +0.338 |
| mae_position_m | 1.122 ± 0.057 | 1.020 ± 0.089 | +0.102 |

Interprétation consolidée:
- Sur ce protocole multi-seeds, **sans circulaire reste meilleur pour la prédiction cellule**.
- Cela ne remet pas en cause le gain de `circulaire` sur la **distance**, mais indique que les données circulaires actuelles ajoutent une variabilité qui n'aide pas encore la localisation cellule dans ce setup.
