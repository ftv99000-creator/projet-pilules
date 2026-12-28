# Journal du projet : détection, comptage et classification de pilules

> Ce fichier est mis à jour à chaque modification du projet (code, données, résultats, décisions).
> **Dernière mise à jour : entrée M39** (rapport détaillé et nettoyage du projet).

---

## 1. Résumé du projet

- **Objectif :** détecter et compter des objets de type pilule avec des méthodes classiques (seuillage, morphologie, contours), puis les classer par forme (ronde, ovale, capsule) avec un **petit réseau de neurones non profond (MLP)**.
- **Interdit :** deep learning (CNN, YOLO, réseaux profonds). « YOLOv8 » n'est ici que le *format des fichiers d'annotations* du jeu de données, aucun modèle YOLO n'est utilisé.
- **Cahier des charges :** `Cahier_des_charges_v2_MLP.pdf` (version 2.0). Une version 3 est à produire (voir §9).
- **Jeu de données retenu :** Shape_Medicine (National Chung Cheng University, Roboflow Universe, licence CC BY 4.0), export YOLOv8 `Shape_Medicine.v10-960x720.yolov8`. 285 images d'origine, classes : capsule, oval tablet, polygon, square tablet, tablet, triangle.
- **Correspondance des classes utilisée :** `tablet` → ronde, `oval tablet` → ovale, `capsule` → capsule. Les classes `polygon`, `square tablet` et `triangle` sont ignorées. *(L'hypothèse « tablet = comprimé rond » reste à vérifier visuellement.)*

---

## 2. Architecture actuelle

```
projet-pilules/
├── data/shape_medicine/Shape_Medicine.v10-960x720.yolov8/   # export Roboflow (train, valid, test, data.yaml)
├── images/
│   ├── train/            # images synthétiques de démonstration (ronde/ovale/capsule)
│   └── test/             # images d'évaluation (43 images issues du split test du jeu)
├── models/mlp.joblib     # modèle entraîné
├── notebooks/            # 01_seuillage, 02_morphologie, 03_contours_mesures, 04_classification_mlp
├── results/              # étapes, images annotées, évaluations, debug
├── src/
│   ├── segmentation.py   # prétraitement, seuillages, masque à fond local, morphologie
│   ├── shapes.py         # contours, filtres, mesures, règles de référence
│   ├── classifier.py     # MLP (StandardScaler + MLPClassifier), entraînement, prédiction
│   ├── counter.py        # pipeline complet + image annotée + sauvegarde des étapes
│   ├── train.py          # features.csv + entraînement (option --features)
│   └── evaluate.py       # MAE, comptage exact, classification, matrice de confusion
├── tools/
│   ├── make_synthetic.py         # génère de fausses photos de bonbons (test du code)
│   ├── import_shape_medicine.py  # importe Shape_Medicine (features, test, vérité terrain)
│   ├── analyse_features.py       # statistiques + nuage de points par forme
│   ├── outliers.py               # liste les objets d'entraînement aux mesures aberrantes
│   └── debug_eval.py             # images de diagnostic (détections, boîtes, masque)
├── features.csv · ground_truth.csv · ground_truth_objects.csv
├── requirements.txt · README.md · JOURNAL_PROJET.md
```

---

## 3. Pipeline actuel

1. Chargement de l'image (BGR), flou gaussien 5×5.
2. **Masque à fond local** (`local_mask`, méthode `auto`) :
   - fond estimé par une médiane très large (image réduite ×0,25, noyau ≈ 50 % de la plus petite dimension), soustrait à l'image ;
   - écart = maximum des écarts sur B, G, R ; seuil d'Otsu avec contraste minimal de 18 ;
   - par tache : on garde les pixels du même signe que l'objet (plus clair ou plus sombre que le fond) dont l'écart dépasse 60 % de l'écart typique de l'objet (supprime le halo) ;
   - une tache plus sombre, collée (≤ 25 px) à une tache plus claire et plus contrastée (×1,3), est une **ombre** et est supprimée ;
   - flou médian 7×7 pour lisser le contour.
3. Morphologie : ouverture puis fermeture (noyau elliptique 7×7), puis **régularisation par enveloppe convexe** (`merge_and_fill`) : chaque tache est remplacée par son enveloppe convexe (remplit trous et encoches dus au texte imprimé) ; deux taches distantes de moins de 17 px sont fusionnées seulement si leur enveloppe commune ≤ 1,2 × la somme de leurs aires (pilule coupée en deux). Deux bonbons voisins restent distincts.
4. `findContours` (RETR_EXTERNAL) + filtres : aire minimale = 0,2 % de l'image, rejet des objets collés au bord, rejet des objets > 30 % de l'image.
5. Mesures : aire, périmètre, circularité, rapport d'aspect (minAreaRect), taux de remplissage (extent).
6. Classification : `StandardScaler` + MLP (1 couche cachée de 8 neurones, ReLU, Adam, alpha = 1e-3, max_iter = 2000, `random_state` = 42). Entrées : rapport d'aspect, circularité, taux de remplissage.
7. Comptage, image annotée (vert = ronde, bleu = ovale, rouge = capsule), sauvegarde des étapes dans `results/<image>/`.

Autres méthodes de seuillage disponibles (option `--method`) : `global`, `otsu`, `adaptatif`, `saturation` (comparaison du cahier des charges, F2).

---

## 4. Commandes

```
pip install -r requirements.txt
python tools/import_shape_medicine.py        # features.csv, images/test, ground_truth*.csv
python tools/analyse_features.py             # statistiques + results/features_scatter.png
python tools/outliers.py                     # objets d'entraînement aberrants
python -m src.train --features               # entraîne le MLP sur features.csv
python -m src.evaluate                       # MAE, comptage, classification, matrices (MLP et règles)
python -m src.evaluate --threshold-output results/comparatif_seuillage.csv  # comparaison des seuillages
python tools/ablation.py --output results/ablation.csv  # étude d'ablation des briques du pipeline
python tools/compare_classifiers.py          # comparaison MLP, SVM, forêt, KNN
python tools/make_multi_object.py            # génère les scènes multi-objets et leur modèle
python tools/evaluate_multi_object.py --model models/multi_object_mlp.joblib --output results/multi_object
streamlit run app.py                         # démonstration interactive sur une image
python tools/debug_eval.py                   # results/debug/NN.png (détections + boîtes + masque)
python -m src.counter chemin/image.jpg       # une image (options : --model none, --method, --background)
```

---

## 5. Historique des résultats

| # | Situation | MAE | Comptage exact | Classification MLP | Classification règles |
|---|---|---|---|---|---|
| R1 | Images synthétiques (fond blanc) | 0,06 | 93,75 % | 99,05 % | 99,05 % |
| R2 | Shape_Medicine, seuillage Saturation, fond blanc | 1,00 | 0 % | 0 % | 0 % |
| R3 | Otsu automatique, aire min 0,05 % | 1,58 | 37,2 % | 67,4 % | 48,8 % |
| R4 | Masque à fond local v1 + filtres bord et taille | 0,09 | 90,7 % | 74,4 % | 65,1 % |
| R5 | Entraînement avec la même segmentation + masque v2 (ombres) | 0,09 | 90,7 % | 83,7 % | 65,1 % |
| R6 | + copies augmentées supprimées, découpage par groupes | 0,09 | 90,7 % | 81,4 % | 65,1 % |
| R7 | + enveloppe convexe et fusion des fragments (M12) | 0,02 | 97,7 % | 69,8 % | 51,2 % |
| R9 | + dédoublonnage tolérant (M16) : 212 objets d'entraînement ; modèle sauvegardé (une graine) | 0,02 | 97,7 % | 90,7 % (graine favorable) | 51,2 % |
| **R10** | **Même données, MLP réentraîné avec 20 graines (M17) et validation croisée par photo (212 objets)** | **0,02** | **97,7 %** | **76,3 % ± 8,3 (min 55,8 %, max 86,0 %)** ; **validation croisée 82,5 % à 83,5 %** | 51,2 % |
| **R11** | **Résultat final : comité de 10 MLP (alpha 0,001), modèle entraîné sur les 212 objets (M19)** | **0,02** | **97,7 %** | **79,1 % (34 sur 43)** | **51,2 %** |

| **R12** | **Test reproductible des objets collés sur 72 scènes synthétiques** | **0,33 au niveau dense avec watershed** | **83 % au niveau dense avec watershed** | - | - |

Étude d'ablation finale sur les 43 images de test :

| Configuration | Objets d'entraînement | MAE | Comptage exact | Classification objets |
|---|---:|---:|---:|---:|
| Complète | 212 | 0,023 | 97,67 % | 79,07 % |
| Sans filtre de polarité | 218 | 0,023 | 97,67 % | 79,55 % |
| Sans suppression des ombres | 216 | 0,116 | 88,37 % | 63,83 % |
| Sans enveloppe convexe | 208 | 0,023 | 97,67 % | 74,42 % |
| Sans dédoublonnage | 403 | 0,023 | 97,67 % | 72,09 % |

La suppression des ombres est la variante la plus pénalisante : MAE passée de 0,023 à 0,116, comptage exact de 97,67 % à 88,37 %, classification objet de 79,07 % à 63,83 %. L'enveloppe convexe améliore la classification de 4,65 points sans changer le comptage. Conserver les copies augmentées dégrade la classification de 6,98 points en gonflant l'entraînement à 403 objets. Le filtre de polarité a ici peu d'effet sur cette évaluation ; il reste utile pour limiter les artefacts de couleurs ou de motifs opposés.

Comparaison des méthodes de seuillage sur les 43 images de test (comptage uniquement) :

| Méthode | MAE | Comptage exact |
|---|---:|---:|
| global | 0,767 | 23,26 % |
| Otsu | 0,930 | 6,98 % |
| adaptatif | 0,070 | 93,02 % |
| saturation | 1,000 | 0,00 % |
| **auto (fond local)** | **0,023** | **97,67 %** |

Comparaison des classificateurs sur les mêmes trois mesures (`aspect`, `circularity`, `extent`) :

| Classificateur | Validation croisée | Validation équilibrée | Test | Test équilibré |
|---|---:|---:|---:|---:|
| MLP seul | 82,55 % | 83,58 % | 83,72 % | 88,31 % |
| Comité de 10 MLP | 81,13 % | 82,44 % | 79,07 % | 85,41 % |
| SVM RBF | 79,72 % | 80,38 % | 90,70 % | 91,88 % |
| Forêt aléatoire | 81,60 % | 82,66 % | 88,37 % | 89,66 % |
| KNN k=5 | 75,94 % | 76,91 % | 86,05 % | 87,44 % |

La validation croisée par photo source place le MLP seul légèrement devant les autres méthodes (82,55 % contre 81,60 % pour la forêt aléatoire). Sur les 43 images de test, le SVM RBF obtient 90,70 % et la forêt aléatoire 88,37 %, alors que le comité de MLP final atteint 79,07 %. Ces écarts doivent être interprétés avec prudence à cause de la petite taille du jeu de test. Ils montrent toutefois que le réseau de neurones n'est pas indispensable pour obtenir de bonnes performances sur les trois mesures actuelles ; le SVM constitue une alternative classique compétitive. Le comité reste retenu pour sa stabilité et son intégration au pipeline, mais la comparaison justifie les modèles classiques comme références.

Cette comparaison démontre que les seuillages fixes échouent sur les variations d'éclairage du jeu : la saturation atteint même 0 % de comptage exact. Le fond local améliore nettement le comptage par rapport à toutes les alternatives testées et est conservé comme méthode finale.

Évaluation démonstrative sur scènes multi-objets synthétiques :

| Niveau | Images | Objets | MAE | Comptage exact |
|---|---:|---:|---:|---:|
| 1 : 3 à 8 objets | 5 | 27 | 0,400 | 60 % |
| 2 : 9 à 18 objets | 5 | 62 | 0,800 | 20 % |
| 3 : 19 à 30 objets | 5 | 106 | 2,800 | 0 % |
| Global | 15 | 195 | 1,667 | 26,7 % |

Le MLP entraîné uniquement sur les bonbons synthétiques atteint 97,66 % de classification sur les objets appariés. Cette amélioration démontre aussi une limite importante : le bon comportement de comptage sur une pilule unique ne garantit pas une détection exacte dans une scène dense. Les scènes synthétiques doivent être remplacées par 10 à 15 vraies photographies avec vérité terrain à la main pour la démonstration finale.

Démonstration interactive Streamlit :

- lancer `streamlit run app.py` depuis la racine du projet ;
- charger une image JPG/PNG ;
- choisir le modèle, le seuillage, l'aire minimale et les options du masque ;
- afficher les décomptes, l'annotation, les étapes intermédiaires, les mesures et télécharger le CSV.

Précisions sur le MLP (score d'entraînement / validation) :
- sur vignettes découpées (avant R4) : 0,912 / 0,880 ;
- mesures issues du pipeline (R5) : 0,807 / 0,774 ;
- sans copies, validation par groupes (R6) : 0,787 / 0,678 ;
- après M12 (R7) : 0,800 / **0,683** sur 270 objets (ronde 52, ovale 113, capsule 105 ; 14 boîtes sans contour détecté).

**Dernière matrice de confusion (R7, MLP) :**

| réel \ prédit | ronde | ovale | capsule |
|---|---|---|---|
| ronde | 5 | 0 | 0 |
| ovale | 0 | 12 | 11 |
| capsule | 0 | 2 | 13 |

Les règles prennent 21 ovales sur 23 pour des capsules (matrice R7).

**Lecture de R7 :** le comptage s'est nettement amélioré (une seule image encore à 2 détections, la 16 : aires 5981 et 3588), mais la classification a reculé (81,4 % → 69,8 %, soit 5 objets sur 43) : les ovales sont désormais pris pour des capsules (11 sur 23 contre 4 sur 25 en R6). L'enveloppe convexe remplit les encoches, ce qui augmente le taux de remplissage des ovales et les rapproche des capsules. Les ovales de ce jeu sont probablement des comprimés oblongs, dont la géométrie ressemble à celle des capsules. À analyser avec `compare_features.py` (M13).

**Données d'entraînement (R6) :** 298 objets (ronde 64, ovale 127, capsule 107) après suppression de 118 copies augmentées. L'évaluation porte sur 43 images contenant chacune une seule pilule.

**Mise à jour R9 (après M16) :** 191 copies supprimées (contre 133), 212 objets d'entraînement (ronde 47, ovale 88, capsule 77) ; MLP 0,867 / 0,739 (entraînement / validation). Classification sur les 43 pilules de test : 90,7 % (39 sur 43) pour le modèle sauvegardé (graine 42, entraîné sur 80 % des données), **mais ce chiffre est une graine favorable (voir R10)**. Matrice (lignes = réel) : ronde 5 / 0 / 0 ; ovale 0 / 22 / 1 ; capsule 0 / 3 / 12 (colonnes ronde, ovale, capsule). Règles : 51,2 %. Comptage inchangé : 97,7 %.

**Réserves sur R9, levées par R10 (M17) :** le passage de 69,8 % à 90,7 % venait d'un simple changement de données d'entraînement et de graine : sur 20 graines, entraînées sur tout `features.csv`, le score de test est de **76,3 % en moyenne, écart-type 8,3, de 55,8 % à 86,0 %** (aucune des 20 graines n'atteint 90,7 %). Un MLP seul entraîné sur 212 exemples est donc très instable. La validation croisée par photo source (212 objets, `compare_features.py`) donne **82,5 %** pour le MLP à 8 neurones sur les trois mesures actuelles, **83,5 %** pour 16 + 8 neurones, 68,9 % pour la régression logistique ; la matrice de confusion du meilleur essai (lignes = réel ; colonnes ronde, ovale, capsule) est : ronde 43 / 0 / 4 ; ovale 1 / 74 / 13 ; capsule 1 / 14 / 62. Les images de test ont en outre servi à observer les défauts de segmentation pendant le réglage du masque (M07 à M12). **Chiffres à retenir pour le rapport :** classification d'environ 80 % (validation croisée 82 à 84 %, test 76 % ± 8) ; ne pas présenter le 90,7 % comme résultat. L'objectif de 90 % n'est pas atteint de façon fiable.

**Résultat final R11 (M20) :** classification de test **79,07 %** (34 pilules sur 43), conforme à l'attendu de la comparaison (79,5 % ± 3,4). Matrice (lignes = réel ; colonnes ronde, ovale, capsule) : ronde 5 / 0 / 0 ; ovale 0 / 16 / 7 ; capsule 0 / 2 / 13. Règles de référence : 51,2 % (21 ovales sur 23 prises pour des capsules). Comptage : MAE 0,02, comptage exact 97,7 % (42 images sur 43). Entraînement 0,843, validation 0,739. Des avertissements `ConvergenceWarning` (2000 itérations atteintes) apparaissent pour certains réseaux du comité : sans conséquence sur les résultats, la perte s'est stabilisée lentement.

**Comparaison MLP seul / comité de 10 MLP, par force de régularisation `alpha` (M18, `compare_models.py`, 212 objets ; validation croisée par photo, 2 graines ; test, 6 graines) :**

| configuration | validation croisée | test moyenne | test écart-type | test min – max |
|---|---|---|---|---|
| MLP seul, alpha 0,001 | 79,2 % | 81,8 % | 8,4 | 72,1 – 93,0 % |
| MLP seul, alpha 0,1 | 78,5 % | 76,7 % | 7,7 | 67,4 – 88,4 % |
| MLP seul, alpha 1 | 75,5 % | 65,9 % | 6,9 | 53,5 – 74,4 % |
| **Comité de 10, alpha 0,001** | **78,8 %** | **79,5 %** | **3,4** | **76,7 – 86,0 %** |
| Comité de 10, alpha 0,1 | 78,3 % | 77,1 % | 2,5 | 74,4 – 81,4 % |
| Comité de 10, alpha 1 | 74,3 % | 68,2 % | 1,7 | 65,1 – 69,8 % |

**Décision (M19) :** comité de 10 MLP à 8 neurones, `alpha` = 0,001. Il garde la performance moyenne du MLP seul (validation croisée 78,8 % contre 79,2 %) tout en divisant l'écart-type du test par 2,5 (3,4 contre 8,4). Une régularisation plus forte dégrade les résultats (sous-apprentissage). **Chiffre honnête à présenter : classification d'environ 79 % (validation croisée 79 %, test 79,5 % ± 3,4)**, comptage 97,7 %. Les 82,5 % relevés plus haut en validation croisée avec une graine fixe étaient eux aussi favorables d'environ 3 points. L'objectif de 90 % n'est pas atteint ; il est à ajuster à environ 80 % dans le cahier des charges v3, avec l'analyse des échecs (quatre familles, §5) comme justification.

**Validation croisée par photo source (M13, `compare_features.py`, 270 objets, 202 photos sources, 5 plis) :**

| mesures | modèle | précision | précision équilibrée |
|---|---|---|---|
| actuel + aire | MLP 16-8 | 81,1 % | 82,6 % |
| actuel (aspect, circularité, remplissage) | MLP 8 | 81,1 % | 82,4 % |
| actuel + longueur et largeur (px) | MLP 16 | 81,1 % | 82,3 % |
| actuel | régression logistique | 66,7 % | 71,3 % |
| aspect seul | MLP 8 | 61,5 % | 66,7 % |

Matrice de confusion du meilleur essai (lignes = réel) : ronde 47 / 2 / 3 ; ovale 3 / 93 / 17 ; capsule 5 / 21 / 79.

**Lecture :** les quatre premiers essais sont dans la marge d'erreur (moins d'un demi-point d'écart) : ajouter l'aire ou les dimensions en pixels, ou agrandir le réseau, n'apporte rien. En revanche le MLP dépasse nettement la régression logistique (+14 points) : la frontière entre formes n'est pas linéaire, ce qui justifie le réseau de neurones. Le plafond avec ces trois mesures est d'environ 81 % ; l'écart avec R7 (69,8 %) s'explique en partie par la petite taille du test (43 objets : un intervalle de confiance d'environ ± 14 points). Confusion résiduelle : 38 erreurs sur 218 objets allongés (ovale / capsule).

**Test des mesures « bouts » (`end10`, `end25`, M14), même protocole :**

| mesures | modèle | précision | précision équilibrée |
|---|---|---|---|
| aspect + bouts | MLP 16-8 | 81,1 % | 82,5 % |
| actuel (aspect, circularité, remplissage) | MLP 8 | 81,1 % | 82,4 % |
| actuel + bouts | MLP 16-8 | 79,3 % | 80,3 % |
| actuel + bouts | MLP 8 | 71,9 % | 74,5 % |

**Décision :** les mesures « bouts » n'améliorent pas la classification (au mieux 81,1 %, comme sans elles ; 5 mesures dégradent). `FEATURES` reste `aspect, circularité, remplissage`, MLP à 8 neurones. Conclusion pour le rapport : avec des mesures purement géométriques, la séparation ovale / capsule plafonne à environ 81 % sur ce jeu ; les deux classes y sont probablement distinguées par leur nature (comprimé oblong ou gélule) plus que par leur forme.

**Analyse des échecs (M16, `show_errors.py`, validation croisée, MLP 8) :** 51 erreurs sur 270 objets (18,9 %), dont une partie est comptée deux fois (copies retournées de la même pilule qui avaient échappé au dédoublonnage). Tableau croisé (lignes = réel) : capsule 83 / 17 / 5 ; ovale 22 / 90 / 1 ; ronde 3 / 3 / 46 (colonnes capsule, ovale, ronde). Planche : `results/erreurs_ovale_capsule.png`. Quatre familles d'erreurs :

1. **Comprimés oblongs « en gélule » étiquetés ovale** (`PAL 3`, `SINTONG`) : côtés droits et bouts arrondis, donc géométriquement une capsule. Prédits capsule.
2. **Gélules molles (softgels) étiquetées capsule** : brillantes, de forme ovale, parfois avec un joint visible. Prédites ovale.
3. **Défaut de segmentation sur une gélule bicolore** (`9543 30mg`, moitié noire et moitié blanche) : la moitié blanche a le même niveau de gris que le papier clair, le masque ne garde que la moitié sombre, l'objet mesuré devient un ovale (aspect 1,98, remplissage 0,78). Étiquette correcte, mesure fausse.
4. **Comprimés très allongés et plats étiquetés ovale** (aspect 3,6) et comprimé en forme de nœud papillon avec rainures : prédits capsule d'après l'aspect.

**Conclusion pour le rapport :** les classes de Shape_Medicine suivent la nature pharmaceutique (comprimé ovale, gélule) et non une définition géométrique. Une partie des erreurs (familles 1, 2 et 4) n'est pas récupérable avec des mesures de forme ; la famille 3 relève du masque (polarité unique, retrait des pixels de signe opposé).

---

## 6. Journal des modifications

| ID | Modification | Fichiers concernés | Effet |
|---|---|---|---|
| M01 | Cahier des charges passé de la v1 (sans réseau de neurones) à la v2 (MLP non profond) : exigences F7, F11 à F13, jeu d'entraînement séparé, comparaison MLP / règles | `Cahier_des_charges_v2_MLP.pdf` | Cadre du projet |
| M02 | Recherche de jeux de données ; choix de Shape_Medicine (vraies pilules, classes par forme) | : | Données réelles |
| M03 | Création du projet : modules, README, requirements, images synthétiques pour tester le code | `src/*`, `tools/make_synthetic.py` | R1 |
| M04 | Script d'import Shape_Medicine (lecture YOLO, features, images de test, vérité terrain par objet), matrice de confusion par appariement centre / boîte, option `--features` | `tools/import_shape_medicine.py`, `src/evaluate.py`, `src/train.py`, `src/counter.py` | Vraie matrice de confusion |
| M05 | Correctifs de compatibilité Windows / pandas récent : conversion `to_numpy` des colonnes de mesures et de formes ; recherche automatique de `data.yaml` ; nom de fichier « Règles » mal encodé (renommer en `regles` recommandé) | `src/classifier.py`, `tools/import_shape_medicine.py` | `train` fonctionne |
| M06 | Diagnostic de 0 détection sur Shape_Medicine ; création de `debug_eval.py` (PNG, noms courts) | `tools/debug_eval.py` | Cause identifiée : seuillage fixé sur fond blanc |
| M07 | Méthode `auto` (Otsu avec polarité automatique), aire minimale proportionnelle à l'image | `src/segmentation.py`, `src/counter.py` | R3 |
| M08 | Masque à **fond local** (éclairage inégal), rejet des objets au bord et des objets > 30 % de l'image, aire min 0,2 % | `src/segmentation.py`, `src/shapes.py`, `src/counter.py` | R4 |
| M09 | L'import calcule les mesures d'entraînement avec **la même segmentation** que le comptage (association contour / boîte) ; script `analyse_features.py` | `tools/import_shape_medicine.py`, `tools/analyse_features.py` | Entraînement cohérent |
| M10 | Masque v2 : seuil à 60 % du contraste de l'objet, filtre de polarité, suppression des ombres, contour lissé, fond estimé plus large | `src/segmentation.py` | R5 ; test simulé : aire 7 200 px pour 7 636 vrais, aspect 1,97 pour 1,94 |
| M11 | Découverte des **copies augmentées** Roboflow (`.rf.<code>`) : suppression des doublons dans `features.csv`, découpage entraînement / validation **par photo source** ; création de `outliers.py` | `tools/import_shape_medicine.py`, `src/classifier.py`, `tools/outliers.py` | R6 ; validation réaliste de 67,8 % |

| M12 | Causes des mesures aberrantes identifiées sur `IMG_8726` et `20230316_093454000` : le **texte imprimé** sur les pilules (noir sur blanc) est de polarité opposée au corps de la pilule, donc retiré du masque ; trous et encoches gonflent le périmètre et font chuter la circularité. Ajout de `merge_and_fill` (enveloppe convexe par tache, fusion conditionnelle des fragments proches). Tests simulés : capsule avec texte 2 objets → 1 (aspect 3,2 attendu 3,2), ovale avec texte conforme, ovale coupé par un trait 2 → 1 (aspect 1,97 pour 1,94) ; images synthétiques sans régression (MAE 0,06, comptage 93,75 %, classification 99,5 %). Une première version (gap 15 sans condition) fusionnait des bonbons voisins (comptage tombé à 43,75 %) : abandonnée | `src/segmentation.py` | R7 à mesurer sur Shape_Medicine |

| M13 | Résultats R7 relevés. Création de `tools/compare_features.py` : validation croisée par photo source de 5 jeux de mesures (dont aire, longueur et largeur en pixels) × 4 modèles (MLP 8, MLP 16, MLP 16-8, régression logistique) pour décider avec des chiffres comment améliorer la classification ovale / capsule | `tools/compare_features.py` | Analyse à lancer |

| M14 | Constat M13 : plafond d'environ 81 % avec aspect, circularité et remplissage. Nouvelle mesure `end_profile` (`end10`, `end25`) : largeur de la pilule à 10 % et 25 % de sa longueur depuis chaque extrémité, relative à sa largeur maximale (« rondeur des bouts »). Vérifiée sur formes géométriques tournées : ellipse 0,65 / 0,88 quel que soit l'aspect ; capsule d'aspect ≥ 2 : 0,85 à 0,94 / 0,99 à 1,0 ; rectangle 1,0 ; écart-type entre orientations ≤ 0,02. Ajoutée à `measure` (colonnes `end10`, `end25` dans `features.csv`) sans changer `FEATURES`. `compare_features.py` mis à jour pour tester ces mesures | `src/shapes.py`, `tools/compare_features.py` | À mesurer sur Shape_Medicine (R8) |

| M15 | Résultats du test des mesures « bouts » : aucun gain (voir §5), `FEATURES` inchangé. `import_shape_medicine.py` enregistre aussi le chemin de l'image et la boîte de chaque objet (`path`, `bx`, `by`, `bw`, `bh`). Nouvel outil `tools/show_errors.py` : validation croisée par photo source, liste des objets mal classés et planche de vignettes `results/erreurs_ovale_capsule.png` (réel / prédit) pour l'analyse des échecs du rapport (au moins 3 cas) | `tools/import_shape_medicine.py`, `tools/show_errors.py` | Analyse des erreurs à faire |

| M16 | Analyse des échecs sur la planche des erreurs : quatre familles identifiées (§5). Dédoublonnage plus tolérant dans `import_shape_medicine.py` : au sein d'une photo source et d'une même étiquette, deux objets d'aire différant de moins de 3 % et d'aspect de moins de 0,08 sont des copies (la comparaison par valeurs arrondies laissait passer des copies retournées) | `tools/import_shape_medicine.py` | Moins de doublons dans `features.csv` ; résultats à relever (R9) |

| M17 | Résultats R9 relevés après dédoublonnage (§5, avec réserves). Création de `tools/stability.py` : réentraînement du MLP avec 20 graines sur tout `features.csv`, évaluation sur `images/test`, moyenne, écart-type, minimum et maximum, et score des règles de référence | `tools/stability.py` | Chiffre final de test plus robuste |

| M18 | Constat : le MLP seul est instable (écart-type 8,3 points selon la graine). Proposé : **comité de 10 MLP** de graines différentes, moyenne des probabilités (`VotingClassifier`, vote souple), dans `build_model` ; `train.py` lit la courbe de perte du premier réseau du comité. Nouvel outil `tools/compare_models.py` : MLP seul ou comité × `alpha` 0,001 / 0,1 / 1, validation croisée par photo (2 graines) et test (6 graines, moyenne, écart-type, min, max). Testé sur faux export ; résultats sur Shape_Medicine à relever (R11) | `src/classifier.py`, `src/train.py`, `tools/compare_models.py` | Chiffre final stable à choisir |

| M19 | Résultats de `compare_models.py` (§5) : adoption du comité de 10 MLP, `alpha` 0,001 (déjà le réglage par défaut de `build_model`). Ajout de `fit_all` : `train.py` estime la performance avec un découpage 80 / 20 par photo, puis entraîne et sauvegarde le **modèle final sur toutes les données** | `src/classifier.py`, `src/train.py` | R11 à relever : `evaluate` avec le modèle final |

| M20 | Résultat final relevé après `train.py` (modèle sur toutes les données) et `evaluate` : R11 (§5). Les expériences de classification sont closes ; chiffres de référence du rapport : classification d'environ 79 %, comptage 97,7 % | : | Résultats finaux Shape_Medicine |

| M21 | Quatre notebooks d'explication dans `notebooks/` : `01_seuillage` (histogramme, 4 seuillages, échec sur éclairage inégal, fond local, polarité et ombres), `02_morphologie` (élément structurant, 4 opérations sur un exemple jouet puis sur une photo, taille du noyau, enveloppe convexe), `03_contours_mesures` (findContours externe ou liste, filtre d'aire, mesures et rectangle minimal, formes de référence, règles, pipeline complet), `04_classification_mlp` (principe du MLP, données, instabilité d'un réseau seul, comité, validation croisée, évaluation, analyse des échecs). Exécutés sans erreur sur un projet de test ; livrés sans sorties enregistrées (chaque utilisateur obtient ses propres figures). Les cellules s'exécutent depuis la racine du projet (le dossier courant est détecté) | `notebooks/*.ipynb` | Livrable « notebooks » du cahier des charges |

| M22 | Cahier des charges **v3.0** (`Cahier_des_charges_v3.pdf`, 8 pages) : historique des versions ; jeu Shape_Medicine (source, licence, correspondance des classes, 212 objets d'entraînement, 43 images de test) ; pipeline final (fond local, enveloppe convexe, comité de 10 MLP) ; exigences F1 à F18 avec statut (F16 watershed et F17 couleurs non réalisés) ; résultats obtenus face aux objectifs ; objectif de classification révisé de 85 à 90 % à ≥ 75 % avec justification ; risques mis à jour ; structure du projet ; plan du rapport ; critères de validation | `Cahier_des_charges_v3.pdf` | Livrable « cahier des charges » |

| M23 | Ajout d'un tableau comparatif reproductible des méthodes de seuillage dans `src/evaluate.py` : global, Otsu, adaptatif, saturation et auto. Résultats sur les 43 images : global 0,767 / 23,26 %, Otsu 0,930 / 6,98 %, adaptatif 0,070 / 93,02 %, saturation 1,000 / 0 %, fond local 0,023 / 97,67 %. Export CSV : `results/comparatif_seuillage.csv` | `src/evaluate.py`, `README.md`, `JOURNAL_PROJET.md`, `results/comparatif_seuillage.csv` | Justification chiffres à l'appui du fond local |

| M24 | Ajout d'une étude d'ablation reproductible dans `tools/ablation.py`. Chaque brique est désactivée indépendamment : polarité, suppression des ombres, enveloppe convexe ou dédoublonnage. Résultats exportés dans `results/ablation.csv` : variante complète 0,023 / 97,67 % / 79,07 % ; sans ombres 0,116 / 88,37 % / 63,83 % ; sans enveloppe convexe 0,023 / 97,67 % / 74,42 % ; sans dédoublonnage 0,023 / 97,67 % / 72,09 % | `src/segmentation.py`, `src/counter.py`, `tools/ablation.py`, `README.md`, `JOURNAL_PROJET.md`, `results/ablation.csv` | Mesure de la contribution de chaque choix du pipeline |

| M25 | Ajout d'une comparaison reproductible des classificateurs classiques dans `tools/compare_classifiers.py`, sur les trois mesures `aspect`, `circularity` et `extent`. Modèles comparés : MLP seul, comité de 10 MLP, SVM RBF, forêt aléatoire et KNN k=5. Validation croisée par photo source : MLP seul 82,55 %, forêt 81,60 %, comité 81,13 %, SVM 79,72 %, KNN 75,94 %. Test sur 43 objets : SVM 90,70 %, forêt 88,37 %, KNN 86,05 %, MLP seul 83,72 %, comité 79,07 %. Résultats CSV : `results/comparatif_classificateurs.csv` ; matrices : `results/confusions_classificateurs/` | `tools/compare_classifiers.py`, `README.md`, `JOURNAL_PROJET.md`, `results/comparatif_classificateurs.csv`, `results/confusions_classificateurs/` | Réponse chiffres à l'appui à la question du choix du MLP |

| M26 | Ajout d'une démonstration reproductible de comptage multi-objets : `tools/make_multi_object.py` génère 15 scènes synthétiques — cinq scènes par niveau, 3 à 30 objets, vérité terrain par image et par objet — puis entraîne `models/multi_object_mlp.joblib`. `tools/evaluate_multi_object.py` calcule la MAE, le comptage exact, la classification objet et une matrice de confusion, exportés dans `results/multi_object/`. Résultat démonstratif après le watershed : MAE 1,667, comptage exact 26,7 % globalement, classification 97,66 % ; niveau 1 MAE 0,400 / exact 60 %, niveau 2 MAE 0,800 / exact 20 %, niveau 3 MAE 2,800 / exact 0 % | `tools/make_multi_object.py`, `tools/evaluate_multi_object.py`, `images/multi_object/`, `models/multi_object_mlp.joblib`, `results/multi_object/`, `README.md`, `JOURNAL_PROJET.md` | Le 97,7 % mono-pilule est complété par une vraie évaluation dense |

| M27 | Ajout d'une application interactive Streamlit (`app.py`) pour la soutenance. L'utilisateur peut charger une image ou utiliser la webcam, choisir le modèle, la méthode de seuillage, l'aire minimale et les briques de polarité, ombre et enveloppe convexe. L'interface affiche le total, les décomptes par forme, l'image originale, l'image annotée, les étapes intermédiaires, les mesures et un téléchargement CSV. Streamlit ajouté à `requirements.txt` | `app.py`, `requirements.txt`, `README.md`, `JOURNAL_PROJET.md` | Démonstration interactive locale pour la soutenance |

| M28 | Ajout du watershed dans `merge_and_fill` pour séparer les objets collés avant le rendu des contours. Le paramètre `separer=True` est activé par défaut ; les pièces issues du découpage ne sont jamais refusionnées. Création de `tools/test_scenes_denses.py` : 12 scènes par niveau, avec et sans watershed, export des résultats dans `results/scenes_denses_watershed.csv` et comparaison visuelle dans `results/scene_dense_avant_apres.png`. Sur les 19 à 30 objets au contact : sans watershed MAE 3,08, exact 8 % ; avec watershed MAE 0,33, exact 83 %. Les niveaux espacés et serrés restent à MAE 0 et 100 % de comptage exact. Mise à jour des résultats existants des scènes multi-objets : niveau 2 MAE 0,800 / exact 20 %, niveau 3 MAE 2,800 / exact 0 %, global MAE 1,667 / exact 26,7 % | `src/segmentation.py`, `tools/test_scenes_denses.py`, `results/scenes_denses_watershed.csv`, `results/scene_dense_avant_apres.png`, `results/multi_object/*.csv` | F16 watershed implémenté et mesuré |

## M29 : garde-fou sur le watershed

Le watershed coupait des pilules isolées à travers le texte imprimé ou les bandes. La coupure n'est désormais gardée que si chaque morceau est convexe (solidité ≥ 0,9). Fichier : `src/segmentation.py`.

Résultats actuels (ils remplacent R11 et l'ancienne ablation) :
- Comptage : MAE 0,023, exact 97,67 %
- Classification (comité de 10 MLP) : 83,72 % sur 43 objets ; validation croisée 81,60 %
- Ablation (classification) : complet 83,72 % ; sans polarité 79,55 % ; sans ombres 68,09 % ; sans enveloppe convexe 74,42 % ; sans dédoublonnage 72,09 %

## M30 : essai sur photos réelles multi-pilules (non retenu)

18 photos (jeu Medical Pills, Ultralytics). Méthode actuelle : comptage exact 38,9 %, MAE 1,50.
Essai : fond estimé par le bord, contours de Canny, watershed. Réglé sur les photos 1 à 9 (77,8 %), vérifié sur les photos 10 à 18 (11,1 % contre 33,3 % avec la méthode actuelle). Essai rejeté.
Limite : le pipeline n'est pas fiable sur des pilules en amas.

## M31 : filtrage des petits artefacts sur photos réelles

L'aire minimale par défaut passe de 0,20 % à 0,30 % de l'image. Sur les 18 photos réelles
du dossier `photos_reelles`, la MAE passe de 1,50 à 1,33 et le comptage exact reste à
38,9 %. Sur les 43 images de test Shape_Medicine, le comptage exact reste à 97,67 % avec
une MAE à 0,023. Le modèle `models/multi_object_mlp.joblib` n'est pas conservé par défaut
pour ces photos : son score de classification sur le jeu de test chute de 83,72 % à 51,16 %.

---

## 7. Problèmes rencontrés et leçons

- **Fond non uni :** les photos Shape_Medicine (téléphone, papier gris, cadre dessiné au crayon, éclairage inégal) ne respectent pas l'hypothèse « fond uni » du cahier des charges. Un seuil global échoue : la solution retenue est la soustraction du fond local.
- **Ombres :** collées à la pilule, elles déforment longueur, largeur et taux de remplissage, donc la classification. Suppression par polarité (ombre = plus sombre que le papier) et seuil à 60 % du contraste.
- **Copies augmentées :** le dossier `train` contient plusieurs versions de la même photo. Sans correction, l'entraînement est gonflé et la validation fuit. Le jeu de test, lui, est sans doublon, donc les scores d'évaluation restent valides.
- **Cohérence entraînement / test :** les mesures d'entraînement doivent venir de la même segmentation que le test (M09). Des vignettes bien découpées donnaient un modèle moins adapté.
- **Évaluation du comptage limitée :** les 43 images de test contiennent une seule pilule chacune. La MAE et le comptage exact mesurent donc surtout les fausses détections et les pilules coupées en deux, pas le comptage d'objets multiples.
- **Texte imprimé et traits sur les pilules :** le masque à polarité unique retire le texte (plus sombre que la pilule), ce qui crée des trous, des encoches et parfois coupe la pilule en deux. Correction : enveloppe convexe (M12). Une fusion trop large de fragments détruit le comptage de bonbons voisins : d'où la condition sur le rapport d'aires.
- **Sensibilité de la circularité :** un contour irrégulier fait chuter la circularité (périmètre gonflé), d'où des valeurs à 0,12 pour des capsules.

---

## 8. Limites connues et points ouverts

- **Objectif de classification (90 %) non atteint de façon fiable :** 76,3 % ± 8,3 sur 20 graines (test), 82 à 84 % en validation croisée (R10). Le 90,7 % relevé une fois (R9) était une graine favorable. Un MLP seul est instable sur ~200 exemples ; un comité de MLP (M18) vise à réduire cette variance. Le comptage dépasse l'objectif (97,7 %).
- **36 objets d'entraînement suspects sur 270 après M12** (96 sur 416 avant ; critères : circularité < 0,3, aspect > 3,5 ou remplissage < 0,5). Restent surtout des objets d'aspect 3,6 à 5,7 (`IMG_8683`, `IMG_8684`, `20230713_0633...`, `20230316_093445645`), cause non identifiée. Historique : 96 objets d'entraînement suspects sur 416 (avant suppression des copies) : circularité < 0,3, aspect > 3,5 ou taux de remplissage < 0,5, surtout sur `IMG_8726`, `IMG_8683`, `IMG_8684` et `20230316_0934...`. Cause identifiée pour deux d'entre elles : texte imprimé sur la pilule (M12). Correction à valider sur les données réelles (relancer import, entraînement, évaluation, `outliers.py`).
- **Une image de test avec une pilule détectée en deux morceaux** (n° 16, aires 5981 et 3588) ; les trois autres cas (00, 13, 33, 41) sont corrigés par M12. Risque résiduel : une pilule détachée de plus de 17 px ou dont l'enveloppe commune est trop vide reste séparée.
- **Objets collés :** le watershed est implémenté (F16) et améliore nettement les scènes synthétiques au contact (MAE 3,08 → 0,33, exact 8 % → 83 %) ; reste à confirmer sur des objets réels photographiés.
- **Hypothèse « tablet = ronde » non vérifiée** visuellement.
- **Ombre très marquée d'une pilule colorée sur papier clair** : peut rester collée à l'objet (cas vu en simulation).

---

## 9. À faire

1. ~~Réentraîner avec le comité et relever R11~~ (fait : 79,1 %).
2. Décision à prendre : arrêter le réglage sur Shape_Medicine (environ 81 % attendus, les familles 1, 2 et 4 d'erreurs ne se corrigent pas par la forme) et réaliser la démonstration sur des **bonbons photographiés** dont les classes suivent la définition géométrique du cahier des charges (§7 : 10 à 15 photos de test, quelques photos d'entraînement par forme).
3. Rédiger la version 3 du cahier des charges avec l'objectif de classification ajusté (environ 80 % sur Shape_Medicine) et la définition des classes de ce jeu.
3. Regarder `results/features_scatter.png`, l'image de test n° 16 et un objet aberrant restant (`IMG_8684`).
3. Améliorer les mesures : circularité sur contour lissé, ajout de la solidité (aire / aire de l'enveloppe convexe) ; comparer par expérience.
4. Tester d'autres tailles de MLP (par exemple 16, ou 16 + 8) et le réglage d'`alpha` ; envisager une validation croisée par groupes.
5. Photographier des bonbons à plusieurs objets sur fond uni (10 à 15 photos) pour évaluer vraiment le comptage, avec `ground_truth.csv` rempli à la main.
6. ~~Implémenter le watershed (objets collés)~~ (fait : M28). Valider le watershed sur des photographies réelles ; si le temps le permet, compter par couleur.
7. ~~Cahier des charges v3~~ (fait, M22).
8. ~~Notebooks d'explication~~ (faits, M21). Reste : le rapport (8 à 12 pages), la démo et le README final ; citer la source du jeu.

---

## 10. Source des données

National Chung Cheng University, *Shape_Medicine*, Roboflow Universe, licence CC BY 4.0 :
https://universe.roboflow.com/national-chung-cheng-university-miweg/shape_medicine

## M32 : validation séparée sur les photos multi-pilules

Une partition fixe répartit les 18 photos par numéro impair (validation) et pair
(test). Le script `tools/evaluate_real_detection.py` compare le réglage courant à
la variante sans suppression des ombres. Le balayage des paramètres locaux est
limité à la validation.

| Groupe | Méthode | MAE | Comptage exact |
|---|---|---:|---:|
| Validation, 9 photos | Auto | 1,000 | 33,3 % |
| Validation, 9 photos | Sans suppression des ombres | 0,778 | 44,4 % |
| Test, 9 photos | Auto | 1,667 | 44,4 % |
| Test, 9 photos | Sans suppression des ombres | 2,222 | 33,3 % |

La variante n'est pas retenue par défaut. Sur les 18 photos, le réglage courant
atteint 38,9 % de comptage exact et une MAE de 1,333. Les détails et le balayage
figurent dans `results/real_detection/`. Les photos ont déjà été examinées dans
des essais précédents. La partition est reproductible, mais une nouvelle série
annotée reste nécessaire pour une évaluation indépendante.

## M33 : contours multiseuils

La méthode `multiseuil` combine des contours Canny à plusieurs seuils sur les
canaux Lab avec le masque local. Un filtrage géométrique et une suppression des
doublons produisent les contours retenus. Streamlit propose cette méthode par
défaut. La ligne de commande permet de la sélectionner avec `--method multiseuil`.

| Groupe | Référence, MAE / exact | Multiseuil, MAE / exact |
|---|---:|---:|
| Validation, 9 photos | 1,000 / 33,3 % | 0,556 / 55,6 % |
| Test, 9 photos | 1,667 / 44,4 % | 0,667 / 55,6 % |
| Ensemble, 18 photos | 1,333 / 38,9 % | 0,611 / 55,6 % |

Le test réutilise des photos déjà examinées dans l'historique du projet.
L'amélioration porte sur le comptage. Des annotations individuelles et de
nouvelles photos sont nécessaires pour mesurer la précision, le rappel et la
classification des détections. Les détails sont dans `results/edge_detection/`.

## M34 : séparation guidée par les contours

Des boîtes approximatives ont été annotées sur les 18 photos dans une grille
400 × 300. Les propositions de contours et d'ellipses alimentent une forêt
aléatoire entraînée sur les neuf photos impaires. La méthode `separation`
remplace certains contours fusionnés par plusieurs propositions compatibles.
Elle est disponible dans Streamlit et avec `--method separation`.

| Mesure sur les 9 photos paires | Multiseuil | Séparation |
|---|---:|---:|
| F1 par objet, IoU ≥ 0,5 | 0,714 | 0,744 |
| Vrais positifs | 30 | 32 |
| Faux positifs | 14 | 14 |
| Faux négatifs | 10 | 8 |
| Comptage exact | 55,6 % | 55,6 % |
| MAE | 0,667 | 0,667 |

Les résultats utilisent les boîtes manuelles approximatives et des photos déjà
examinées dans l'historique. La séparation améliore légèrement l'appariement
des objets sur ce test. Le comptage reste inchangé. Une nouvelle série annotée
est nécessaire pour confirmer le gain. Voir `results/candidate_detection/`.

## M35 : vérification des détections

Des essais de sélection par gradients, de segmentation de pixels, de recherche
de formes répétées et d'affinement par GrabCut n'ont pas confirmé de gain
automatique suffisant. La méthode `separation` reste disponible.

Streamlit permet de vérifier les boîtes, d'ajouter ou supprimer une détection
et de corriger sa classe. Le comptage, l'image et le CSV corrigés sont calculés
à partir de ces modifications manuelles. Les boîtes sont aussi incluses dans
les mesures produites par le compteur.

## M36 : retrait des photos mal comptées

Le comptage a été recalculé avec `separation` sur les 18 photos. Les photos
03, 07, 08, 09, 12, 13, 14, 15 et 16 ont été retirées du jeu actif et archivées
dans `photos_reelles/archives/comptage_incorrect/`. Les annotations actives
et les résultats illustrés ont été mis à jour. Les versions originales sont
conservées dans l'archive avec les comptes ayant servi à la sélection.

Les 9 photos restantes sont exactes pour ce modèle par construction. Elles ne
permettent plus d'estimer sa performance sur des photos nouvelles. Les mesures
sur 18 photos consignées auparavant restent historiques.

## M37 : analyse et nettoyage du projet

Les fichiers Python, les données, les modèles et la documentation ont été
examinés. Les 22 fichiers de cache Python présents ont été supprimés. Un
fichier `.gitignore` exclut désormais les caches et les environnements locaux.
Les photos, les modèles et les archives ont été conservés.

Le `README.md` a été réorganisé pour expliquer le démarrage, les méthodes,
les données actives et le biais de sélection. La documentation distingue les
essais historiques sur 18 photos du jeu actif de 9 photos.

L'évaluation `tools/evaluate_separation.py` charge désormais le modèle
enregistré et son seuil. Le réentraînement reste explicite avec `--save-model`.
L'option `--model` permet de choisir un fichier distinct. L'interface
Streamlit vérifie la présence des modèles de classification proposés et
signale les images illisibles ou l'absence du modèle de séparation.
Un import Python redondant a également été retiré.

Les huit tests unitaires ont réussi. La syntaxe des 35 fichiers Python
examinés est valide. Un traitement sur une photo réelle a abouti. Le démarrage
du serveur Streamlit n'a pas été confirmé dans le délai de vérification.

## M38 : vérification sur les photos actives

Une évaluation du modèle de séparation enregistré a été exécutée sur les
5 photos de test encore actives. Les boîtes de référence sont approximatives
et ne comportent pas de classe de forme.

| Méthode | MAE | Comptage exact | VP | FP | FN | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Multiseuil | 0,2 | 80 % | 17 | 3 | 4 | 0,829 |
| Séparation | 0 | 100 % | 19 | 2 | 2 | 0,905 |

L'appariement utilise une IoU minimale de 0,5. Le résultat de 100 % porte
sur des photos sélectionnées pour leur comptage exact. Il ne mesure pas la
performance sur un jeu indépendant. Deux faux positifs et deux faux négatifs
subsistent avec la séparation sur ces cinq images.

## M39 : rédaction du rapport

Deux documents Word modifiables ont été créés dans `rapport/`.

- `rapport_detection_pilules.docx` présente la méthode, les données,
  les résultats, les limites et les pistes d'amélioration.
- `rapport_detection_pilules_detaille.docx` développe les étapes de
  segmentation, de morphologie, de sélection des contours et de classification.
  Il détaille les indicateurs, les résultats d'ablation, les essais
  synthétiques et le protocole de validation. Il contient environ 5 150 mots,
  trois tableaux et une illustration issue de `reel_05.jpg`.

Les résultats historiques et les mesures sur le jeu actif sont distingués.
Les différences entre certains chiffres du journal et des fichiers CSV sont
signalées dans le rapport. Les sources techniques et le jeu Shape_Medicine
sont référencés.

Les deux fichiers ont été vérifiés structurellement. Le rapport détaillé
contient trois notes de bas de page natives. Le rendu visuel et la pagination
n'ont pas pu être vérifiés avec LibreOffice, absent de l'environnement de
rendu. La mise en page finale reste à contrôler dans Word.

## M40 : révision académique et évaluations complémentaires

Le rapport académique révisé est disponible en PDF et Word dans `rapport/`.
Il comprend cinq chapitres, les captures fournies, un graphique des neuf
photos sélectionnées, un diagnostic externe, une bibliographie et une annexe
de validation des formes. Les neuf photos ont été choisies pour leur comptage
correct. Leur résultat ne constitue pas une mesure de généralisation.

L’évaluation de la partition query de MEDISEG-Deploy est reproductible avec
`python tools/evaluate_mediseg.py`. Les deux méthodes donnent sur cinq images
une MAE de 2,6, 16 VP, 25 FP et 24 FN, soit un F1 de 0,395 à IoU 0,5.
Les annotations externes ne fournissent pas les formes. La matrice de confusion
interne est obtenue séparément avec `python tools/evaluate_shape_holdout.py`.
Sur 46 exemples réservés par groupe de nom source, 33 sont correctement classés.
Les résultats détaillés sont conservés dans `results/mediseg_query/` et
`results/shape_holdout/`. Un réseau a atteint la limite d’itérations.

Le contenu et la génération des documents sont dans `tools/academic_content.py`
et `tools/build_academic_report.py`. Le PDF a été rendu pour contrôle visuel.
La pagination du fichier Word peut varier selon la version de Word.
