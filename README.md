# Détection et classification de pilules

Le projet compte les objets visibles dans une image et les classe en trois
formes, ronde, ovale ou capsule. La détection utilise OpenCV. La classification
utilise des règles géométriques ou un modèle scikit-learn.

## Démarrage

Depuis la racine du projet, dans PowerShell

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Dans l'interface, chargez une image JPG ou PNG. La méthode `separation` est
sélectionnée par défaut. Vous pouvez vérifier et corriger les boîtes dans
l'interface, puis télécharger le résultat. Les corrections manuelles ne
réentraînent pas le modèle.

Pour traiter une image en ligne de commande

```powershell
python -m src.counter photos_reelles/images/reel_multi/reel_01.jpg --method separation
python -m src.counter photo.jpg --method multiseuil --model none
```

Les images annotées et les mesures sont enregistrées dans `results/` par défaut.
Utilisez `--out` pour choisir un autre dossier.

## Données et résultats

- `photos_reelles/images/reel_multi/` contient les 9 photos réelles actives
  et leur fichier `ground_truth.csv`.
- `photos_reelles/archives/comptage_incorrect/` conserve les 9 photos écartées,
  les métadonnées et les anciens résultats. Elles restent récupérables.
- `data/annotations_validation_400x300.csv` et
  `data/annotations_test_400x300.csv` décrivent les boîtes approximatives
  des photos actives, sur une grille de 400 × 300.
- `images/`, `features.csv` et les fichiers `ground_truth*.csv` à la racine
  servent aux autres jeux d'entraînement et d'évaluation.
- `models/` contient les modèles enregistrés. `results/` et
  `photos_reelles/results/` contiennent les sorties des essais.
- `JOURNAL_PROJET.md` conserve l'historique des expériences.

Les 9 photos actives ont été choisies parce que leur total était correct avec
la méthode de séparation. Leur taux de comptage exact ne mesure donc pas la
performance sur de nouvelles photos. Les résultats historiques sur 18 photos
figurent dans le journal. Une nouvelle série annotée et indépendante est
nécessaire pour évaluer le système.

## Vérifications

```powershell
python -m unittest discover -s tests -v
python tools/evaluate_reel.py
python tools/evaluate_separation.py
python tools/evaluate_edges.py --split validation
python tools/evaluate_edges.py --split test
```

`evaluate_separation.py` utilise le modèle enregistré et les boîtes de test
actuelles. Le résultat porte sur le sous-ensemble sélectionné et reste biaisé.
Les scripts d'évaluation écrivent leurs résultats dans les dossiers de sortie
correspondants. Pour mesurer les performances réelles, utilisez de nouvelles
photos annotées, y compris les cas difficiles.

## Entraînement et outils

```powershell
python -m src.train --features
python -m src.evaluate
```

`src.train` remplace `models/mlp.joblib`. Sans `--features`, il reconstruit
aussi `features.csv` à partir de `images/train/`.

Le modèle de séparation enregistré provient des essais historiques. Pour
réentraîner sur les annotations de validation actuellement actives en conservant
le modèle existant, choisissez un nouveau fichier

```powershell
python tools/evaluate_separation.py --save-model --model models/separation_essai.joblib
python tools/evaluate_separation.py --model models/separation_essai.joblib
```

Le réentraînement sur le jeu sélectionné peut accentuer le biais. Les outils
de `tools/` permettent aussi de comparer les seuils, les contours et les
classificateurs. Consultez le journal pour les essais précédents.

L'import de Shape_Medicine est décrit dans `tools/import_shape_medicine.py`.
La [source](https://universe.roboflow.com/national-chung-cheng-university-miweg/shape_medicine)
est indiquée sous licence CC BY 4.0. Attention, le script d'import remplace
`features.csv` et les fichiers de vérité terrain. Sauvegardez les données
existantes avant de le lancer.

## Organisation du code

- `src/segmentation.py` prépare les masques et les seuillages.
- `src/edge_detection.py` propose des contours à plusieurs seuils.
- `src/ellipse_detection.py` propose des ellipses.
- `src/candidate_detection.py` sépare certains contours fusionnés.
- `src/shapes.py` mesure et classe les formes par règles.
- `src/classifier.py` entraîne et utilise le classificateur MLP.
- `src/counter.py` assemble le traitement et produit les résultats.
- `src/review.py` valide et affiche les corrections manuelles.
- `app.py` fournit l'interface Streamlit.

## Sélection des méthodes

L'application et la commande de comptage proposent `separation` par défaut
et `multiseuil` comme solution de repli. Si le modèle de séparation est
absent, l'interface utilise multiseuil et affiche un avertissement.

Dans les mesures historiques de `results/comparatif_seuillage.csv`, le
seuil global obtient 30,23 % de comptages exacts et Otsu et la saturation
seule obtiennent 0 %. Le seuil adaptatif atteint 90,7 % sur ce jeu
synthétique, contre 97,67 % pour la référence locale. Ces options ont été
retirées du comptage courant. La saturation reste disponible pour reproduire
l'entraînement historique et les seuils sont illustrés dans le notebook.

Sur les neuf photos du test historique, séparation obtient un F1 de 0,744
contre 0,714 pour multiseuil, avec une MAE de comptage identique de 0,667.
Sur les cinq images externes MEDISEG, les deux atteignent seulement 0,395
de F1 et une MAE de 2,6. Une nouvelle série indépendante est nécessaire
pour mesurer la généralisation.

L'ajout direct d'ellipses et les variantes de sélection ou d'ajustement
des contours ont été retirés du traitement. Les propositions elliptiques
restent utilisées par le modèle de séparation. Les anciens résultats restent
dans `results/`. Les comparaisons historiques de classification ne suffisent
pas à remplacer le modèle enregistré. Sur la partition de formes réservée
par groupe, la précision mesurée est de 33/46.
