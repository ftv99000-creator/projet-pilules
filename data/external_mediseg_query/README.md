# MEDISEG-Deploy, partition query

Les cinq images de `query/` et leurs annotations COCO sont conservées intégralement
pour une évaluation externe du comptage et de la localisation. Aucune image de
cette partition n’a servi à régler les méthodes du projet lors de cet essai.

Source MEDISEG-Deploy, Chu, Hirani, Tarroni et Li, « Evaluating Few-Shot Pill
Recognition Under Visual Domain Shift », 2026.

- Jeu de données https://doi.org/10.25383/city.28574786.v2
- Article https://arxiv.org/abs/2603.10833
- Archive source https://ndownloader.figshare.com/files/64481325
- Licence CC BY 4.0, voir LICENSE.txt

Les images et annotations sont reproduites sans modification. Les visualisations
de diagnostic sont des dérivés générés par le script d’évaluation. Les classes
COCO décrivent des médicaments et ne constituent pas des étiquettes de forme.

Depuis la racine, lancer `python tools/evaluate_mediseg.py`.
