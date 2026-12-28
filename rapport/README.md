# Rapport académique

`rapport_academique_ameliore.pdf` est le rendu de référence. Le fichier Word
correspondant permet de modifier le texte et les tableaux. Sa pagination peut
varier selon la version de Word et les polices installées.

## Reproduction

Depuis la racine du projet, avec les dépendances Python du projet installées,
les mesures peuvent être recalculées avec les commandes suivantes.

```powershell
python tools/evaluate_mediseg.py
python tools/evaluate_shape_holdout.py
```

La génération des documents nécessite également `reportlab`, `pypdf`,
`python-docx` et `Pillow`, ainsi que les polices Arial de Windows.

```powershell
python tools/build_academic_report.py
```

Le contenu éditorial est dans `tools/academic_content.py`. Le générateur utilise
la couverture du PDF précédent `rapport_academique_pilules_9_photos.pdf` et les
captures de `rapport/figures/`. Les résultats expérimentaux sont documentés dans
`results/mediseg_query/` et `results/shape_holdout/`. Si les mesures changent,
mettre à jour les chiffres du contenu éditorial avant de régénérer le rapport.
