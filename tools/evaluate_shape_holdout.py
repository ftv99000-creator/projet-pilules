"""Évalue les formes sur un découpage interne par image source."""
import json
from pathlib import Path
import sys

import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.classifier import build_model, SEED  # noqa: E402
from src.shapes import FEATURES, CLASSES  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main():
    data = pd.read_csv(ROOT / 'features.csv')
    x, y = data[FEATURES].to_numpy(), data['label'].to_numpy()
    groups = data['image'].astype(str).str.split('.rf.', regex=False).str[0].to_numpy()
    for seed in range(SEED, SEED+50):
        train, val = next(GroupShuffleSplit(1, test_size=0.2, random_state=seed).split(x, y, groups))
        if all((y[val] == label).sum() >= 5 and (y[train] == label).sum() > 0 for label in CLASSES):
            break
    else:
        raise ValueError('Aucun découpage groupé approprié trouvé')
    assert not set(groups[train]) & set(groups[val])
    model = build_model().fit(x[train], y[train])
    predicted = model.predict(x[val])
    matrix = confusion_matrix(y[val], predicted, labels=CLASSES)
    out = ROOT / 'results/shape_holdout'
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(matrix, index=CLASSES, columns=CLASSES).to_csv(out / 'confusion.csv', index_label='reel')
    pd.DataFrame({'image': data.iloc[val]['image'].to_numpy(), 'reel': y[val], 'predit': predicted}).to_csv(out / 'predictions.csv', index=False)
    report = classification_report(y[val], predicted, labels=CLASSES, output_dict=True, zero_division=0)
    summary = dict(seed=seed, train_objects=len(train), validation_objects=len(val),
                   train_groups=len(set(groups[train])), validation_groups=len(set(groups[val])),
                   labels=CLASSES, accuracy=float(report['accuracy']), report=report)
    (out / 'resume.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(matrix)


if __name__ == '__main__':
    main()
