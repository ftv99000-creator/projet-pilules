"""Compare les classificateurs classiques sur les trois mesures géométriques actuelles.
Usage: python tools/compare_classifiers.py
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import shapes  # noqa: E402
from src.counter import process_image  # noqa: E402


FEATURES = shapes.FEATURES
CLASSES = shapes.CLASSES
TEST_DIR = Path("images/test")
GT_OBJECTS = Path("ground_truth_objects.csv")


def make_mlp(seed=42, committee=False):
    if committee:
        estimators = [
            (
                f"mlp{i}",
                MLPClassifier(
                    hidden_layer_sizes=(8,),
                    activation="relu",
                    solver="adam",
                    alpha=1e-3,
                    max_iter=2000,
                    random_state=seed + i,
                ),
            )
            for i in range(10)
        ]
        classifier = VotingClassifier(estimators, voting="soft")
    else:
        classifier = MLPClassifier(
            hidden_layer_sizes=(8,),
            activation="relu",
            solver="adam",
            alpha=1e-3,
            max_iter=2000,
            random_state=seed,
        )
    return make_pipeline(StandardScaler(), classifier)


def classifiers():
    return {
        "MLP seul": lambda: make_mlp(42, committee=False),
        "Comité de 10 MLP": lambda: make_mlp(42, committee=True),
        "SVM RBF": lambda: make_pipeline(
            StandardScaler(),
            SVC(kernel="rbf", C=1.0, gamma="scale", probability=False),
        ),
        "Forêt aléatoire": lambda: RandomForestClassifier(
            n_estimators=200,
            random_state=42,
        ),
        "KNN k=5": lambda: make_pipeline(
            StandardScaler(),
            KNeighborsClassifier(n_neighbors=5),
        ),
    }


def load_training():
    df = pd.read_csv("features.csv")
    X = df[FEATURES].to_numpy(dtype=float)
    y = df["label"].astype(str).to_numpy()
    groups = df["image"].astype(str).str.split(".rf.").str[0].to_numpy()
    return df, X, y, groups


def load_test():
    truth = pd.read_csv(GT_OBJECTS)
    rows = []
    for image_name, boxes in truth.groupby("image"):
        objects, _, _ = process_image(TEST_DIR / image_name, None, method="auto")
        for _, obj in objects.iterrows():
            hit = boxes[
                (boxes.x1 <= obj.cx)
                & (obj.cx <= boxes.x2)
                & (boxes.y1 <= obj.cy)
                & (obj.cy <= boxes.y2)
            ]
            if len(hit):
                rows.append({
                    **{feature: obj[feature] for feature in FEATURES},
                    "reel": hit.iloc[0].label,
                })
    test = pd.DataFrame(rows)
    X = test[FEATURES].to_numpy(dtype=float)
    y = test["reel"].astype(str).to_numpy()
    return test, X, y


def main():
    warnings.filterwarnings("ignore")
    training, X, y, groups = load_training()
    test, X_test, y_test = load_test()

    cv = GroupKFold(n_splits=5)
    rows = []
    confusion_tables = {}

    for name, factory in classifiers().items():
        cv_predictions = cross_val_predict(
            factory(),
            X,
            y,
            cv=cv,
            groups=groups,
        )
        cv_accuracy = 100 * (cv_predictions == y).mean()
        cv_balanced = 100 * balanced_accuracy_score(y, cv_predictions)

        model = factory().fit(X, y)
        test_predictions = model.predict(X_test)
        test_accuracy = 100 * (test_predictions == y_test).mean()
        test_balanced = 100 * balanced_accuracy_score(y_test, test_predictions)

        cm = confusion_matrix(
            y_test,
            test_predictions,
            labels=CLASSES,
        )
        confusion_tables[name] = pd.DataFrame(
            cm,
            index=CLASSES,
            columns=CLASSES,
        )

        rows.append({
            "classificateur": name,
            "validation_croisee_%": round(cv_accuracy, 2),
            "validation_equilibree_%": round(cv_balanced, 2),
            "test_%": round(test_accuracy, 2),
            "test_equilibre_%": round(test_balanced, 2),
        })
        print(rows[-1])

    result = pd.DataFrame(rows)
    output = Path("results/comparatif_classificateurs.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)

    confusion_output = Path("results/confusions_classificateurs")
    confusion_output.mkdir(parents=True, exist_ok=True)
    for name, table in confusion_tables.items():
        filename = name.lower().replace(" ", "_").replace("=", "") + ".csv"
        table.to_csv(confusion_output / filename)

    print(f"\n{len(training)} objets d'entraînement, "
          f"{len(test)} objets de test")
    print("\n" + result.to_string(index=False))
    print(f"\nTableau -> {output}")
    print(f"Matrices -> {confusion_output}")


if __name__ == "__main__":
    main()
