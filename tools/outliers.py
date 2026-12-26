"""Liste les objets d'entraînement aux mesures aberrantes (probables erreurs de segmentation)."""
import pandas as pd

df = pd.read_csv("features.csv")
bad = df[(df.circularity < 0.3) | (df.aspect > 3.5) | (df.extent < 0.5)]
print(len(bad), "objets suspects sur", len(df))
print(bad.sort_values("circularity")[["image", "label", "aspect", "circularity", "extent"]]
      .head(15).to_string())