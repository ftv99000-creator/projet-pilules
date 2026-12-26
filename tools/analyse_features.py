"""Statistiques et nuage de points des mesures par forme (aide à comprendre les erreurs).
Usage : python tools/analyse_features.py"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_csv("features.csv")
cols = ["aspect", "circularity", "extent"]
print(df.groupby("label")[cols].agg(["min", "mean", "max"]).round(2).to_string())
fig, ax = plt.subplots(figsize=(6, 5))
for lab, g in df.groupby("label"):
    ax.scatter(g.aspect, g.extent, label=lab, alpha=0.6)
ax.set_xlabel("rapport d'aspect"); ax.set_ylabel("taux de remplissage"); ax.legend()
fig.savefig("results/features_scatter.png", dpi=120)
print("Graphique -> results/features_scatter.png")
