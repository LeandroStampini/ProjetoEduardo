"""Experimento 3 - Viés de desempenho por subgrupo em dados reais (Diabetes, sklearn).

O dataset traz 442 pacientes, 10 atributos (já padronizados) e uma medida de
progressão da doença. O atributo 'sex' aparece codificado em dois valores
padronizados; aqui ele é tratado apenas como Grupo 1 (valor > 0) e Grupo 2
(valor < 0). Verificamos se um modelo único erra de forma diferente entre os grupos.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict

from estilo import COR_A, COR_B, salvar

SEED = 42


def main():
    bruto = load_diabetes(as_frame=True)
    df = bruto.frame.copy()
    df["grupo"] = np.where(df["sex"] > 0, "Grupo 1", "Grupo 2")
    X, y = df.drop(columns=["target", "grupo"]), df["target"]
    res = {"n": int(len(df)), "n_por_grupo": {k: int(v) for k, v in df["grupo"].value_counts().items()}}

    a, b = (df.loc[df.grupo == g, "target"] for g in ["Grupo 1", "Grupo 2"])
    res["media_alvo"] = {"Grupo 1": round(float(a.mean()), 1), "Grupo 2": round(float(b.mean()), 1)}
    res["p_mannwhitney_alvo"] = float(stats.mannwhitneyu(a, b).pvalue)

    pred = cross_val_predict(Ridge(alpha=1.0), X, y, cv=KFold(10, shuffle=True, random_state=SEED))
    df["pred"], df["resid"] = pred, y - pred
    res["r2_global"] = round(float(r2_score(y, pred)), 3)
    res["mae_global"] = round(float(mean_absolute_error(y, pred)), 1)
    por = {}
    for g, s in df.groupby("grupo"):
        por[g] = {"mae": round(float(mean_absolute_error(s.target, s.pred)), 1),
                  "r2": round(float(r2_score(s.target, s.pred)), 3),
                  "vies_medio": round(float(s.resid.mean()), 2)}
    res["por_grupo"] = por
    res["p_mannwhitney_erro_abs"] = float(stats.mannwhitneyu(
        df.loc[df.grupo == "Grupo 1", "resid"].abs(), df.loc[df.grupo == "Grupo 2", "resid"].abs()).pvalue)
    res["corr_bmi_alvo"] = {g: round(float(s["bmi"].corr(s["target"])), 3) for g, s in df.groupby("grupo")}

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
    pal = {"Grupo 1": COR_A, "Grupo 2": COR_B}
    sns.boxplot(data=df, x="grupo", y="target", hue="grupo", palette=pal, ax=ax[0], legend=False)
    ax[0].set(title="Progressão da doença por grupo", xlabel="", ylabel="Medida de progressão")
    sns.boxplot(data=df, x="grupo", y="resid", hue="grupo", palette=pal, ax=ax[1], legend=False)
    ax[1].axhline(0, color="k", lw=1)
    ax[1].set(title="Resíduos do modelo (real − previsto)", xlabel="", ylabel="Resíduo")
    for g, s in df.groupby("grupo"):
        sns.regplot(data=s, x="bmi", y="target", scatter_kws={"s": 12, "alpha": .5},
                    line_kws={"lw": 2}, color=pal[g], label=g, ax=ax[2])
    ax[2].set(title="IMC × progressão, por grupo", xlabel="IMC (padronizado)", ylabel="Progressão")
    ax[2].legend()
    salvar(fig, "fig07_diabetes_subgrupos.png")
    return res


if __name__ == "__main__":
    import json
    print(json.dumps(main(), indent=2, ensure_ascii=False))
