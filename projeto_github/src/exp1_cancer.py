"""Experimento 1 - Padrões em dados reais: Breast Cancer Wisconsin (Diagnostic).

Dataset: 569 amostras, 30 atributos numéricos (sklearn.datasets.load_breast_cancer).
Objetivo: aplicar AED para identificar padrões (separabilidade, correlação,
outliers, assimetria) e mostrar como escolhas de pré-processamento
(padronização) distorcem a visualização e o desempenho.
"""
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from estilo import COR_A, COR_B, COR_C, RES, salvar

warnings.filterwarnings("ignore")
SEED = 42


def carregar():
    bruto = load_breast_cancer(as_frame=True)
    df = bruto.frame.copy()
    df["diagnostico"] = df["target"].map({0: "Maligno", 1: "Benigno"})
    return df.drop(columns="target")


def cohen_d(a, b):
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1))
                 / (len(a) + len(b) - 2))
    return (a.mean() - b.mean()) / sp


def main():
    df = carregar()
    X = df.drop(columns="diagnostico")
    y = (df["diagnostico"] == "Maligno").astype(int)
    res = {"n_amostras": int(len(df)), "n_atributos": int(X.shape[1]),
           "valores_ausentes": int(X.isna().sum().sum())}

    # 1) Balanceamento das classes
    cont = df["diagnostico"].value_counts()
    res["classes"] = {k: int(v) for k, v in cont.items()}
    res["prop_maligno"] = round(float(cont["Maligno"] / len(df)), 4)

    # 2) Outliers (regra de Tukey: 1,5 x IQR) e assimetria
    q1, q3 = X.quantile(.25), X.quantile(.75)
    iqr = q3 - q1
    fora = ((X < q1 - 1.5 * iqr) | (X > q3 + 1.5 * iqr))
    out_por_attr = fora.sum().sort_values(ascending=False)
    res["outliers_total_linhas"] = int(fora.any(axis=1).sum())
    res["outliers_top5"] = {k: int(v) for k, v in out_por_attr.head(5).items()}
    assim = X.skew().sort_values(ascending=False)
    res["assimetria_top5"] = {k: round(float(v), 2) for k, v in assim.head(5).items()}
    res["assimetria_mediana"] = round(float(X.skew().median()), 2)

    # 3) Correlação e multicolinearidade
    corr = X.corr()
    sup = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    pares = sup.stack().dropna()
    res["pares_corr_maior_0_9"] = int((pares.abs() > 0.9).sum())
    res["pares_totais"] = int(len(pares))
    top = pares.abs().sort_values(ascending=False).head(3)
    res["corr_top3"] = {f"{a} x {b}": round(float(pares[(a, b)]), 3) for (a, b) in top.index}
    descartar = [c for c in sup.columns if (sup[c].abs() > 0.9).any()]
    res["atributos_descartados_corr"] = len(descartar)

    # 4) Diferença entre classes (Mann-Whitney + d de Cohen)
    linhas = []
    for c in X.columns:
        a, b = X.loc[y == 1, c], X.loc[y == 0, c]
        p = stats.mannwhitneyu(a, b).pvalue
        linhas.append((c, cohen_d(a, b), p))
    efeitos = pd.DataFrame(linhas, columns=["atributo", "d", "p"]).set_index("atributo")
    efeitos["abs_d"] = efeitos["d"].abs()
    efeitos = efeitos.sort_values("abs_d", ascending=False)
    res["efeito_top5"] = {k: round(float(v), 2) for k, v in efeitos["d"].head(5).items()}
    res["atributos_p_menor_0_05"] = int((efeitos["p"] < 0.05).sum())
    efeitos.to_csv(RES / "efeitos_por_atributo.csv")

    # 5) PCA com e sem padronização
    pca_bruto = PCA(2).fit(X)
    Zb = pca_bruto.transform(X)
    Xp = StandardScaler().fit_transform(X)
    pca_pad = PCA(2).fit(Xp)
    Zp = pca_pad.transform(Xp)
    cargas_b = pd.Series(pca_bruto.components_[0], index=X.columns).abs().sort_values(ascending=False)
    res["pca_bruto_var_pc1"] = round(float(pca_bruto.explained_variance_ratio_[0]), 4)
    res["pca_bruto_atributo_dominante"] = cargas_b.index[0]
    res["pca_bruto_peso_dominante"] = round(float(cargas_b.iloc[0]), 3)
    res["pca_pad_var_pc1"] = round(float(pca_pad.explained_variance_ratio_[0]), 4)
    res["pca_pad_var_pc2"] = round(float(pca_pad.explained_variance_ratio_[1]), 4)
    cum = np.cumsum(PCA().fit(Xp).explained_variance_ratio_)
    res["pcs_para_90pct"] = int(np.argmax(cum >= 0.90) + 1)
    res["pcs_para_95pct"] = int(np.argmax(cum >= 0.95) + 1)

    # 6) Comparação de modelos (validação cruzada estratificada, 5 dobras)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    lr = lambda: LogisticRegression(max_iter=20000)
    cenarios = {
        "Sem padronização\n(30 atributos)": (make_pipeline(lr()), X),
        "Padronizado\n(30 atributos)": (make_pipeline(StandardScaler(), lr()), X),
        "Padronizado\n(sem redundantes)": (make_pipeline(StandardScaler(), lr()), X.drop(columns=descartar)),
        "Padronizado\n(2 componentes PCA)": (lr(), Zp),
        "Sem padronização\n(2 componentes PCA)": (lr(), Zb),
    }
    tab = {}
    for nome, (modelo, dados) in cenarios.items():
        s = cross_val_score(modelo, dados, y, cv=cv, scoring="accuracy")
        tab[nome.replace("\n", " ")] = {"media": round(float(s.mean()), 4), "dp": round(float(s.std()), 4)}
    res["modelos"] = tab
    dummy = max(cont) / len(df)
    res["acuracia_classe_majoritaria"] = round(float(dummy), 4)

    # ---------------- Figuras ----------------
    paleta = {"Benigno": COR_A, "Maligno": COR_B}
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    sns.barplot(x=cont.index, y=cont.values, palette=paleta, ax=ax[0], hue=cont.index, legend=False)
    for i, v in enumerate(cont.values):
        ax[0].text(i, v + 5, f"{v} ({v/len(df):.0%})", ha="center")
    ax[0].set(title="Balanceamento das classes", ylabel="Amostras", xlabel="")
    for k, a in zip(["mean radius", "mean concave points"], ax[1:]):
        for cl in ["Benigno", "Maligno"]:
            sns.kdeplot(df.loc[df.diagnostico == cl, k], ax=a, fill=True, alpha=.45,
                        color=paleta[cl], label=cl)
        a.set(title=f"Distribuição de '{k}' por diagnóstico", xlabel=k)
        a.legend()
    salvar(fig, "fig01_classes_distribuicoes.png")

    escolha = list(X.columns[:10])
    z = pd.DataFrame(StandardScaler().fit_transform(X[escolha]), columns=escolha)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    sns.boxplot(data=z, orient="h", color="#9ecae1", fliersize=3, ax=ax)
    ax.set(title="Outliers nos 10 atributos de média (valores padronizados)", xlabel="Desvios-padrão")
    salvar(fig, "fig02_outliers_boxplot.png")

    fig, ax = plt.subplots(figsize=(10, 8.4))
    sns.heatmap(corr, cmap="vlag", center=0, vmin=-1, vmax=1, square=True,
                cbar_kws={"shrink": .7}, xticklabels=True, yticklabels=True, ax=ax)
    ax.tick_params(labelsize=6)
    ax.set_title("Matriz de correlação de Pearson (30 atributos)")
    salvar(fig, "fig03_correlacao.png")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
    for a, Z, p, t in [(ax[0], Zb, pca_bruto, "PCA sem padronização"),
                       (ax[1], Zp, pca_pad, "PCA com padronização")]:
        for cl in ["Benigno", "Maligno"]:
            m = (df.diagnostico == cl).values
            a.scatter(Z[m, 0], Z[m, 1], s=14, alpha=.7, color=paleta[cl], label=cl)
        v = p.explained_variance_ratio_
        a.set(title=f"{t}\nPC1 = {v[0]:.0%} | PC2 = {v[1]:.0%} da variância",
              xlabel="PC1", ylabel="PC2")
        a.legend()
    salvar(fig, "fig04_pca_comparacao.png")

    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    nomes = list(tab.keys())
    medias = [tab[n]["media"] * 100 for n in nomes]
    dps = [tab[n]["dp"] * 100 for n in nomes]
    cores = [COR_C, COR_A, COR_A, COR_B, COR_B]
    ax.barh([n.replace(" (", "\n(") for n in nomes], medias, xerr=dps, color=cores, capsize=3)
    ax.axvline(dummy * 100, ls="--", color="k", lw=1)
    ax.text(dummy * 100 + .3, -0.45, f"classe majoritária: {dummy:.1%}", fontsize=8)
    ax.set(xlim=(60, 100), xlabel="Acurácia (%), validação cruzada 5 dobras",
           title="Impacto do pré-processamento no desempenho")
    ax.invert_yaxis()
    salvar(fig, "fig05_comparacao_modelos.png")
    return res


if __name__ == "__main__":
    import json
    print(json.dumps(main(), indent=2, ensure_ascii=False))
