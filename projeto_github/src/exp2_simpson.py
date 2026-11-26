"""Experimento 2 - Viés de agregação (Paradoxo de Simpson) em dados sintéticos.

Cenário fictício de processo seletivo com dois departamentos. Os dados são
SINTÉTICOS e foram construídos para ilustrar como um indicador agregado pode
sugerir discriminação que desaparece (ou se inverte) ao estratificar.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

from estilo import COR_A, COR_B, RES, salvar

SEED = 42
# (departamento, gênero): (nº de candidatos, taxa de aprovação verdadeira)
PARAMETROS = {
    ("A", "Homens"): (2400, 0.62), ("A", "Mulheres"): (600, 0.65),
    ("B", "Homens"): (600, 0.18), ("B", "Mulheres"): (2400, 0.20),
}


def gerar():
    rng = np.random.default_rng(SEED)
    linhas = []
    for (dep, gen), (n, p) in PARAMETROS.items():
        aprov = rng.binomial(1, p, n)
        linhas.append(pd.DataFrame({"departamento": dep, "genero": gen, "aprovado": aprov}))
    return pd.concat(linhas, ignore_index=True)


def razao_chances(t):
    (a, b), (c, d) = t  # linhas: Homens, Mulheres; colunas: aprovado, reprovado
    return (a * d) / (b * c)


def main():
    df = gerar()
    df.to_csv(RES / "dados_sinteticos_selecao.csv", index=False)
    res = {"n": int(len(df))}

    agg = df.groupby("genero")["aprovado"].agg(["mean", "sum", "count"])
    res["taxa_agregada"] = {g: round(float(agg.loc[g, "mean"]), 4) for g in agg.index}
    t_agg = pd.crosstab(df["genero"], df["aprovado"]).loc[["Homens", "Mulheres"], [1, 0]].values
    res["or_agregada_homem_vs_mulher"] = round(float(razao_chances(t_agg)), 2)
    res["p_qui2_agregado"] = float(stats.chi2_contingency(t_agg)[1])

    est = df.groupby(["departamento", "genero"])["aprovado"].agg(["mean", "count"])
    res["taxa_por_depto"] = {f"{d}-{g}": round(float(est.loc[(d, g), "mean"]), 4) for d, g in est.index}
    res["candidatos_por_depto"] = {f"{d}-{g}": int(est.loc[(d, g), "count"]) for d, g in est.index}

    # Razão de chances de Mantel-Haenszel (comum aos estratos)
    num = den = 0.0
    ors = {}
    for dep, sub in df.groupby("departamento"):
        t = pd.crosstab(sub["genero"], sub["aprovado"]).loc[["Homens", "Mulheres"], [1, 0]].values
        n = t.sum()
        num += t[0, 0] * t[1, 1] / n
        den += t[0, 1] * t[1, 0] / n
        ors[dep] = round(float(razao_chances(t)), 2)
        res[f"p_fisher_{dep}"] = float(stats.fisher_exact(t)[1])
    res["or_por_depto_homem_vs_mulher"] = ors
    res["or_mantel_haenszel"] = round(float(num / den), 2)

    # ----- Figuras -----
    fig, ax = plt.subplots(1, 3, figsize=(13, 4), gridspec_kw={"width_ratios": [1, 1.3, 1.3]})
    cores = {"Homens": COR_A, "Mulheres": COR_B}
    ax[0].bar(agg.index, agg["mean"] * 100, color=[cores[g] for g in agg.index])
    for i, g in enumerate(agg.index):
        ax[0].text(i, agg.loc[g, "mean"] * 100 + 1, f"{agg.loc[g,'mean']:.1%}", ha="center")
    ax[0].set(title="(a) Visão agregada", ylabel="Taxa de aprovação (%)", ylim=(0, 80))
    for k, dep in enumerate(["A", "B"]):
        for j, g in enumerate(["Homens", "Mulheres"]):
            v = est.loc[(dep, g), "mean"] * 100
            ax[1].bar(k + (j - .5) * .38, v, .36, color=cores[g], label=g if k == 0 else None)
            ax[1].text(k + (j - .5) * .38, v + 1, f"{v:.0f}%", ha="center", fontsize=9)
    ax[1].set_xticks([0, 1], ["Depto A\n(menos concorrido)", "Depto B\n(mais concorrido)"])
    ax[1].set(title="(b) Estratificada por departamento", ylim=(0, 80))
    ax[1].legend()
    for k, dep in enumerate(["A", "B"]):
        for j, g in enumerate(["Homens", "Mulheres"]):
            v = est.loc[(dep, g), "count"]
            ax[2].bar(k + (j - .5) * .38, v, .36, color=cores[g])
            ax[2].text(k + (j - .5) * .38, v + 30, str(v), ha="center", fontsize=9)
    ax[2].set_xticks([0, 1], ["Depto A", "Depto B"])
    ax[2].set(title="(c) Quem se candidata a onde (variável de confusão)", ylabel="Candidatos")
    fig.suptitle("Paradoxo de Simpson: o viés está na agregação, não no processo", fontweight="bold", y=1.03)
    salvar(fig, "fig06_simpson.png")
    return res


if __name__ == "__main__":
    import json
    print(json.dumps(main(), indent=2, ensure_ascii=False))
