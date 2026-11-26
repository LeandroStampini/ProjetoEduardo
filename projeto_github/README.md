# Análise Exploratória e Visualização de Dados na Identificação de Padrões e Vieses

Projeto prático em Python que investiga como a **Análise Exploratória de Dados (AED)** e a
**visualização** ajudam a revelar *padrões* legítimos (separabilidade entre classes, correlações,
estrutura latente) e *vieses* que distorcem conclusões (viés de agregação, viés de pré-processamento
e viés de desempenho entre subgrupos).

**Autores:**

| Nome | RA |
|---|---|
| Lucas Meirelles | 638238 |
| Leandro Stampini | 638231 |
| Julia Souza | 638221 |
| Pedro Fermino | 638266 |
| João Xavier | 638197 |

## Tecnologias

| Ferramenta | Uso |
|---|---|
| Python 3.10+ | Linguagem dos experimentos |
| pandas / NumPy | Manipulação e estatística descritiva |
| SciPy | Testes de hipótese (Mann-Whitney, qui-quadrado, Fisher) |
| scikit-learn | Datasets, PCA, regressão logística, Ridge, validação cruzada |
| matplotlib / seaborn | Visualizações |

## Estrutura do repositório

```
├── src/
│   ├── estilo.py          # tema visual e caminhos
│   ├── exp1_cancer.py     # Experimento 1 – padrões (Breast Cancer Wisconsin)
│   ├── exp2_simpson.py    # Experimento 2 – viés de agregação (dados sintéticos)
│   ├── exp3_diabetes.py   # Experimento 3 – viés de desempenho por subgrupo (Diabetes)
│   └── run_all.py         # executa tudo e grava results/resultados.json
├── figures/               # gráficos gerados (fig01 … fig07)
├── results/               # resultados.json, efeitos_por_atributo.csv, dados sintéticos
├── docs/                  # artigo técnico (PDF) e apresentação
├── requirements.txt
└── README.md
```

## Como executar

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
cd src && python run_all.py
```

Os datasets reais vêm embutidos no scikit-learn (não exigem download). A semente aleatória é
fixa (`SEED = 42`), então os resultados são reprodutíveis.

## Metodologia

1. **Experimento 1 – Breast Cancer Wisconsin (569 amostras, 30 atributos).** Balanceamento de classes,
   outliers (regra de Tukey, 1,5 × IQR), assimetria, correlação de Pearson, tamanho de efeito
   (d de Cohen) e Mann-Whitney por atributo, PCA com e sem padronização e comparação de cinco
   cenários de regressão logística (validação cruzada estratificada, 5 dobras).
2. **Experimento 2 – Paradoxo de Simpson (dados sintéticos, 6.000 candidaturas).** Cenário fictício
   de seleção com dois departamentos; compara a taxa de aprovação agregada com a estratificada
   (razão de chances bruta × Mantel-Haenszel).
3. **Experimento 3 – Diabetes (442 pacientes).** Um único modelo Ridge (validação cruzada de 10 dobras)
   é avaliado separadamente por subgrupo (atributo `sex` codificado) para checar viés de desempenho.

## Principais resultados

| Achado | Resultado |
|---|---|
| Classes | 357 benignos (62,7%) × 212 malignos (37,3%); sem valores ausentes |
| Outliers | 171 amostras (30,1%) com ao menos um atributo fora dos limites de Tukey |
| Redundância | 21 dos 435 pares de atributos com \|r\| > 0,9 (ex.: raio × perímetro, r = 0,998) |
| PCA sem padronizar | PC1 explica 98,2% da variância, dominada por `worst area` – artefato de escala |
| PCA padronizado | PC1 = 44,3%, PC2 = 19,0%; 7 componentes para 90% da variância |
| Acurácia (LR, 30 atributos) | 95,4% sem padronização → **97,4%** padronizado |
| Simpson | Agregado: 53,8% (homens) × 27,7% (mulheres), OR = 3,03. Por departamento: OR = 0,91 e 0,97 (n.s.); Mantel-Haenszel = 0,93 |
| Diabetes por grupo | MAE 48,4 × 48,6; diferença de erro absoluto não significativa (p = 0,87) |

O artigo completo, com fundamentação teórica e discussão, está em `docs/artigo_tecnico.pdf`.

## Limitações

- O Experimento 2 usa dados **sintéticos**, construídos para ilustrar o fenômeno; não representa um processo real.
- No dataset Diabetes o atributo `sex` está padronizado e sem documentação oficial do sentido de cada valor,
  por isso os grupos são rotulados apenas como Grupo 1 e Grupo 2.
- A ausência de diferença significativa não prova ausência de viés: amostras pequenas têm baixo poder estatístico.

## Referências principais

- TUKEY, J. W. *Exploratory Data Analysis*. Addison-Wesley, 1977.
- BICKEL, P. J.; HAMMEL, E. A.; O'CONNELL, J. W. Sex bias in graduate admissions: data from Berkeley. *Science*, 187(4175), 1975.
- MEHRABI, N. et al. A survey on bias and fairness in machine learning. *ACM Computing Surveys*, 54(6), 2021.
- PEDREGOSA, F. et al. Scikit-learn: machine learning in Python. *JMLR*, 12, 2011.
