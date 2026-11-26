"""Configurações visuais e caminhos compartilhados pelos experimentos."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

RAIZ = Path(__file__).resolve().parent.parent
FIG = RAIZ / "figures"
RES = RAIZ / "results"
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)

COR_A = "#1f6f8b"   # azul-petróleo
COR_B = "#e4572e"   # laranja
COR_C = "#7a7a7a"

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({"figure.dpi": 130, "savefig.dpi": 200,
                     "axes.titleweight": "bold", "axes.titlesize": 11})


def salvar(fig, nome):
    fig.tight_layout()
    fig.savefig(FIG / nome, bbox_inches="tight")
    plt.close(fig)
