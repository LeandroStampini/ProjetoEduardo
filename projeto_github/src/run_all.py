"""Executa os três experimentos e grava results/resultados.json."""
import json
import exp1_cancer, exp2_simpson, exp3_diabetes
from estilo import RES

if __name__ == "__main__":
    out = {"exp1_cancer": exp1_cancer.main(),
           "exp2_simpson": exp2_simpson.main(),
           "exp3_diabetes": exp3_diabetes.main()}
    (RES / "resultados.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))
