#!/usr/bin/env python3
"""N6 -- teste FUNCIONAL do modo sombra do mancal (scripts/sombra_mancal.py). Não mede desempenho: isso foi a N5.

PRÉ-REGISTRO (07/12/2026)
  C0 pacote oficial intocado: cabiunas_inference.py e tc33003a_exemplo.py idênticos aos do 3a67aaa (sha256).
  C1 réplica da N5: a sombra sobre a remessa inteira dá o MESMO mc (|dif| < 1e-9, mesmos NaN) e o MESMO alarme
     do artefato `serie_so_mancal` da task N5 c43a14a8 (onde a N5 vigiava).
  C2 operação em janela, como em produção: cortes semanais de 01/02/2025 a 21/11/2026, entrada = 60 d até o corte,
     reporta os 7 d finais; o alarme reportado tem de bater 100 % com o da série inteira (causalidade da regra).
  C3 CLI de ponta a ponta: CSV de 60 d (até o fim da remessa) -> `sombra_mancal.py` roda (código 0), a série tem os
     7 d finais, e duas execuções seguidas não duplicam o log.
  FUNCIONAL = C0 e C1 e C2 e C3.

Uso:
  python testes_remessa_dez2026/n6_sombra_funcional.py --enqueue
"""
from clearml import Task  # noqa: F401  (antes do argparse: o worker injeta argumentos por patch)
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import n1_funcional_remessa as n1  # noqa: E402

NOME = "frente_thallys | N6 funcional do modo sombra do mancal"
TASK_N5 = "c43a14a8e25347b6a37def2afe7568ae"
BASE = "3a67aaa306b23683dc2c1dd077a830339485b123"
SAIDA = Path(tempfile.gettempdir()) / "n6_saida"


def executa(ds_remessa):
    import numpy as np
    import pandas as pd
    from clearml import Dataset
    SAIDA.mkdir(parents=True, exist_ok=True)
    pk = AQUI.parent / "estrutura_pra_prod" / "Cabiunas" / "scripts"
    sys.path.insert(0, str(pk))
    import cabiunas_inference as ci
    import sombra_mancal as sm
    res = dict(insumos=dict(remessa=ds_remessa, task_n5=TASK_N5, regra=sm.REGRA, commit=subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=AQUI, capture_output=True, text=True).stdout.strip()))

    # C0
    c0 = {}
    for f in ("cabiunas_inference.py", "tc33003a_exemplo.py"):
        orig = subprocess.run(["git", "show", f"{BASE}:estrutura_pra_prod/Cabiunas/scripts/{f}"], cwd=AQUI,
                              capture_output=True).stdout
        c0[f] = bool(orig) and hashlib.sha256(orig).hexdigest() == hashlib.sha256((pk / f).read_bytes()).hexdigest()
    res["C0"] = dict(ok=all(c0.values()), arquivos=c0)
    print("C0", res["C0"], flush=True)

    # C1
    rm = Path(Dataset.get(dataset_id=ds_remessa).get_local_copy())
    cols = [sm.REGRA["tag"], "RUNNING_A", "T5_AVG_A"]
    raw = pd.concat([pd.read_parquet(p, columns=cols) for p in sorted((rm / "interp_30s").glob("*.parquet"))]
                    ).sort_index().astype("float64")
    raw.index = raw.index.tz_localize("UTC")
    s = sm.serie_mancal(ci.preparar_grade(raw))
    t5 = Task.get_task(task_id=TASK_N5)
    mc5 = pd.read_parquet(t5.artifacts["mc"].get_local_copy())["mc"]
    al5 = pd.read_csv(t5.artifacts["serie_so_mancal"].get_local_copy(), index_col=0, parse_dates=True)
    al5.index = pd.to_datetime(al5.index, utc=True)
    a, b = s["mc"].reindex(mc5.index), mc5
    nan_ok = bool((a.isna() == b.isna()).all())
    dif = float((a - b).abs().max())
    v5 = al5["vigiado"].astype(bool)
    x = s["alarme_mancal"].reindex(al5.index).fillna(False).astype(bool)
    dif_al = int((x[v5] != al5["alarme"].astype(bool)[v5]).sum())
    res["C1"] = dict(ok=nan_ok and dif < 1e-9 and dif_al == 0, mc_nan_iguais=nan_ok, mc_dif_max=dif,
                     alarme_pontos_diferentes=dif_al, pontos_comparados=int(v5.sum()))
    print("C1", res["C1"], flush=True)

    # C2
    cortes = pd.date_range(pd.Timestamp("2025-02-01", tz="UTC"), raw.index[-1], freq="7D")
    dif_c2, comp = 0, 0
    for c in cortes:
        w = raw.loc[c - pd.Timedelta(days=60):c]
        sw = sm.serie_mancal(ci.preparar_grade(w))
        rep = sw.loc[sw.index > c - pd.Timedelta(days=7), "alarme_mancal"]
        ref = s["alarme_mancal"].reindex(rep.index).fillna(False)
        dif_c2 += int((rep != ref).sum())
        comp += len(rep)
    res["C2"] = dict(ok=dif_c2 == 0, cortes=len(cortes), pontos_comparados=comp, pontos_diferentes=dif_c2)
    print("C2", res["C2"], flush=True)

    # C3
    fim = raw.index[-1]
    csv = SAIDA / "entrada_60d.csv"
    raw.loc[fim - pd.Timedelta(days=60):fim].rename_axis("timestamp").to_csv(csv)
    rodadas = []
    for _ in range(2):
        p = subprocess.run([sys.executable, str(pk / "sombra_mancal.py"), "--csv", str(csv), "--dias", "7",
                            "--saida", str(SAIDA)], capture_output=True, text=True)
        log = pd.read_csv(SAIDA / sm.LOG)
        rodadas.append(dict(codigo=p.returncode, linhas_log=len(log), stdout=p.stdout[-1500:], stderr=p.stderr[-1500:]))
    serie = pd.read_csv(SAIDA / "tc33003a_sombra_mancal.csv", index_col=0, parse_dates=True)
    span_h = (serie.index[-1] - serie.index[0]).total_seconds() / 3600
    res["C3"] = dict(ok=all(r["codigo"] == 0 for r in rodadas) and rodadas[0]["linhas_log"] == rodadas[1]["linhas_log"]
                     and 167.5 <= span_h <= 168.0, horas_serie=span_h, rodadas=rodadas)
    print("C3", {k: v for k, v in res["C3"].items() if k != "rodadas"}, flush=True)
    print(rodadas[-1]["stdout"], flush=True)

    res["veredito"] = "FUNCIONAL" if all(res[k]["ok"] for k in ("C0", "C1", "C2", "C3")) else "FALHA"
    print("VEREDITO:", res["veredito"], flush=True)
    (SAIDA / "n6_resultado.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str))
    tk = Task.current_task()
    if tk is not None:
        tk.upload_artifact("n6_resultado", artifact_object=str(SAIDA / "n6_resultado.json"))
        tk.upload_artifact("sombra_serie_remessa", artifact_object=s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enqueue", action="store_true")
    ap.add_argument("--remessa", default=n1.DS_REMESSA)
    a = ap.parse_args()
    if a.enqueue:
        t = Task.init(project_name="TesteMLCab", task_name=NOME)
        t.set_base_docker("python:3.12-slim", docker_setup_bash_script=["apt-get update -qq", "apt-get install -y -qq libgomp1"])
        t.set_packages(n1.PACOTES + ["scipy"])
        t.set_parameters({"General/remessa": a.remessa})
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=AQUI, text=True).strip()
        t.set_script(repository="git@github.com:Science-DFix/Branch_Cabiunas.git",
                     branch="pacote-oficial/respostas-engenharia", commit=commit)
        t.execute_remotely(queue_name="default")
    if os.environ.get("CLEARML_TASK_ID"):
        tk = Task.init(project_name="TesteMLCab", task_name=NOME)
        a.remessa = tk.get_parameter("General/remessa") or a.remessa
    executa(a.remessa)


if __name__ == "__main__":
    raise SystemExit(main())
