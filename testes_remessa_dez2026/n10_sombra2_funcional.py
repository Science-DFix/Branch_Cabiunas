#!/usr/bin/env python3
"""N10 -- teste FUNCIONAL do modo sombra com as duas camadas (sombra-mancal/2: lenta da N5 + rápida da N7). Não mede
desempenho: isso foi a N5, a N7 e a N8 (v2.2 OU rápida: 7/7 nas 16 composições, +0,203 aviso falso/mês).

PRÉ-REGISTRO (10/12/2026)
  C0 pacote oficial intocado: cabiunas_inference.py e tc33003a_exemplo.py idênticos aos do 3a67aaa (sha256).
  C1 réplica: sobre a remessa inteira,
     C1a lenta = N5 (mc com |dif| < 1e-9 e mesmos NaN; alarme igual onde a N5 vigiava), como na N6;
     C1b rápida = artefato `rapido` da N7 (7e0c298e): alarme_rapido igual em TODOS os instantes, e sobe10, acima_ref e
         hs com |dif| < 1e-9 e mesmos NaN.
  C2 operação em janela: cortes semanais de 01/02/2025 a 21/11/2026, entrada = 60 d até o corte, reporta os 7 d
     finais; alarme lento e rápido reportados = os da série inteira em 100 % dos instantes.
  C3 CLI: CSV de 60 d com NGP_A -> código 0, série com 7 d, log com a coluna camada e sem duplicar em 2 execuções.
  C4 CSV sem NGP_A -> código 0, aviso de camada rápida INDISPONÍVEL, alarme_rapido todo falso, lenta igual à do C3.
  C5 log antigo da sombra-mancal/1 (sem a coluna camada) é aceito e os episódios dele viram camada "lenta".
  FUNCIONAL = C0 a C5.

Uso:
  python testes_remessa_dez2026/n10_sombra2_funcional.py --local ~/FRENTE_THALLYS/NOVOS_DADOS/levantamento
  python testes_remessa_dez2026/n10_sombra2_funcional.py --enqueue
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

NOME = "frente_thallys | N10 funcional da sombra do mancal com as duas camadas (sombra-mancal/2)"
TASK_N5, TASK_N7 = "c43a14a8e25347b6a37def2afe7568ae", "7e0c298e19df457e8f7b83f727d9dbcb"
BASE = "3a67aaa306b23683dc2c1dd077a830339485b123"
SAIDA = Path(tempfile.gettempdir()) / "n10_saida"


def igual(a, b):
    nan = bool((a.isna() == b.isna()).all())
    d = float((a - b).abs().max()) if (a.notna() & b.notna()).any() else 0.0
    return nan and d < 1e-9, dict(nan_iguais=nan, dif_max=d)


def cli(pk, csv, saida):
    p = subprocess.run([sys.executable, str(pk / "sombra_mancal.py"), "--csv", str(csv), "--dias", "7", "--saida",
                        str(saida)], capture_output=True, text=True, env={k: v for k, v in os.environ.items()
                                                                          if not k.startswith(("CLEARML_", "TRAINS_"))})
    return p


def executa(rm):
    import pandas as pd
    SAIDA.mkdir(parents=True, exist_ok=True)
    pk = AQUI.parent / "estrutura_pra_prod" / "Cabiunas" / "scripts"
    sys.path.insert(0, str(pk))
    import cabiunas_inference as ci
    import sombra_mancal as sm
    res = dict(insumos=dict(remessa=str(rm), task_n5=TASK_N5, task_n7=TASK_N7, lenta=sm.REGRA, rapida=sm.RAPIDA,
                            commit=subprocess.run(["git", "rev-parse", "HEAD"], cwd=AQUI, capture_output=True,
                                                  text=True).stdout.strip()))
    c0 = {}
    for f in ("cabiunas_inference.py", "tc33003a_exemplo.py"):
        orig = subprocess.run(["git", "show", f"{BASE}:estrutura_pra_prod/Cabiunas/scripts/{f}"], cwd=AQUI,
                              capture_output=True).stdout
        c0[f] = bool(orig) and hashlib.sha256(orig).hexdigest() == hashlib.sha256((pk / f).read_bytes()).hexdigest()
    res["C0"] = dict(ok=all(c0.values()), arquivos=c0)
    print("C0", res["C0"], flush=True)

    cols = [sm.REGRA["tag"], "RUNNING_A", "T5_AVG_A", sm.RAPIDA["tag_ngp"]]
    raw = pd.concat([pd.read_parquet(p, columns=cols) for p in sorted((rm / "interp_30s").glob("*.parquet"))]
                    ).sort_index().astype("float64")
    if raw.index.tz is None:
        raw.index = raw.index.tz_localize("UTC")
    g = ci.preparar_grade(raw)
    s = sm.serie_mancal(g).join(sm.serie_rapida(g))

    t5, t7 = Task.get_task(task_id=TASK_N5), Task.get_task(task_id=TASK_N7)
    mc5 = pd.read_parquet(t5.artifacts["mc"].get_local_copy())["mc"]
    al5 = pd.read_csv(t5.artifacts["serie_so_mancal"].get_local_copy(), index_col=0, parse_dates=True)
    al5.index = pd.to_datetime(al5.index, utc=True)
    ok_mc, d_mc = igual(s["mc"].reindex(mc5.index), mc5)
    v5 = al5["vigiado"].astype(bool)
    dif_al5 = int((s["alarme_mancal"].reindex(al5.index).fillna(False).astype(bool)[v5]
                   != al5["alarme"].astype(bool)[v5]).sum())
    r7 = pd.read_parquet(t7.artifacts["rapido"].get_local_copy())
    c1b = {}
    for col in ("sobe10", "acima_ref", "hs"):
        c1b[col] = igual(s[col].reindex(r7.index), r7[col])
    dif_al7 = int((s["alarme_rapido"].reindex(r7.index).fillna(False).astype(bool) != r7["alarme_rapido"].astype(bool)).sum())
    res["C1"] = dict(ok=ok_mc and dif_al5 == 0 and all(v[0] for v in c1b.values()) and dif_al7 == 0,
                     C1a=dict(mc=d_mc, alarme_pontos_dif=dif_al5, pontos=int(v5.sum())),
                     C1b=dict(alarme_pontos_dif=dif_al7, pontos=len(r7), **{k: v[1] for k, v in c1b.items()}))
    print("C1", res["C1"], flush=True)

    cortes = pd.date_range(pd.Timestamp("2025-02-01", tz="UTC"), raw.index[-1], freq="7D")
    dif, comp = {"alarme_mancal": 0, "alarme_rapido": 0}, 0
    for c in cortes:
        gw = ci.preparar_grade(raw.loc[c - pd.Timedelta(days=60):c])
        sw = sm.serie_mancal(gw).join(sm.serie_rapida(gw))
        rep = sw.loc[sw.index > c - pd.Timedelta(days=7)]
        for col in dif:
            dif[col] += int((rep[col] != s[col].reindex(rep.index).fillna(False)).sum())
        comp += len(rep)
    res["C2"] = dict(ok=not any(dif.values()), cortes=len(cortes), pontos_comparados=comp, pontos_diferentes=dif)
    print("C2", res["C2"], flush=True)

    fim = raw.index[-1]
    w = raw.loc[fim - pd.Timedelta(days=60):fim].rename_axis("timestamp")
    d3, d4, d5 = SAIDA / "c3", SAIDA / "c4", SAIDA / "c5"
    for d in (d3, d4, d5):
        d.mkdir(exist_ok=True)
    w.to_csv(d3 / "entrada.csv")
    rod = []
    for _ in range(2):
        p = cli(pk, d3 / "entrada.csv", d3)
        rod.append(dict(codigo=p.returncode, linhas_log=len(pd.read_csv(d3 / sm.LOG)), stdout=p.stdout[-1200:],
                        stderr=p.stderr[-1200:]))
    s3 = pd.read_csv(d3 / "tc33003a_sombra_mancal.csv", index_col=0, parse_dates=True)
    log3 = pd.read_csv(d3 / sm.LOG)
    span = (s3.index[-1] - s3.index[0]).total_seconds() / 3600
    res["C3"] = dict(ok=all(r["codigo"] == 0 for r in rod) and rod[0]["linhas_log"] == rod[1]["linhas_log"]
                     and 167.5 <= span <= 168.0 and "camada" in log3 and {"alarme_rapido", "alarme_sombra"} <= set(s3),
                     horas_serie=span, rodadas=rod)
    print("C3", {k: v for k, v in res["C3"].items() if k != "rodadas"}, flush=True)
    print(rod[-1]["stdout"], flush=True)

    w.drop(columns=[sm.RAPIDA["tag_ngp"]]).to_csv(d4 / "entrada.csv")
    p4 = cli(pk, d4 / "entrada.csv", d4)
    s4 = pd.read_csv(d4 / "tc33003a_sombra_mancal.csv", index_col=0, parse_dates=True)
    res["C4"] = dict(ok=p4.returncode == 0 and "INDISPON" in p4.stdout and not s4["alarme_rapido"].any()
                     and s4["alarme_mancal"].equals(s3["alarme_mancal"]), codigo=p4.returncode, stdout=p4.stdout[-800:])
    print("C4", {k: v for k, v in res["C4"].items() if k != "stdout"}, flush=True)

    w.to_csv(d5 / "entrada.csv")
    pd.DataFrame({"inicio": ["2026-11-01 00:00:00+00:00"], "fim": ["2026-11-01 02:00:00+00:00"],
                  "regra": ["sombra-mancal/1"], "gravado_em": ["2026-11-02T00:00:00Z"]}).to_csv(d5 / sm.LOG, index=False)
    p5 = cli(pk, d5 / "entrada.csv", d5)
    log5 = pd.read_csv(d5 / sm.LOG)
    velho = log5[log5["regra"] == "sombra-mancal/1"]
    res["C5"] = dict(ok=p5.returncode == 0 and len(velho) == 1 and (velho["camada"] == "lenta").all()
                     and len(log5) == len(log3) + 1, codigo=p5.returncode, linhas=len(log5))
    print("C5", res["C5"], flush=True)

    res["veredito"] = "FUNCIONAL" if all(res[k]["ok"] for k in ("C0", "C1", "C2", "C3", "C4", "C5")) else "FALHA"
    print("VEREDITO:", res["veredito"], flush=True)
    (SAIDA / "n10_resultado.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str))
    tk = Task.current_task()
    if tk is not None:
        tk.upload_artifact("n10_resultado", artifact_object=str(SAIDA / "n10_resultado.json"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enqueue", action="store_true")
    ap.add_argument("--local", help="pasta com interp_30s/ (roda local, sem Dataset)")
    ap.add_argument("--remessa", default=n1.DS_REMESSA)
    a = ap.parse_args()
    if a.local:
        executa(Path(a.local).expanduser())
        return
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
    from clearml import Dataset
    executa(Path(Dataset.get(dataset_id=a.remessa).get_local_copy()))


if __name__ == "__main__":
    raise SystemExit(main())
