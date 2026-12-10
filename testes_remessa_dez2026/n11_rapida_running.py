#!/usr/bin/env python3
"""N11 -- a camada rápida da sombra com RUNNING_A no lugar de NGP_A (candidata a sombra-mancal/3).

POR QUÊ (10/12/2026)
  A camada rápida (N7, sombra-mancal/2) usa NGP_A > 60 para "ligada" e para contar as horas desde a partida. O NGP_A
  NÃO está no CSV oficial de 38 tags (`data_..._raw.csv`): pelo export oficial a camada rápida rodaria sempre
  "indisponível". Na remessa, RUNNING_A > 0,5 e NGP_A > 60 concordam em 100 % dos instantes com os dois medidos
  (30 instantes discordam, todos de um passo de 2 min, em borda de partida/parada). JÁ VISTO: essa concordância e só ela;
  nenhum alarme da variante foi calculado antes deste pré-registro.

VARIANTE (a única mudança)
  lig = RUNNING_A > 0,5 (NaN = desligada), no lugar de NGP_A > 60. Partida, hs, janela de 10 min, +4,0 °C, +5 °C sobre a
  referência, hs >= 2 h e retenção de 30 min ficam iguais.

PRÉ-REGISTRO
  C0 controle: a regra atual (NGP_A), recalculada aqui, = artefato `rapido` da N7 (7e0c298e) em todos os instantes.
  C1 equivalência ponto a ponto: alarme rápido da variante difere do da N7 em <= 0,01 % dos instantes da remessa.
  C2 equivalência por episódio: mesmo número de episódios; cada episódio da N7 tem um da variante com início e fim a
     <= 4 min (2 passos), e vice-versa.
  C3 equivalência na régua de trips (janela [T-48 h, T], os 10 trips do registro): mesmos trips detectados, antecedência
     a <= 0,1 h; mesmo número de avisos sem trip (avisos = episódios a < 48 h fundidos).
  DECISÃO: C0 e C1 e C2 e C3 -> EQUIVALENTE: a sombra-mancal/3 troca NGP_A por RUNNING_A e passa a rodar com o CSV
  oficial de 38 tags. C0 falha -> INVÁLIDO. Senão -> NÃO EQUIVALENTE: fica o NGP_A e o pedido de incluí-lo no export.

Uso:
  python testes_remessa_dez2026/n11_rapida_running.py --local ~/FRENTE_THALLYS/NOVOS_DADOS/levantamento
  python testes_remessa_dez2026/n11_rapida_running.py --enqueue
"""
from clearml import Task  # noqa: F401  (antes do argparse: o worker injeta argumentos por patch)
import argparse
import os
import subprocess
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
PK = AQUI.parent / "estrutura_pra_prod" / "Cabiunas" / "scripts"
sys.path.insert(0, str(PK))
import cabiunas_inference as ci  # noqa: E402
import sombra_mancal as sm  # noqa: E402

TASK_N7 = "7e0c298e19df457e8f7b83f727d9dbcb"
NGP, NGP_LIGADO = "NGP_A", 60.0          # a regra da N7 (sombra-mancal/2); o pacote já está na /3
NOME = "frente_thallys | N11 camada rápida com RUNNING_A no lugar de NGP_A (sombra-mancal/3)"
JANELA = pd.Timedelta(hours=48)


def rapida(g, lig):
    """Cópia de sm.serie_rapida com o critério de 'ligada' como argumento (a variante não toca o pacote)."""
    tag = sm.REGRA["tag"]
    g = g.asfreq(ci.GRID)
    lig = lig.reindex(g.index).fillna(False).astype(bool)
    _, estavel, _, _ = ci._mascara(g)
    estavel = estavel.reindex(g.index).fillna(False).astype(bool)
    lo, hi = sm.REGRA["faixa_c"]
    ti_e = g[tag].where(estavel & (g[tag] > lo) & (g[tag] < hi))
    ref = ti_e.rolling(f"{sm.REGRA['ref_dias']}D", min_periods=sm.REGRA["ref_min_pontos"]).median().shift(sm.REGRA["atraso_pontos"])
    partida = lig & ~lig.shift(fill_value=False)
    t0 = pd.Series(g.index, index=g.index).where(partida).ffill()
    hs = ((g.index - t0).dt.total_seconds() / 3600).where(lig)
    ti = g[tag].where(lig & (g[tag] > lo) & (g[tag] < hi))
    sobe = ti - ti.shift(sm.RAPIDA["janela_pontos"])
    cond = (sobe > sm.RAPIDA["sobe_c"]) & ((ti - ref) > sm.RAPIDA["acima_ref_c"]) & (hs >= sm.RAPIDA["partida_h"])
    return cond.astype(float).rolling(sm.RAPIDA["segura_pontos"], min_periods=1).max() > 0


def episodios(a):
    a = a.fillna(False).astype(bool)
    ini = a & ~a.shift(fill_value=False)
    fim = a & ~a.shift(-1, fill_value=False)
    return list(zip(a.index[ini], a.index[fim]))


def casa(e1, e2, tol=pd.Timedelta(minutes=4)):
    return all(any(abs(a - c) <= tol and abs(b - d) <= tol for c, d in e2) for a, b in e1)


def regua(eps, trips):
    lead = {}
    for t in trips:
        dentro = [a for a, b in eps if b >= t - JANELA and a <= t]
        lead[str(t)] = round((t - max(min(dentro), t - JANELA)).total_seconds() / 3600, 2) if dentro else None
    av = []
    for a, b in eps:
        if av and a - av[-1][1] < JANELA:
            av[-1] = (av[-1][0], b)
        else:
            av.append((a, b))
    falsos = sum(not any(a <= t and b >= t - JANELA for t in trips) for a, b in av)
    return lead, falsos


def executa(rm, saida):
    cols = [sm.REGRA["tag"], NGP, "RUNNING_A", "T5_AVG_A"]          # só o que a camada rápida lê
    raw = pd.concat([pd.read_parquet(p, columns=cols) for p in sorted((rm / "interp_30s").glob("*.parquet"))]).sort_index().astype("float64")
    g = ci.preparar_grade(raw).asfreq(ci.GRID)
    if g.index.tz is None:                                                    # a remessa vem em UTC sem fuso
        g.index = g.index.tz_localize("UTC")
    r7 = pd.read_parquet(Task.get_task(task_id=TASK_N7).artifacts["rapido"].get_local_copy())["alarme_rapido"].astype(bool)
    idx = r7.index
    atual = rapida(g, g[NGP] > NGP_LIGADO).reindex(idx).fillna(False)
    var = rapida(g, g["RUNNING_A"] > 0.5).reindex(idx).fillna(False)
    res = {}
    res["C0"] = dict(ok=int((atual != r7).sum()) == 0, pontos_dif=int((atual != r7).sum()), pontos=len(idx))
    d = int((var != r7).sum())
    res["C1"] = dict(ok=d <= 1e-4 * len(idx), pontos_dif=d, fracao=d / len(idx))
    e7, ev = episodios(r7), episodios(var)
    res["C2"] = dict(ok=len(e7) == len(ev) and casa(e7, ev) and casa(ev, e7), episodios_n7=len(e7), episodios_var=len(ev),
                     so_n7=[(str(x), str(y)) for x, y in e7 if not casa([(x, y)], ev)],
                     so_var=[(str(x), str(y)) for x, y in ev if not casa([(x, y)], e7)])
    trips = list(pd.to_datetime(pd.read_csv(AQUI / "registro_trips_utc.csv")["evento"], utc=True))
    l7, f7 = regua(e7, trips)
    lv, fv = regua(ev, trips)
    mesmo = all((l7[k] is None) == (lv[k] is None) and (l7[k] is None or abs(l7[k] - lv[k]) <= 0.1) for k in l7)
    res["C3"] = dict(ok=mesmo and f7 == fv, lead_n7=l7, lead_var=lv, falsos_n7=f7, falsos_var=fv)
    ok = {k: v["ok"] for k, v in res.items()}
    res["veredito"] = ("INVÁLIDO" if not ok["C0"] else "EQUIVALENTE" if all(ok.values()) else "NÃO EQUIVALENTE")
    for k, v in res.items():
        print(k, v, flush=True)
    Path(saida).write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str))
    return res


def main():
    sys.path.insert(0, str(AQUI))
    import n1_funcional_remessa as n1
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", help="pasta com interp_30s/ (roda local, sem Dataset)")
    ap.add_argument("--enqueue", action="store_true")
    ap.add_argument("--remessa", default=n1.DS_REMESSA)
    ap.add_argument("--saida", default=str(AQUI / "n11_resultado.json"))
    a = ap.parse_args()
    if a.local:
        executa(Path(a.local).expanduser(), a.saida)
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
        saida = "/tmp/n11_resultado.json"
        executa(Path(Dataset.get(dataset_id=a.remessa).get_local_copy()), saida)
        tk.upload_artifact("n11_resultado", artifact_object=saida)


if __name__ == "__main__":
    raise SystemExit(main())
