#!/usr/bin/env python3
"""N7 -- hipótese única: um alarme RÁPIDO do mancal (subida em minutos) avisa os trips de mancal rápidos, que hoje só
têm o TAH ~1 min antes, a custo baixo de falso alarme. Partidas marcadas pelo NGP.

PRÉ-REGISTRO (07/12/2026, commitado antes de enviar)
Origem: exploração local de 07/12 (só desenvolvimento). Os trips de mancal rápidos (17/01/2024, 17/03 e 09/12/2025)
  sobem ~40 °C em ~20 min; a N5 (alarme lento) não os pega. Regra explorada em dev: sobe > 3 °C em 10 min E
  > ref + 5 °C E partida há >= 2 h pelo NGP -> 6/6 trips de mancal com 11-64 min, 0,71 FP/mês. ESCOLHIDA EM DEV
  (6 variantes): por isso aqui R é recalibrado CEGO em 2024 e só os demais números são fixados a priori.
Regra (grade de 2 min do pacote):
  ligado = NGP_A > 60 (sugestão do usuário; equivale à máscara em 99,996 %); hs = horas desde a última partida (NGP);
  ti  = TI_0305 com a máquina ligada e 0 < ti < 200 °C;
  ref = a MESMA referência da sombra do mancal (mediana de 7 d em regime, atrasada 1 h; sombra-mancal/1);
  condição = (ti - ti 10 min antes) > R  E  (ti - ref) > 5 °C  E  hs >= 2 h;  alarme = condição segurada 30 min.
  R = o MENOR valor de 1,0; 1,5; ...; 8,0 °C com no máximo 0,5 episódio/mês na CALIBRAÇÃO (10/01/2024-31/01/2025,
  máquina ligada, tirando [T-48 h, T+6 h] do trip de 17/01/2024). Fixos a priori: 10 min, 5 °C, 2 h, 30 min.
Integração avaliada: v2 OU mancal lento (N5, sombra-mancal/1) OU rápido. Sinais do v2 = N2 (task 6ba2e68e).
  Antecedência "real" = início do episódio do rápido que vai até o trip (termina a <= 10 min do trip).
CONTROLE: v2 sozinho = N2 (M-OFICIAL 5/8 FP 15; holdout 0/1 FP 4) E mancal lento = artefato da N5 (0 pontos dif.).
CRITÉRIO (decidido antes):
  D1 o rápido pega 17/03 e 09/12/2025 com antecedência real >= 5 min;
  D2 FP do rápido sozinho no M-OFICIAL <= 1,0/mês;
  D3 FP do combinado (v2 OU lento OU rápido) no M-OFICIAL <= 26 (N5: 20);
  H2 holdout: FP do rápido sozinho <= 1,0/mês E FP do combinado <= 6. (O holdout não tem trip rápido; o 01/09 é
     lento e já foi visto: H1 só informa.) 17/01/2024 está na calibração: só informa.
  PROMISSOR = D1, D2, D3 e H2 -> segunda camada da sombra (aviso de minutos), nunca produção direto.
  Falha em D1 -> a hipótese cai. Falha só em D2/D3/H2 -> custo alto nesta forma; discutir antes de qualquer variante.
Requisito de produção (anotar, não testa aqui): o CSV de entrada precisa trazer NGP_A.

Uso:
  python testes_remessa_dez2026/n7_mancal_rapido.py --enqueue
"""
from clearml import Task  # noqa: F401  (antes do argparse: o worker injeta argumentos por patch)
import argparse
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import n1_funcional_remessa as n1  # noqa: E402
from n2_linha_de_base import PERIODOS  # noqa: E402

NOME = "frente_thallys | N7 alarme rápido do mancal (subida em minutos, partida pelo NGP)"
TASK_N2 = "6ba2e68ea8274905b3d1113ccbea2894"
TASK_N5 = "c43a14a8e25347b6a37def2afe7568ae"
SAIDA = Path(tempfile.gettempdir()) / "n7_saida"
CALIB = ("2024-01-10", "2025-01-31 23:59:59")
RAPIDOS_DEV = ["2025-03-17", "2025-12-09"]
FIXOS = dict(janela_pontos=5, acima_ref_c=5.0, partida_h=2.0, segura_pontos=15, ngp_ligado=60.0,
             grade_R=[1.0 + 0.5 * i for i in range(15)], alvo_ep_mes=0.5)


def executa(ds_remessa):
    import numpy as np
    import pandas as pd
    from clearml import Dataset
    from regua.metricas import avalia, episodios_de_serie
    SAIDA.mkdir(parents=True, exist_ok=True)
    pk = AQUI.parent / "estrutura_pra_prod" / "Cabiunas" / "scripts"
    sys.path.insert(0, str(pk))
    import cabiunas_inference as ci
    import sombra_mancal as sm
    res = dict(insumos=dict(remessa=ds_remessa, task_n2=TASK_N2, task_n5=TASK_N5, fixos=FIXOS, commit=subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=AQUI, capture_output=True, text=True).stdout.strip()))

    # v2 (sinais da N2, prever sem alteração)
    t2 = Task.get_task(task_id=TASK_N2)
    proc = pd.read_parquet(t2.artifacts["sinais_bundles_novos"].get_local_copy())
    proc["mask"] = proc["mask"].astype(bool)
    proc["reset"] = proc["reset"].astype(bool)
    mz = t2.artifacts["modelos"].get_local_copy()
    mdir = Path(mz) if Path(mz).is_dir() else SAIDA / "modelos_n2"
    if not Path(mz).is_dir():
        zipfile.ZipFile(mz).extractall(mdir)
    det = json.loads(sorted(mdir.rglob("detector.json"))[-1].read_text())
    with contextlib.redirect_stdout(io.StringIO()):
        dec = ci.prever({"detector": det}, proc)
    s = pd.DataFrame({"alarme": dec["is_anomaly"].astype(int), "vigiado": dec["vigiado"].astype(int)})
    s = s.reindex(pd.date_range(s.index[0], s.index[-1], freq="2min"))
    al_v2, vig = s["alarme"].fillna(0).astype(bool), s["vigiado"].fillna(0).astype(bool)

    # grade da remessa
    rm = Path(Dataset.get(dataset_id=ds_remessa).get_local_copy())
    trips = sorted(ci.carregar_trips(rm / "registro_trips_utc.csv"))
    TI = sm.REGRA["tag"]
    raw = pd.concat([pd.read_parquet(p, columns=[TI, "RUNNING_A", "T5_AVG_A", "NGP_A"])
                     for p in sorted((rm / "interp_30s").glob("*.parquet"))]).sort_index().astype("float64")
    raw.index = raw.index.tz_localize("UTC")
    with contextlib.redirect_stdout(io.StringIO()):
        g = ci.preparar_grade(raw)
    g = g.asfreq(ci.GRID)

    # mancal lento (sombra-mancal/1) e conferência com a N5
    lento = sm.serie_mancal(g)
    t5 = Task.get_task(task_id=TASK_N5)
    a5 = pd.read_csv(t5.artifacts["serie_so_mancal"].get_local_copy(), index_col=0, parse_dates=True)
    a5.index = pd.to_datetime(a5.index, utc=True)
    v5 = a5["vigiado"].astype(bool)
    dif5 = int((lento["alarme_mancal"].reindex(a5.index).fillna(False).astype(bool)[v5] != a5["alarme"].astype(bool)[v5]).sum())
    al_lento = lento["alarme_mancal"].reindex(al_v2.index).fillna(False).astype(bool) & vig

    # rápido
    _, estavel, _, _ = ci._mascara(g)
    estavel = estavel.reindex(g.index).fillna(False).astype(bool)
    lo, hi = sm.REGRA["faixa_c"]
    ti_e = g[TI].where(estavel & (g[TI] > lo) & (g[TI] < hi))
    ref = ti_e.rolling(f"{sm.REGRA['ref_dias']}D", min_periods=sm.REGRA["ref_min_pontos"]).median().shift(
        sm.REGRA["atraso_pontos"])
    lig = (g["NGP_A"] > FIXOS["ngp_ligado"]).fillna(False)
    partida = lig & ~lig.shift(fill_value=False)
    t0 = pd.Series(g.index, index=g.index).where(partida).ffill()
    hs = ((g.index - t0).dt.total_seconds() / 3600).where(lig)
    ti = g[TI].where(lig & (g[TI] > lo) & (g[TI] < hi))
    sobe = ti - ti.shift(FIXOS["janela_pontos"])
    base = ((ti - ref) > FIXOS["acima_ref_c"]) & (hs >= FIXOS["partida_h"])

    def rapido(R):
        c = ((sobe > R) & base).astype(float)
        return c.rolling(FIXOS["segura_pontos"], min_periods=1).max() > 0

    cal = slice(pd.Timestamp(CALIB[0], tz="UTC"), pd.Timestamp(CALIB[1], tz="UTC"))
    fora = pd.Series(True, index=g.index)
    for t in trips:
        fora[(g.index >= t - pd.Timedelta("48h")) & (g.index <= t + pd.Timedelta("6h"))] = False
    meses = float((lig & fora).loc[cal].sum()) * 2 / 60 / 730
    grade = {R: len(episodios_de_serie((rapido(R) & fora).loc[cal])) / meses for R in FIXOS["grade_R"]}
    ok = [R for R, x in grade.items() if x <= FIXOS["alvo_ep_mes"]]
    R = min(ok) if ok else max(FIXOS["grade_R"])
    res["calibracao"] = dict(R=R, ep_mes_no_R=grade[R], meses_ligados=meses, grade=grade)
    print("CALIBRAÇÃO: R =", R, "°C em 10 min ->", round(grade[R], 3), "ep/mês em", round(meses, 1), "meses", flush=True)
    al_rap = rapido(R).reindex(al_v2.index).fillna(False).astype(bool)
    pd.DataFrame({"sobe10": sobe, "acima_ref": ti - ref, "hs": hs, "alarme_rapido": rapido(R)}).to_parquet(
        SAIDA / "rapido.parquet")

    def mede(al, rotulo):
        pd.DataFrame({"alarme": al.astype(int), "vigiado": vig.astype(int)}).rename_axis("ts").to_csv(
            SAIDA / f"serie_{rotulo}.csv.gz")
        out = {}
        for nome, (ini, fim, excl) in PERIODOS.items():
            T = [t for t in trips if str(t.date()) not in excl]
            r = avalia(al, vig, T, inicio_periodo=pd.Timestamp(ini, tz="UTC"),
                       fim_periodo=pd.Timestamp(fim, tz="UTC") if fim else None)
            out[nome] = dict(r.linha(), perdidos=[k[:10] for k, v in r.por_evento.items() if not v["det"]],
                             detectados=[k[:10] for k, v in r.por_evento.items() if v["det"]], por_evento=r.por_evento)
            print(rotulo, nome, r.linha(), "perdidos", out[nome]["perdidos"], flush=True)
        return out

    ctl = mede(al_v2, "controle_v2")
    c_of, c_ho = ctl["M-OFICIAL"], ctl["M-HOLDOUT"]
    res["controle"] = dict(ok=(c_of["det"] == "5/8" and c_of["fp"] == 15 and c_ho["det"] == "0/1" and c_ho["fp"] == 4
                               and dif5 == 0), lento_pontos_dif_N5=dif5)
    print("CONTROLE (v2 = N2 e lento = N5?):", res["controle"], flush=True)
    so = mede(al_rap, "so_rapido")
    lr = mede(al_lento | al_rap, "lento_ou_rapido")
    tudo = mede(al_v2 | al_lento | al_rap, "v2_lento_rapido")
    res["so_rapido"], res["lento_ou_rapido"], res["medidas"] = so, lr, tudo

    # antecedência real do rápido: episódio que termina a <= 10 min do trip
    eps = episodios_de_serie(rapido(R))
    real = {}
    for t in trips:
        e = [(a, b) for a, b in eps if a <= t and b >= t - pd.Timedelta("10min") and a >= t - pd.Timedelta("6h")]
        real[str(t)[:10]] = round((t - e[0][0]).total_seconds() / 60, 1) if e else None
    res["antecedencia_real_min"] = real
    print("ANTECEDÊNCIA REAL DO RÁPIDO (min):", real, flush=True)

    def mes(o):
        return o["fp"] / (o["horas_vig"] / 730) if o["horas_vig"] else float("inf")
    crit = dict(D1=all((real.get(d) or 0) >= 5 for d in RAPIDOS_DEV),
                D2=mes(so["M-OFICIAL"]) <= 1.0,
                D3=tudo["M-OFICIAL"]["fp"] <= 26,
                H2=mes(so["M-HOLDOUT"]) <= 1.0 and tudo["M-HOLDOUT"]["fp"] <= 6)
    res["criterios"] = crit
    res["informativo"] = {"2024-01-17_calibracao": real.get("2024-01-17"), "2026-09-01_visto": real.get("2026-09-01")}
    res["veredito"] = ("CONTROLE FALHOU" if not res["controle"]["ok"] else
                       "PROMISSOR (segunda camada da sombra)" if all(crit.values()) else
                       "CAI (não avisa os rápidos)" if not crit["D1"] else "CUSTO ALTO (D1 ok)")
    print("CRITÉRIOS:", crit, "| informativo:", res["informativo"], "| VEREDITO:", res["veredito"], flush=True)
    (SAIDA / "n7_resultado.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str))
    tk = Task.current_task()
    if tk is not None:
        tk.upload_artifact("n7_resultado", artifact_object=str(SAIDA / "n7_resultado.json"))
        tk.upload_artifact("rapido", artifact_object=str(SAIDA / "rapido.parquet"))
        for rot in ("so_rapido", "lento_ou_rapido", "v2_lento_rapido"):
            tk.upload_artifact(f"serie_{rot}", artifact_object=str(SAIDA / f"serie_{rot}.csv.gz"))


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
    main()
