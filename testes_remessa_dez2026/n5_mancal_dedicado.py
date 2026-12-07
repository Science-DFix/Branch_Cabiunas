#!/usr/bin/env python3
"""N5 -- hipótese única: um alarme DEDICADO à temperatura do mancal radial LNA do compressor (TI_0305) antecipa os
trips de mancal que o v2 perde.

PRÉ-REGISTRO (07/12/2026, commitado antes de enviar)
Origem: classificação dos trips (07/12, local, tabela de alarmes + TI_0305). 7 de 10 trips são de mancal
  (TAHH_6240305; o 29/04/2025 terminou em extinção de chama com o mancal a 124,8 °C). Os rápidos (~0,3 h de subida:
  17/03 e 09/12/2025) o v2 já pega ou são impossíveis; os LENTOS ficaram acima de base+5 °C por 13 h (08/04, pego),
  5,5 h (11/04, perdido), 18 h (29/04, perdido) e 5,9 h (01/09/2026, perdido). No v2, o TI_0305 entra no canal t junto
  com outras temperaturas e o voto exige sp ou vb no nível B: uma subida só do mancal não vota.
Canal mc (°C, causal; nada escolhido olhando os trips):
  ti = TI_0305 na grade de 2 min do pacote, só em regime estável (máscara do pacote) e em 0 < ti < 200 °C (há leituras
  de 400-871 °C sem sentido); ref = mediana móvel de 7 d de ti (mín. 12 h de dado), atrasada 1 h;
  mc = mediana móvel de 10 min de ti - ref.
Alarme do mancal: mc > L por 30 min seguidos (15 pontos); depois de aceso, segura 2 h (une oscilação em um episódio);
  só onde o pacote vigia. L = o MENOR valor da grade 3,0; 3,5; ...; 25,0 °C com no máximo 0,5 episódio/mês na
  CALIBRAÇÃO (10/01/2024-31/01/2025, antes de todo período avaliado), tirando [T-48 h, T+6 h] do trip de 17/01/2024.
Integração: alarme final = alarme do v2 (série da N2, `prever` do pacote, sem alteração) OU alarme do mancal. Os
  sinais do v2 são os da N2 (artefato `sinais_bundles_novos` da task 6ba2e68e). Régua = regua/metricas.py.
CONTROLE: só o v2 tem de dar IDÊNTICO à N2: M-OFICIAL 5/8 FP 15; M-HOLDOUT 0/1 FP 4.
CRITÉRIO (decidido antes):
  Desenvolvimento (02/2025-04/2026; CIRCULAR: a hipótese saiu destes trips, e os lentos são todos de abr/2025, quase
  um episódio só de desgaste):
    D1 não perde trip que a N2 pega (automático com o OU; conferido mesmo assim);
    D2 FP no M-OFICIAL <= 22 (1,5 x 15);
    D3 o mancal sozinho pega 11/04 E 29/04/2025 com antecedência >= 1 h.
  Holdout (01/05/2026 em diante). ATENÇÃO: CONTAMINADO para esta hipótese -- o TI_0305 no 01/09/2026 foi olhado na
  classificação de 07/12. H1 só informa, não valida:
    H1 (informativo) pega o 01/09/2026 com antecedência >= 1 h;
    H2 FP no holdout <= 6 (4 da N2 + 2). Os FP do holdout não foram olhados no TI_0305: H2 vale.
  PROMISSOR = D1, D2, D3 e H2 -> candidato a MODO SOMBRA (esperar trips novos de mancal); nunca produção direto.
  Falha em D3 -> nem no desenvolvimento o canal dedicado pega os lentos com a calibração cega: a hipótese cai.
  Falha em D2/H2 com D3 ok -> custo alto nesta forma; registrar e discutir antes de qualquer variante.

Uso:
  python testes_remessa_dez2026/n5_mancal_dedicado.py --enqueue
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

NOME = "frente_thallys | N5 alarme dedicado do mancal TI_0305 (hipótese única)"
TASK_N2 = "6ba2e68ea8274905b3d1113ccbea2894"
SAIDA = Path(tempfile.gettempdir()) / "n5_saida"
CALIB = ("2024-01-10", "2025-01-31 23:59:59")
TI = "954005_624_TI_0305"
DEV_DETECTADOS_N2 = ["2025-02-27", "2025-03-17", "2025-04-08", "2025-12-09", "2026-02-26"]
LENTOS_DEV = ["2025-04-11", "2025-04-29"]
ALVO_EP_MES = 0.5


def executa(ds_remessa):
    import numpy as np
    import pandas as pd
    from clearml import Dataset
    from regua.metricas import avalia, episodios_de_serie
    SAIDA.mkdir(parents=True, exist_ok=True)
    pk = AQUI.parent / "estrutura_pra_prod" / "Cabiunas"
    sys.path.insert(0, str(pk / "scripts"))
    import cabiunas_inference as ci
    res = dict(insumos=dict(remessa=ds_remessa, task_n2=TASK_N2, commit=subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=AQUI, capture_output=True, text=True).stdout.strip()))
    t2 = Task.get_task(task_id=TASK_N2)
    proc = pd.read_parquet(t2.artifacts["sinais_bundles_novos"].get_local_copy())
    proc["mask"] = proc["mask"].astype(bool)
    proc["reset"] = proc["reset"].astype(bool)
    mz = t2.artifacts["modelos"].get_local_copy()
    mdir = Path(mz) if Path(mz).is_dir() else SAIDA / "modelos_n2"
    if not Path(mz).is_dir():
        zipfile.ZipFile(mz).extractall(mdir)
    dets = sorted(mdir.rglob("detector.json"))
    det = json.loads(dets[-1].read_text())
    res["detector_de"] = str(dets[-1].parent.name)

    rm = Path(Dataset.get(dataset_id=ds_remessa).get_local_copy())
    trips = sorted(ci.carregar_trips(rm / "registro_trips_utc.csv"))
    raw = pd.concat([pd.read_parquet(p, columns=[TI, "RUNNING_A", "T5_AVG_A"])
                     for p in sorted((rm / "interp_30s").glob("*.parquet"))]).sort_index().astype("float64")
    raw.index = raw.index.tz_localize("UTC")
    with contextlib.redirect_stdout(io.StringIO()):
        g = ci.preparar_grade(raw)
    _, estavel, _, _ = ci._mascara(g)
    g = g.asfreq("2min")
    estavel = estavel.reindex(g.index).fillna(False).astype(bool)
    ti = g[TI].where(estavel & (g[TI] > 0) & (g[TI] < 200))
    ref = ti.rolling("7D", min_periods=360).median().shift(30)          # 30 x 2 min = 1 h de atraso
    mc = ti.rolling("10min", min_periods=3).median() - ref
    mc.to_frame("mc").to_parquet(SAIDA / "mc.parquet")

    def alarme_mancal(L):
        acima = (mc > L).astype(float)                                    # NaN -> 0
        sust = acima.rolling(15, min_periods=15).min().fillna(0) > 0      # 30 min seguidos
        return (sust.astype(float).rolling(60, min_periods=1).max() > 0)   # segura 2 h

    # calibração cega de L: só taxa de episódios em 2024, fora da janela do trip de 17/01/2024
    cal = slice(pd.Timestamp(CALIB[0], tz="UTC"), pd.Timestamp(CALIB[1], tz="UTC"))
    fora = pd.Series(True, index=g.index)
    for t in trips:
        fora[(g.index >= t - pd.Timedelta("48h")) & (g.index <= t + pd.Timedelta("6h"))] = False
    vig_cal = (estavel & fora).loc[cal]
    meses = float(vig_cal.sum()) * 2 / 60 / 730
    grade = {}
    for L in np.arange(3.0, 25.01, 0.5):
        al = (alarme_mancal(L) & estavel & fora).loc[cal]
        grade[float(L)] = len(episodios_de_serie(al)) / meses
    ok = [L for L, r in grade.items() if r <= ALVO_EP_MES]
    L = min(ok) if ok else 25.0
    res["calibracao"] = dict(L=L, ep_mes_no_L=grade[L], meses_vigiados=meses, grade=grade, alvo=ALVO_EP_MES)
    print("CALIBRAÇÃO: L =", L, "°C ->", round(grade[L], 3), "ep/mês em", round(meses, 1), "meses", flush=True)
    am = alarme_mancal(L)

    # série do v2 (sem alteração) e a régua
    with contextlib.redirect_stdout(io.StringIO()):
        dec = ci.prever({"detector": det}, proc)
    s = pd.DataFrame({"alarme": dec["is_anomaly"].astype(int), "vigiado": dec["vigiado"].astype(int)})
    s = s.reindex(pd.date_range(s.index[0], s.index[-1], freq="2min"))
    al_v2, vig = s["alarme"].fillna(0).astype(bool), s["vigiado"].fillna(0).astype(bool)
    al_mc = am.reindex(al_v2.index).fillna(False).astype(bool) & vig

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
        out["episodios_holdout"] = [dict(ini=str(a), fim=str(b)) for a, b in episodios_de_serie(al)
                                    if a >= pd.Timestamp("2026-05-01", tz="UTC")]
        return out

    ctl = mede(al_v2, "controle_v2")
    c_of, c_ho = ctl["M-OFICIAL"], ctl["M-HOLDOUT"]
    res["controle"] = dict(ok=(c_of["det"] == "5/8" and c_of["fp"] == 15 and c_ho["det"] == "0/1" and c_ho["fp"] == 4),
                           M_OFICIAL=c_of, M_HOLDOUT=c_ho)
    print("CONTROLE (= N2?):", res["controle"]["ok"], flush=True)
    so = mede(al_mc, "so_mancal")
    ou = mede(al_v2 | al_mc, "v2_ou_mancal")
    res["so_mancal"], res["medidas"] = so, ou

    # antecedência por trip, do mancal sozinho e do mc máximo nas 48 h
    lead = {}
    for t in trips:
        ev = so["M-TUDO"]["por_evento"].get(str(t), {})
        jan = mc[t - pd.Timedelta("48h"):t]
        lead[str(t)[:10]] = dict(det=ev.get("det"), lead_h=ev.get("lead_h"),
                                 mc_max=None if jan.dropna().empty else round(float(jan.max()), 1))
    res["mancal_por_trip"] = lead
    print("MANCAL POR TRIP:", lead, flush=True)

    of, ho = ou["M-OFICIAL"], ou["M-HOLDOUT"]

    def pega(d, h=1.0):
        x = lead.get(d, {})
        return bool(x.get("det")) and (x.get("lead_h") or 0) >= h
    crit = dict(D1=all(d in of["detectados"] for d in DEV_DETECTADOS_N2), D2=of["fp"] <= 22,
                D3=all(pega(d) for d in LENTOS_DEV), H2=ho["fp"] <= 6)
    res["criterios"] = crit
    res["H1_informativo_contaminado"] = pega("2026-09-01")
    res["veredito"] = ("CONTROLE FALHOU" if not res["controle"]["ok"] else
                       "PROMISSOR (modo sombra)" if all(crit.values()) else
                       "CAI (não pega os lentos com calibração cega)" if not crit["D3"] else "CUSTO ALTO (D3 ok)")
    print("CRITÉRIOS:", crit, "| H1 (informativo, contaminado):", res["H1_informativo_contaminado"],
          "| VEREDITO:", res["veredito"], flush=True)
    txt = json.dumps(res, indent=1, ensure_ascii=False, default=str)
    (SAIDA / "n5_resultado.json").write_text(txt)
    tk = Task.current_task()
    if tk is not None:
        tk.upload_artifact("n5_resultado", artifact_object=str(SAIDA / "n5_resultado.json"))
        tk.upload_artifact("mc", artifact_object=str(SAIDA / "mc.parquet"))
        for rot in ("controle_v2", "so_mancal", "v2_ou_mancal"):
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
