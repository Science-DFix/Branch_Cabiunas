#!/usr/bin/env python3
"""N9 -- hipótese única: a camada lenta do mancal (N5) com uma referência LONGA E ATRASADA, que não acompanha a deriva
de semanas, avisa os trips de mancal mais cedo e pega a degradação que a referência de 7 d absorve.

PRÉ-REGISTRO (10/12/2026, commitado antes de enviar)
Origem: confronto com o EXP 124 do Thallys (10/12, local). O TI_0305 subiu em degraus de ~74,5 °C (até 06/10/2025)
  para ~86 °C (18-26/10) com a carga estável, depois 110-120 °C (27-31/10), parada, e 86,8 °C na repartida até o trip
  de óleo de 04/11; em nov-dez/2025 volta a 72 e 67 °C. A N5 (ref = mediana de 7 d, atrasada 1 h) não dispara no 04/11
  porque a referência acompanha a subida. O limiar por nível do Thallys (EXP 123) pega o 04/11.
Regra (grade de 2 min do pacote; IGUAL à N5, exceto a referência):
  ti   = TI_0305 só em regime estável (máscara do pacote) e em 0 < ti < 200 °C;
  ref  = mediana móvel de 30 d de ti (mín. 7 d de dado = 5.040 pontos), ATRASADA 7 d (5.040 passos de 2 min);
         30 d e 7 d fixados a priori pela escala da deriva (semanas), sem varrer;
  mc   = mediana móvel de 10 min de ti - ref;
  alarme = mc > L por 30 min seguidos, segurado 2 h, só onde o pacote vigia (como a N5);
  L = o MENOR valor de 3,0; 3,5; ...; 25,0 °C com no máximo 0,5 episódio/mês na CALIBRAÇÃO (10/01/2024-31/01/2025),
      tirando [T-48 h, T+6 h] do trip de 17/01/2024 (como a N5). A calibração usa só dado até 31/01/2025.
Braços: N9 sozinho (primário); descritivos: N5 sozinho (refeito), N5 OU N9, v2 OU N5 OU N9. v2 = N2 (task 6ba2e68e).
CONTROLE (bloqueante): v2 sozinho = N2 (M-OFICIAL 5/8 FP 15; M-HOLDOUT 0/1 FP 4) E N5 refeito = N5 (L = 8,5;
  M-OFICIAL 4/8 FP 8; M-HOLDOUT 1/1 FP 2).
CRITÉRIO (decidido antes; régua = regua/metricas.py, como na N5):
  D1 N9 sozinho pega 08/04, 11/04 e 29/04/2025 com antecedência >= 1 h (a N5 pega os três);
  D2 FP do N9 sozinho no M-OFICIAL <= 12 (1,5 x os 8 da N5);
  H2 FP do N9 sozinho no M-HOLDOUT <= 4 (os 2 da N5 + 2);
  G  (ganho; CONTAMINADO, ver JÁ VISTO) N9 sozinho pega o 04/11/2025 com antecedência >= 1 h.
  PROMISSOR = D1, D2, H2 e G -> candidata a substituir a camada lenta da sombra (sombra-mancal/2), nunca produção direto.
  SEM GANHO = D1, D2 e H2 sem G: a referência longa custa o mesmo, mas não pega o 04/11; fica a N5.
  CAI = falha em D1. CUSTO ALTO = D1 ok e falha em D2 ou H2: discutir antes de qualquer variante.
DESCRITIVO: antecedência por trip (N9 contra N5); mc máximo nas 48 h de cada trip; primeiro episódio do N9 entre
  01/10 e 04/11/2025 (início, mc); episódios do N9 fora de trip no M-OFICIAL, com data (para cruzar com a auditoria).
EXPECTATIVAS (antes de rodar): L entre 9 e 14 °C (a sazonalidade mensal do TI_0305 em 2024-25 é de ~7 °C) 60 %.
  D1 70 %. D2 50 %. H2 60 %. G 30 %: no 04/11 a janela da ref (05/10-28/10) já inclui ~80-86 °C e o começo dos
  114 °C, então o mc fica perto de 4-6 °C; o mais provável é o N9 avisar ANTES de 27/10, sem episódio vivo em
  [T-48 h, T]. Veredito mais provável: SEM GANHO (45 %), PROMISSOR (25 %), CUSTO ALTO (25 %), CAI (5 %).
JÁ VISTO, DECLARADO
  - Todo o resultado da N5, N7, da auditoria dos FP do mancal e do EXP 123/124 do Thallys.
  - As medianas diárias do TI_0305 de 20/09 a 04/11/2025 e mensais de 2025 (10/12): a hipótese saiu delas, então o
    G e tudo o que toca out-nov/2025 são CIRCULARES. O TI_0305 do 01/09/2026 também já foi visto (N5): o holdout
    só vale para o custo (H2), não para detecção.
  - A calibração local de L (só 2024-jan/2025) roda antes do envio: o L sai antes de ver qualquer avaliação.

Uso:
  python testes_remessa_dez2026/n9_mancal_referencia_longa.py --calib-local ~/FRENTE_THALLYS/NOVOS_DADOS/levantamento
  python testes_remessa_dez2026/n9_mancal_referencia_longa.py --enqueue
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

NOME = "frente_thallys | N9 mancal lento com referência longa (30 d, atraso 7 d)"
TASK_N2 = "6ba2e68ea8274905b3d1113ccbea2894"
SAIDA = Path(tempfile.gettempdir()) / "n9_saida"
CALIB = ("2024-01-10", "2025-01-31 23:59:59")
TI = "954005_624_TI_0305"
L_N5 = 8.5
LENTOS_DEV = ["2025-04-08", "2025-04-11", "2025-04-29"]
ALVO_EP_MES = 0.5
PASSOS_7D = 7 * 720                                                       # 720 pontos de 2 min por dia


def mc_de(ti, longa):
    if longa:
        ref = ti.rolling("30D", min_periods=PASSOS_7D).median().shift(PASSOS_7D)
    else:                                                                 # N5 (sombra-mancal/1)
        ref = ti.rolling("7D", min_periods=360).median().shift(30)
    return ti.rolling("10min", min_periods=3).median() - ref


def alarme(mc, L):
    acima = (mc > L).astype(float)
    sust = acima.rolling(15, min_periods=15).min().fillna(0) > 0          # 30 min seguidos
    return sust.astype(float).rolling(60, min_periods=1).max() > 0        # segura 2 h


def grade_e_ti(ci, raw):
    with contextlib.redirect_stdout(io.StringIO()):
        g = ci.preparar_grade(raw)
    _, estavel, _, _ = ci._mascara(g)
    g = g.asfreq("2min")
    estavel = estavel.reindex(g.index).fillna(False).astype(bool)
    return g, estavel, g[TI].where(estavel & (g[TI] > 0) & (g[TI] < 200))


def calibra(mc, estavel, trips):
    import numpy as np
    import pandas as pd
    from regua.metricas import episodios_de_serie
    cal = slice(pd.Timestamp(CALIB[0], tz="UTC"), pd.Timestamp(CALIB[1], tz="UTC"))
    fora = pd.Series(True, index=mc.index)
    for t in trips:
        fora[(mc.index >= t - pd.Timedelta("48h")) & (mc.index <= t + pd.Timedelta("6h"))] = False
    vig_cal = (estavel & fora & mc.notna()).loc[cal]                      # só onde a ref existe
    meses = float(vig_cal.sum()) * 2 / 60 / 730
    grade = {}
    for L in np.arange(3.0, 25.01, 0.5):
        al = (alarme(mc, L) & estavel & fora).loc[cal]
        grade[float(L)] = len(episodios_de_serie(al)) / meses
    ok = [L for L, r in grade.items() if r <= ALVO_EP_MES]
    L = min(ok) if ok else 25.0
    return dict(L=L, ep_mes_no_L=grade[L], meses_vigiados=meses, grade=grade, alvo=ALVO_EP_MES)


def calib_local(pasta):
    """Só a calibração, com dado até 31/01/2025: nada do período avaliado é lido."""
    import pandas as pd
    pk = AQUI.parent / "estrutura_pra_prod" / "Cabiunas"
    sys.path.insert(0, str(pk / "scripts"))
    import cabiunas_inference as ci
    pasta = Path(pasta).expanduser()
    trips = [t for t in sorted(ci.carregar_trips(pasta / "registro_trips_utc.csv")) if t <= pd.Timestamp(CALIB[1], tz="UTC")]
    arqs = [p for p in sorted((pasta / "interp_30s").glob("*.parquet")) if p.stem <= "2025-01"]
    raw = pd.concat([pd.read_parquet(p, columns=[TI, "RUNNING_A", "T5_AVG_A"]) for p in arqs]).sort_index().astype("float64")
    if raw.index.tz is None:
        raw.index = raw.index.tz_localize("UTC")
    raw = raw.loc[:CALIB[1]]
    g, estavel, ti = grade_e_ti(ci, raw)
    out = {}
    for nome, longa in (("N9", True), ("N5_controle", False)):
        r = calibra(mc_de(ti, longa), estavel, trips)
        out[nome] = r
        print(nome, "L =", r["L"], "°C ->", round(r["ep_mes_no_L"], 3), "ep/mês em", round(r["meses_vigiados"], 2),
              "meses; grade:", {k: round(v, 2) for k, v in r["grade"].items() if k <= 16}, flush=True)
    print("arquivos lidos:", arqs[0].name, "...", arqs[-1].name, "| último instante:", raw.index[-1], flush=True)
    return out


def executa(ds_remessa, faz_mc=None, colunas=(TI, "RUNNING_A", "T5_AVG_A"), saida=None, rotulo="n9"):
    """faz_mc(g, estavel, ti, trips) -> (mc, info): troca a regra do braço primário (usado pela N9b)."""
    import numpy as np  # noqa: F401
    import pandas as pd
    from clearml import Dataset
    from regua.metricas import avalia, episodios_de_serie
    saida = saida or SAIDA
    saida.mkdir(parents=True, exist_ok=True)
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
    mdir = Path(mz) if Path(mz).is_dir() else saida / "modelos_n2"
    if not Path(mz).is_dir():
        zipfile.ZipFile(mz).extractall(mdir)
    dets = sorted(mdir.rglob("detector.json"))
    det = json.loads(dets[-1].read_text())

    rm = Path(Dataset.get(dataset_id=ds_remessa).get_local_copy())
    trips = sorted(ci.carregar_trips(rm / "registro_trips_utc.csv"))
    raw = pd.concat([pd.read_parquet(p, columns=list(colunas))
                     for p in sorted((rm / "interp_30s").glob("*.parquet"))]).sort_index().astype("float64")
    if raw.index.tz is None:
        raw.index = raw.index.tz_localize("UTC")
    g, estavel, ti = grade_e_ti(ci, raw)
    mc9, info = faz_mc(g, estavel, ti, trips) if faz_mc else (mc_de(ti, True), {})
    mc5 = mc_de(ti, False)
    pd.DataFrame({"mc_n9": mc9, "mc_n5": mc5}).to_parquet(saida / "mc.parquet")
    res["calibracao"] = dict(calibra(mc9, estavel, trips), **info)
    L = res["calibracao"]["L"]
    print("CALIBRAÇÃO N9: L =", L, "°C", flush=True)

    with contextlib.redirect_stdout(io.StringIO()):
        dec = ci.prever({"detector": det}, proc)
    s = pd.DataFrame({"alarme": dec["is_anomaly"].astype(int), "vigiado": dec["vigiado"].astype(int)})
    s = s.reindex(pd.date_range(s.index[0], s.index[-1], freq="2min"))
    al_v2, vig = s["alarme"].fillna(0).astype(bool), s["vigiado"].fillna(0).astype(bool)
    al9 = alarme(mc9, L).reindex(al_v2.index).fillna(False).astype(bool) & vig
    al5 = alarme(mc5, L_N5).reindex(al_v2.index).fillna(False).astype(bool) & vig

    def mede(al, rot):
        pd.DataFrame({"alarme": al.astype(int), "vigiado": vig.astype(int)}).rename_axis("ts").to_csv(
            saida / f"serie_{rot}.csv.gz")
        out = {}
        for nome, (ini, fim, excl) in PERIODOS.items():
            T = [t for t in trips if str(t.date()) not in excl]
            r = avalia(al, vig, T, inicio_periodo=pd.Timestamp(ini, tz="UTC"),
                       fim_periodo=pd.Timestamp(fim, tz="UTC") if fim else None)
            out[nome] = dict(r.linha(), perdidos=[k[:10] for k, v in r.por_evento.items() if not v["det"]],
                             detectados=[k[:10] for k, v in r.por_evento.items() if v["det"]], por_evento=r.por_evento)
            print(rot, nome, r.linha(), "perdidos", out[nome]["perdidos"], flush=True)
        return out

    v2 = mede(al_v2, "controle_v2")
    n5 = mede(al5, "controle_n5")
    ok_v2 = (v2["M-OFICIAL"]["det"] == "5/8" and v2["M-OFICIAL"]["fp"] == 15
             and v2["M-HOLDOUT"]["det"] == "0/1" and v2["M-HOLDOUT"]["fp"] == 4)
    ok_n5 = (n5["M-OFICIAL"]["det"] == "4/8" and n5["M-OFICIAL"]["fp"] == 8
             and n5["M-HOLDOUT"]["det"] == "1/1" and n5["M-HOLDOUT"]["fp"] == 2)
    res["controle"] = dict(ok=bool(ok_v2 and ok_n5), v2=ok_v2, n5=ok_n5)
    print("CONTROLE:", res["controle"], flush=True)
    n9 = mede(al9, "so_n9")
    res["medidas"] = dict(so_n9=n9, so_n5=n5, v2=v2, n5_ou_n9=mede(al5 | al9, "n5_ou_n9"),
                          v2_ou_n5_ou_n9=mede(al_v2 | al5 | al9, "v2_ou_n5_ou_n9"))

    lead = {}
    for t in trips:
        e9 = n9["M-TUDO"]["por_evento"].get(str(t), {})
        e5 = n5["M-TUDO"]["por_evento"].get(str(t), {})
        jan9, jan5 = mc9[t - pd.Timedelta("48h"):t].dropna(), mc5[t - pd.Timedelta("48h"):t].dropna()
        lead[str(t)[:10]] = dict(n9_det=e9.get("det"), n9_lead_h=e9.get("lead_h"),
                                 n5_det=e5.get("det"), n5_lead_h=e5.get("lead_h"),
                                 mc9_max=None if jan9.empty else round(float(jan9.max()), 1),
                                 mc5_max=None if jan5.empty else round(float(jan5.max()), 1))
    res["por_trip"] = lead
    print("POR TRIP:", lead, flush=True)
    eps9 = episodios_de_serie(al9)
    res["out2025_primeiro_ep"] = next((dict(ini=str(a), fim=str(b), mc_max=round(float(mc9[a:b].max()), 1))
                                       for a, b in eps9 if pd.Timestamp("2025-10-01", tz="UTC") <= a
                                       <= pd.Timestamp("2025-11-04 09:23", tz="UTC")), None)
    of_ini, of_fim = pd.Timestamp(PERIODOS["M-OFICIAL"][0], tz="UTC"), pd.Timestamp(PERIODOS["M-OFICIAL"][1], tz="UTC")
    res["episodios_n9_oficial"] = [dict(ini=str(a), fim=str(b), mc_max=round(float(mc9[a:b].max()), 1))
                                   for a, b in eps9 if of_ini <= a <= of_fim]

    def pega(d, h=1.0):
        x = lead.get(d, {})
        return bool(x.get("n9_det")) and (x.get("n9_lead_h") or 0) >= h
    crit = dict(D1=all(pega(d) for d in LENTOS_DEV), D2=n9["M-OFICIAL"]["fp"] <= 12,
                H2=n9["M-HOLDOUT"]["fp"] <= 4, G=pega("2025-11-04"))
    res["criterios"] = crit
    res["veredito"] = ("CONTROLE FALHOU" if not res["controle"]["ok"] else
                       "CAI" if not crit["D1"] else
                       "CUSTO ALTO" if not (crit["D2"] and crit["H2"]) else
                       "PROMISSOR" if crit["G"] else "SEM GANHO")
    print("CRITÉRIOS:", crit, "| VEREDITO:", res["veredito"], flush=True)
    (saida / f"{rotulo}_resultado.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str))
    tk = Task.current_task()
    if tk is not None:
        tk.upload_artifact(f"{rotulo}_resultado", artifact_object=str(saida / f"{rotulo}_resultado.json"))
        tk.upload_artifact("mc", artifact_object=str(saida / "mc.parquet"))
        for rot in ("so_n9", "n5_ou_n9", "v2_ou_n5_ou_n9"):
            tk.upload_artifact(f"serie_{rot}", artifact_object=str(saida / f"serie_{rot}.csv.gz"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enqueue", action="store_true")
    ap.add_argument("--calib-local", help="pasta com interp_30s/ e registro_trips_utc.csv (só a calibração)")
    ap.add_argument("--remessa", default=n1.DS_REMESSA)
    a = ap.parse_args()
    if a.calib_local:
        calib_local(a.calib_local)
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
    executa(a.remessa)


if __name__ == "__main__":
    main()
