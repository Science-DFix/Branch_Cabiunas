#!/usr/bin/env python3
"""N12 -- o que a planta registrou nas 48 h depois de cada aviso sem trip (diário de alarmes da remessa).

POR QUÊ (11/12/2026)
  A pipeline (v2.2 + sombra do mancal, composição 0000) dá 31 avisos sem trip nas 48 h seguintes em jan/2024-nov/2026
  (15 da v2.2, 8 da lenta, 8 da rápida; 20 na união das camadas). "Sem trip" é medido contra os 10 trips do
  `registro_trips_utc.csv`. O diário de alarmes da remessa (`Tabela_Alarmes_TC_33003A_2024-2026.csv`, 01/01/2024 a
  25/11/2026, 7.896 ativações) tem 456 ativações com "TRIP" na descrição: o registro pode estar incompleto, e parte dos
  "falsos" pode ser acerto num trip que não está nele. O EXP 38/39b (Thallys, 16/10/2026, diário antigo até 18/04/2026)
  olhou o diário NO disparo e nas 6 h ANTES; as 48 h DEPOIS, que é a janela da régua, nunca foram olhadas.

JÁ VISTO ANTES DESTE PRÉ-REGISTRO (só o diário e os 10 trips do registro; nenhum aviso foi cruzado com o diário):
  - o vocabulário do diário (descrições "TRIP", prioridades, condições);
  - nos 10 trips do registro, o instante T é exatamente a queda do RUNNING_A (30 s), e um alarme de proteção (tag com
    HH ou LL, ou "TRIP" na descrição) vem 30 a 70 s antes em todos, com o diário em hora local + 3 h = UTC.

ENTRADAS
  remessa (Dataset 5d65449716b743fd829f800e09f7d0a1): `interp_30s/*.parquet` (só RUNNING_A), o diário e o registro.
  `n12_avisos_0000.csv`: os episódios por camada (v22, lenta, rapida, uniao), avisos já fundidos a < 48 h, tipo
  acerto/falso, gerados por `relatorio_pipeline/prepara_dados.py` (v2.2 CD 0000 + sombra-mancal; lenta e rápida iguais
  ao N5 e ao N7, diferença 0). É a lista F1..F31 da tabela do relatório técnico.

DEFINIÇÕES (fixadas antes)
  Diário em UTC = hora do diário + 3 h. Ativação = Status começa com "ACT".
  ligada = RUNNING_A > 0,5 (30 s). PARADA = instante t com RUNNING_A < 0,5 medido e a máquina ligada em >= 95 % dos
    pontos medidos das 2 h antes (e >= 200 pontos medidos dessas 240).
  ALARME DE PROTEÇÃO = ativação com tag contendo "HH" ou "LL", ou descrição contendo "TRIP" (sem caixa).
  TRIP NO DIÁRIO = PARADA com >= 1 alarme de proteção em [t - 180 s, t + 30 s].
  ALARME DA PLANTA = ativação com condição HI, HIHI, LO, LOLO ou UNDER, ou condição CFN com prioridade HIGH ou CRITICAL;
    fora as tags NGP_A e NPT_A (caem em toda parada) e as descrições com "Partida" (PI_0319, sequência de partida); só
    com a máquina ligada há >= 30 min e sem parada a <= 10 min.
  Janela de cada aviso: W = [início, início + 48 h] (a mesma da régua).
  CLASSE de cada aviso sem trip, na ordem: A = trip no diário em W (trip fora do registro); B = parada em W sem alarme
    de proteção (desligamento sem trip); C = alarme da planta em W; D = nada disso.
  LINHA DE BASE: 2.000 instantes sorteados (semente 12) entre os instantes com a máquina ligada há >= 2 h, fora de
    [T - 48 h, T + 6 h] dos trips do registro, de 01/01/2024 a 21/11/2026; a mesma janela W e as mesmas classes.

CRITÉRIOS
  C0 fuso: com +3 h, >= 8 dos 10 trips do registro têm alarme de proteção em [T - 180 s, T + 30 s], e com 0 h menos que
     com +3 h.
  C1 regra de trip: a regra TRIP NO DIÁRIO acha >= 9 dos 10 trips do registro (parada a <= 2 min de T).
  C0 ou C1 falha -> INVÁLIDO (nada se lê).
  H1 (decisão): "O REGISTRO INCOMPLETO AFETA OS FP" se >= 3 dos 31 avisos sem trip (por camada) são classe A E a fração
     de A nos avisos é >= 2x a da linha de base, com binomial unilateral p <= 0,05. "NÃO AFETA" se <= 1 dos 31. Senão
     INCONCLUSIVO. Contagem revisada (31 - A por camada; 20 - A na união) é só CANDIDATA: nada muda na régua sem a
     operação confirmar cada trip.
  H2 (descritivo): frações de B e de C nos avisos contra a linha de base (binomial unilateral, sem decisão); lista dos
     trips no diário fora do registro no período todo; subsistemas dos alarmes de cada aviso.

EXPECTATIVAS: C0 e C1 passam ~85 %; >= 5 trips no diário fora do registro no período ~60 %; H1 = AFETA ~30 %,
  INCONCLUSIVO ~30 %, NÃO AFETA ~40 %; B acima da linha de base ~55 %.

LIMITES: 31 avisos; "trip no diário" é uma regra sobre alarmes, não a confirmação da operação; parada por comando do
  operador em resposta a um aviso cai em B e não em A; ativações do diário podem faltar ou estar suprimidas.

Uso:
  python testes_remessa_dez2026/n12_avisos_vs_diario.py --local ~/FRENTE_THALLYS/NOVOS_DADOS/levantamento \
      --alarmes ~/FRENTE_THALLYS/NOVOS_DADOS/Tabela_Alarmes_TC_33003A_2024-2026.csv
  python testes_remessa_dez2026/n12_avisos_vs_diario.py --enqueue
"""
from clearml import Task  # noqa: F401  (antes do argparse: o worker injeta argumentos por patch)
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

AQUI = Path(__file__).resolve().parent
NOME = "frente_thallys | N12 avisos sem trip contra o diário de alarmes (48 h depois)"
DS_REMESSA = "5d65449716b743fd829f800e09f7d0a1"
ARQ_ALARMES = "Tabela_Alarmes_TC_33003A_2024-2026.csv"
W = pd.Timedelta(hours=48)
SUBSIS = [("mancal", ("Mancal", "6240305", "TI_0305", "TI_0303")), ("óleo", ("Óleo", "Oleo", "Lub")),
          ("selagem", ("Selo",)), ("combustão", ("Chama", "T5", "Ignição", "Exaust")), ("vibração", ("Vib",)),
          ("gás", ("Gás", "Gas")), ("casulo/fogo", ("Casulo", "Fogo", "Damper"))]


def le_diario(arq, desloc_h=3):
    a = pd.read_csv(arq, sep=";", encoding="latin-1")
    a["t"] = (pd.to_datetime(a["Data da Ocorrência"], format="%d/%m/%Y %H:%M:%S.%f")
              + pd.Timedelta(hours=desloc_h)).dt.tz_localize("UTC")
    a = a[a["Status"].astype(str).str.startswith("ACT")].copy()
    a["cond"] = a["Condição do Alarme"].astype(str)
    a["desc"] = a["Descrição"].astype(str)
    a["prot"] = a["Tag"].astype(str).str.contains("HH|LL") | a["desc"].str.contains("TRIP", case=False)
    return a.sort_values("t")


def paradas(r):
    """r = RUNNING_A 30 s (NaN = não medido). Devolve os instantes de parada (definição do pré-registro)."""
    med = r.notna()
    on = (r > 0.5) & med
    n_on = on.astype(int).rolling(240, min_periods=1).sum().shift(1)
    n_med = med.astype(int).rolling(240, min_periods=1).sum().shift(1)
    ok = med & (r < 0.5) & (n_med >= 200) & (n_on >= 0.95 * n_med)
    t = r.index[ok.to_numpy()]
    # uma parada por desligamento: só a primeira de cada sequência
    keep = [x for i, x in enumerate(t) if i == 0 or (x - t[i - 1]) > pd.Timedelta(minutes=1)]
    return pd.DatetimeIndex(keep)


def com_protecao(par, a):
    ap = a.loc[a["prot"], "t"].to_numpy()
    out = []
    for t in par:
        lo, hi = np.datetime64(t - pd.Timedelta(seconds=180)), np.datetime64(t + pd.Timedelta(seconds=30))
        out.append(bool(((ap >= lo) & (ap <= hi)).any()))
    return np.array(out, dtype=bool)


def alarmes_planta(a, r, par):
    cond = a["cond"].isin(["HI", "HIHI", "LO", "LOLO", "UNDER"]) | (
        (a["cond"] == "CFN") & a["Prioridade"].astype(str).isin(["HIGH", "CRITICAL"]))
    x = a[cond & ~a["Tag"].isin(["NGP_A", "NPT_A"]) & ~a["desc"].str.contains("Partida", case=False)].copy()
    on = (r > 0.5).astype(float).where(r.notna())
    on30 = on.rolling("30min").min()                                  # ligada em todos os medidos dos últimos 30 min
    x = x[on30.reindex(x["t"], method="ffill").to_numpy() == 1.0]
    pv = par.to_numpy()
    longe = [not (np.abs(pv - np.datetime64(t)) <= np.timedelta64(10, "m")).any() for t in x["t"]]
    return x[np.array(longe, dtype=bool)]


def subsistema(desc, tag):
    s = f"{desc} {tag}"
    for nome, chaves in SUBSIS:
        if any(k.lower() in s.lower() for k in chaves):
            return nome
    return "outros"


def classe(t0, trips_diario, par_sem, alp):
    t1 = t0 + W
    if ((trips_diario >= t0) & (trips_diario <= t1)).any():
        return "A"
    if ((par_sem >= t0) & (par_sem <= t1)).any():
        return "B"
    if ((alp["t"] >= t0) & (alp["t"] <= t1)).any():
        return "C"
    return "D"


def executa(rm, arq_alarmes, saida):
    r = pd.concat([pd.read_parquet(p, columns=["RUNNING_A"]) for p in sorted((rm / "interp_30s").glob("*.parquet"))])
    r = r.sort_index()["RUNNING_A"].astype("float64")
    if r.index.tz is None:
        r.index = r.index.tz_localize("UTC")
    r = r[~r.index.duplicated()]
    T = pd.DatetimeIndex(pd.to_datetime(pd.read_csv(AQUI / "registro_trips_utc.csv")["evento"], utc=True))
    res = {}

    # C0 fuso
    def n_prot(desloc):
        ap = le_diario(arq_alarmes, desloc)
        ap = ap.loc[ap["prot"], "t"]
        return int(sum(((ap >= t - pd.Timedelta(seconds=180)) & (ap <= t + pd.Timedelta(seconds=30))).any() for t in T))
    c3, c0_ = n_prot(3), n_prot(0)
    res["C0"] = dict(ok=c3 >= 8 and c0_ < c3, trips_com_protecao_mais3h=c3, trips_com_protecao_0h=c0_)

    a = le_diario(arq_alarmes, 3)
    par = paradas(r)
    prot = com_protecao(par, a)
    trips_diario, par_sem = par[prot], par[~prot]
    achados = [bool((np.abs((trips_diario - t).total_seconds()) <= 120).any()) for t in T]
    res["C1"] = dict(ok=sum(achados) >= 9, achados=sum(achados), de=len(T),
                     nao_achados=[str(t) for t, k in zip(T, achados) if not k])
    fora = [t for t in trips_diario if not (np.abs((T - t).total_seconds()) <= 120).any()]
    descr = []
    for t in fora:
        w = a[(a["t"] >= t - pd.Timedelta(seconds=180)) & (a["t"] <= t + pd.Timedelta(seconds=30)) & a["prot"]]
        descr.append(dict(t=str(t), alarmes=sorted(set(w["Tag"] + " " + w["desc"].str.replace("TC_33003A", "").str.strip(" -")))[:4]))
    res["trips_no_diario"] = dict(total=len(trips_diario), no_registro=sum(achados), fora_do_registro=len(fora),
                                  paradas_total=len(par), paradas_sem_protecao=len(par_sem), lista_fora=descr)

    alp = alarmes_planta(a, r, par)

    # avisos
    E = pd.read_csv(AQUI / "n12_avisos_0000.csv", parse_dates=["inicio", "fim"])
    linhas = []
    for e in E.itertuples():
        t0 = e.inicio
        cl = classe(t0, trips_diario, par_sem, alp)
        w = alp[(alp["t"] >= t0) & (alp["t"] <= t0 + W)]
        tr = [str(x) for x in trips_diario if t0 <= x <= t0 + W]
        linhas.append(dict(camada=e.camada, inicio=str(t0), fim=str(e.fim), tipo=e.tipo, classe=cl,
                           trip_diario=";".join(tr),
                           paradas_sem_protecao=int(((par_sem >= t0) & (par_sem <= t0 + W)).sum()),
                           n_alarmes_planta=len(w),
                           subsistemas=";".join(sorted({subsistema(d, g) for d, g in zip(w["desc"], w["Tag"])})),
                           alarmes=";".join(sorted(set(w["Tag"].astype(str))))[:200]))
    C = pd.DataFrame(linhas)

    # linha de base
    on = (r > 0.5) & r.notna()
    on2h = on.astype(int).rolling(240, min_periods=240).sum() >= 240
    cand = r.index[on2h.to_numpy() & (r.index <= pd.Timestamp("2026-11-21 23:59", tz="UTC"))]
    perto = np.zeros(len(cand), dtype=bool)
    for t in T:
        perto |= (cand >= t - W) & (cand <= t + pd.Timedelta(hours=6))
    cand = cand[~perto]
    rng = np.random.default_rng(12)
    base_t = cand[np.sort(rng.choice(len(cand), 2000, replace=False))]
    base = pd.Series([classe(t, trips_diario, par_sem, alp) for t in base_t])
    pb = {k: float((base == k).mean()) for k in "ABCD"}
    res["linha_de_base"] = dict(n=len(base), fracoes=pb)

    # H1 por camada e na união
    res["H1"], res["H2"] = {}, {}
    for cam in ["v22", "lenta", "rapida", "uniao"]:
        f = C[(C.camada == cam) & (C.tipo == "falso")]
        cont = {k: int((f.classe == k).sum()) for k in "ABCD"}
        res["H2"][cam] = dict(n=len(f), contagem=cont,
                             p_B=float(binomtest(cont["B"], len(f), max(pb["B"], 1e-9), "greater").pvalue) if len(f) else None,
                             p_C=float(binomtest(cont["C"], len(f), max(pb["C"], 1e-9), "greater").pvalue) if len(f) else None)
    f31 = C[(C.camada != "uniao") & (C.tipo == "falso")]
    nA = int((f31.classe == "A").sum())
    pA = float(binomtest(nA, len(f31), max(pb["A"], 1e-9), "greater").pvalue)
    frac = nA / len(f31)
    if nA >= 3 and frac >= 2 * pb["A"] and pA <= 0.05:
        h1 = "O REGISTRO INCOMPLETO AFETA OS FP"
    elif nA <= 1:
        h1 = "NÃO AFETA"
    else:
        h1 = "INCONCLUSIVO"
    fu = C[(C.camada == "uniao") & (C.tipo == "falso")]
    res["H1"] = dict(veredito=h1, A_nos_31=nA, de=len(f31), fracao=frac, base_A=pb["A"], p=pA,
                     revisado_por_camada={c: int(((C.camada == c) & (C.tipo == "falso") & (C.classe != "A")).sum())
                                          for c in ["v22", "lenta", "rapida"]},
                     revisado_uniao=f"{int((fu.classe != 'A').sum())} de {len(fu)}")
    # controle descritivo: os avisos que acertaram têm trip no diário?
    ac = C[(C.camada != "uniao") & (C.tipo == "acerto")]
    res["acertos_com_trip_no_diario"] = f"{int((ac.classe == 'A').sum())} de {len(ac)}"
    ok = res["C0"]["ok"] and res["C1"]["ok"]
    res["veredito"] = h1 if ok else "INVÁLIDO"
    for k, v in res.items():
        print(k, json.dumps(v, ensure_ascii=False, default=str)[:1500], flush=True)
    Path(saida).write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str))
    csv = Path(saida).with_name("n12_avisos_classificados.csv")
    C.to_csv(csv, index=False)
    return res, csv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", help="pasta com interp_30s/ (roda local, sem Dataset)")
    ap.add_argument("--alarmes", help="caminho do diário (modo local)")
    ap.add_argument("--enqueue", action="store_true")
    ap.add_argument("--remessa", default=DS_REMESSA)
    ap.add_argument("--saida", default=str(AQUI / "n12_resultado.json"))
    a = ap.parse_args()
    if a.local:
        executa(Path(a.local).expanduser(), Path(a.alarmes).expanduser(), a.saida)
        return
    if a.enqueue:
        sys.path.insert(0, str(AQUI))
        import n1_funcional_remessa as n1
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
        rem = tk.get_parameter("General/remessa") or a.remessa
        from clearml import Dataset
        rm = Path(Dataset.get(dataset_id=rem).get_local_copy())
        res, csv = executa(rm, rm / ARQ_ALARMES, "/tmp/n12_resultado.json")
        tk.upload_artifact("n12_resultado", artifact_object="/tmp/n12_resultado.json")
        tk.upload_artifact("n12_avisos_classificados", artifact_object=str(csv))


if __name__ == "__main__":
    raise SystemExit(main())
