#!/usr/bin/env python3
"""N8 -- a v2.2 do Thallys (alarme de alta prioridade, EVT-40 + F + prioridade dinâmica) OU as camadas do mancal (N7
rápida; N5 lenta), medidas NA RÉGUA DELE (mede_110 do EXP 110), nas 16 composições.

PRÉ-REGISTRO (10/12/2026, commitado antes de cruzar as séries)
Origem: plano do N8 (09/12) e o EXP 124 do Thallys (10/12): v2.2 OU nível do mancal não ganha trip (+0,135 aviso
  falso/mês). O único trip de 2025-26 que a v2.2 perde é o 09/12/2025 (súbito, mancal), em 4 das 16 composições. A N7
  (camada rápida, R = 4,0 °C/10 min calibrado cego em 2024) avisou o 09/12 com 14,5 min. Na régua do Thallys, um trip
  é detectado se algum episódio de alarme toca [T-48 h, T], sem antecedência mínima (a "banda" exige mais).
Séries (nenhuma reajustada aqui):
  CD  v2.2: as séries do EXP 113 refeito localmente (exporta_series_v22.py); conferidas: mede_110 = res113_final nas 16
      composições.
  N7  camada rápida: artefato serie_so_rapido da task 7e0c298e (alarme e vigiado na grade de 2 min, UTC).
  N5  camada lenta: artefato serie_so_mancal da task c43a14a8.
  As nossas séries são levadas às grades da régua (r, 24, 26) por reindexação exata (sem preencher: instante ausente =
  sem alarme e não vigiado).
Braços (como o U do EXP 124: alarme = OU; vigiado = vigiado da v2.2 OU o nosso):
  R   CD OU N7 (primário).     LR  CD OU N5 OU N7 (o N8 original).     L  CD OU N5 (descritivo).
Medidas: mede_110 por composição (det, det5, inicio, banda, avf, avfm, av24, avf26, det0109, lead0109, ev por trip) e o
  custo extra do EXP 124: (Δavf + Δav24 + Δavf26) / (meses vigiados de CD nos três trechos), média das composições.
CRITÉRIOS (decididos antes; médias nas 16 composições):
  C_V22  (bloqueante) mede_110 de CD = res113_final em todas as composições.
  C1     nenhum trip que CD pega fica sem detecção no braço, em nenhuma composição (automático com o OU; conferido).
  C2     custo extra <= 0,6 aviso falso/mês (fixado em 09/12, antes de qualquer série).
  H_R    R pega o 09/12/2025 nas 16 composições.
  R PASSA = C1, C2 e H_R -> a camada rápida entra como candidata a complemento da v2.2 (modo sombra junto dela).
  LR: C1 e C2 -> o N8 original cabe no custo; senão, registra o custo.
DESCRITIVO: por trip, em quantas composições cada braço pega e a antecedência (lead) média; variante com o 18/03/2025
  14:16 UTC (TAHH com a máquina em carga, fora do registro) como alvo: det e avisos falsos de CD e de R na régua r.
  01/09/2026 só informativo (o TI_0305 desse dia já foi visto para as camadas do mancal).
EXPECTATIVAS (antes de cruzar): C_V22 95 %. H_R 85 % (risco: o episódio da N7 cair fora do vigiado). C2 de R 65 %
  (a N7 sozinha custou ~0,7 episódio/mês na nossa régua; parte se funde com avisos da v2.2). C2 de LR 35 %.
  R PASSA 55 %. Na variante, R pega o 18/03 (a N7 avisou 30 min antes) 80 %.
JÁ VISTO, DECLARADO: os resultados de N5, N7, da auditoria dos FP do mancal, dos EXP 113-127 do Thallys (inclusive o
  D_TRIP do CD: 09/12 em 12 de 16) e as séries de CD só pela conferência agregada (nenhum cruzamento com N5/N7).

Uso (local):
  python n8_v22_mais_mancal.py <pasta insumos do Thallys, com data_local montado> <pasta das séries v22> <saída>
"""
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

PASTA, SV22, SAIDA = (Path(a).resolve() for a in sys.argv[1:4])
os.environ["EXP113_TESTE"] = "0"
os.environ.setdefault("EXP98_GRADE85", str(PASTA / "insumos" / "grade2min_85tags.parquet"))
sys.path.insert(0, str(PASTA / "experiments"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

TASK_N5, TASK_N7 = "c43a14a8e25347b6a37def2afe7568ae", "7e0c298e19df457e8f7b83f727d9dbcb"
T1803 = pd.Timestamp("2025-03-18 14:16:00", tz="UTC")
CUSTO_MAX = 0.6


def carrega_113():
    s = importlib.util.spec_from_file_location("e113", PASTA / "experiments" / "113_prioridade_pela_carga_no_evt40f.py")
    m = importlib.util.module_from_spec(s)
    sys.modules["e113"] = m
    s.loader.exec_module(m)
    return m


def prepara_regua(M113):
    """O começo do main do EXP 113 (até o M106.ST.update), sem bundles: só o que o mede_110 lê."""
    M113._modulos()
    M = M113.M
    E95, M100, M106, M98 = M["E95"], M["M100"], M["M106"], M["M98"]
    E = E95._harness()
    G85 = pd.read_parquet(M98.GRADE85)
    REC = {"r": E.RECORTE_NOVO, "24": E95.RECORTE_2024, "26": M["M104"].RECORTE_2026}
    MODS_OF = {"r": E.MODELOS_UTC, "24": E95.MOD24, "26": E95.MOD24}
    RG = {g: M100.prepara_grade(E, G85, MODS_OF[g], REC[g], g) for g in M113.GRADES}
    R = RG["r"]
    R["alvo7"] = E.alvo_de(R["man"], E.FIM_NOVO, tirar=(E.TRIP_FORA,))
    idx = R["idx"]
    vig_np = R["vig"].to_numpy()
    dentro = (idx >= E.INICIO_NOVO) & (idx <= E.FIM_NOVO)
    M106.ST.update(E=E, R=R, R24=RG["24"], R26=RG["26"], vig_np=vig_np, dentro=dentro, fim26=RG["26"]["idx"][-1],
                   hv_r=float((vig_np & dentro).sum()) * 2 / 60)
    return M, E, R, {g: RG[g]["idx"] for g in M113.GRADES}


def serie_nossa(task_id, nome, idx):
    local = os.environ.get("N8_SERIES_NOSSAS")                            # pasta com <nome>.csv.gz (task do Cica)
    if local:
        arq = Path(local) / f"{nome}.csv.gz"
    else:
        from clearml import Task
        arq = Task.get_task(task_id=task_id).artifacts[nome].get_local_copy()
    s = pd.read_csv(arq, index_col=0, parse_dates=True)
    if s.index.tz is None:
        s.index = s.index.tz_localize("UTC")
    s = s.reindex(pd.DatetimeIndex(idx))
    return s["alarme"].fillna(0).astype(bool).to_numpy(), s["vigiado"].fillna(0).astype(bool).to_numpy()


def main():
    t0 = time.time()
    SAIDA.mkdir(parents=True, exist_ok=True)
    M113 = carrega_113()
    M, E, R, IDX = prepara_regua(M113)
    M110, M106, M99 = M["M110"], M["M106"], M["M99"]
    G = M113.GRADES
    print("régua pronta", f"{time.time() - t0:.0f} s", flush=True)
    ref = json.loads((PASTA / "insumos" / "res113_final.json").read_text())
    nossa = {k: {g: serie_nossa(tid, art, IDX[g]) for g in G}
             for k, (tid, art) in {"N7": (TASK_N7, "serie_so_rapido"), "N5": (TASK_N5, "serie_so_mancal")}.items()}
    cobertura = {k: {g: int(v[g][1].sum()) for g in G} for k, v in nossa.items()}
    print("pontos vigiados das nossas séries nas grades:", cobertura, flush=True)
    bracos = {"R": ("N7",), "LR": ("N5", "N7"), "L": ("N5",)}
    alvo8 = sorted(list(R["alvo7"]) + [T1803])
    res, c_v22 = {}, {}
    for c in M113.COMPS:
        cd = {g: pd.read_parquet(SV22 / f"v22_CD_{c}_{g}.parquet") for g in G}
        al = {"CD": [cd[g]["alarme_alta"].to_numpy() for g in G]}
        vg = {"CD": [cd[g]["vigiado"].to_numpy() for g in G]}
        for b, comp in bracos.items():
            al[b] = [al["CD"][i] | np.logical_or.reduce([nossa[k][g][0] for k in comp]) for i, g in enumerate(G)]
            vg[b] = [vg["CD"][i] | np.logical_or.reduce([nossa[k][g][1] for k in comp]) for i, g in enumerate(G)]
        m = {b: M110.mede_110(*al[b], *vg[b]) for b in al}
        c_v22[c] = {f: (m["CD"][f], ref["composicoes"][c]["CD"][f]) for f in M113.CAMPOS_J
                    if not M113.igual(m["CD"][f], ref["composicoes"][c]["CD"][f])}
        # variante 18/03/2025 como alvo (régua r)
        var = {}
        for b in ("CD", "R"):
            vig = pd.Series(vg[b][0], index=R["idx"])
            mm = E.mede(M99.res_de(al[b][0], vig, R["idx"]), alvo8, E.INICIO_NOVO, E.FIM_NOVO)
            als = pd.Series(al[b][0], index=R["idx"]) & vig
            _, avf = M106.avisos(als, E.INICIO_NOVO, E.FIM_NOVO, alvo8)
            var[b] = dict(det=mm["det"], avf=avf, det1803=mm["por_evento"].get(str(T1803), {}).get("det"))
        lead = {}
        for b in al:
            ev = E.P.por_evento(pd.Series(al[b][0] & vg[b][0], index=R["idx"]), list(R["alvo7"]))
            lead[b] = {str(r.trip)[:10]: (round(float(r.lead_h), 2) if r.det else None) for r in ev.itertuples()}
        res[c] = dict(m=m, var=var, lead=lead)
        print(c, {b: (m[b]["det"], m[b]["avf"], m[b]["ev"].get("2025-12-09")) for b in m}, f"{time.time() - t0:.0f} s",
              flush=True)

    ok_v22 = not any(c_v22.values())
    COMPS = M113.COMPS

    def med(b, f):
        xs = [res[c]["m"][b][f] for c in COMPS if res[c]["m"][b][f] is not None]
        return round(float(np.mean(xs)), 3) if xs else None

    def extra(b):
        xs = []
        for c in COMPS:
            cd, u = res[c]["m"]["CD"], res[c]["m"][b]
            d = (u["avf"] - cd["avf"]) + (u["av24"] - cd["av24"]) + (u["avf26"] - cd["avf26"])
            xs.append(d / ((cd["hv_r"] + cd["hv24"] + cd["hv26"]) / 730.0))
        return round(float(np.mean(xs)), 3)

    trips = list(res[COMPS[0]]["m"]["CD"]["ev"].keys())
    d_trip = {b: {t: int(sum(bool(res[c]["m"][b]["ev"][t]) for c in COMPS)) for t in trips} for b in ("CD", "R", "LR", "L")}
    for b in d_trip:
        d_trip[b]["2026-09-01"] = int(sum(bool(res[c]["m"][b]["det0109"]) for c in COMPS))
    c1 = {b: all(res[c]["m"][b]["ev"][t] for c in COMPS for t in trips if res[c]["m"]["CD"]["ev"][t]) for b in bracos}
    custo = {b: extra(b) for b in bracos}
    crit = dict(C_V22=ok_v22, C1=c1, C2={b: custo[b] <= CUSTO_MAX for b in bracos},
                H_R=d_trip["R"]["2025-12-09"] == len(COMPS))
    passa_r = ok_v22 and c1["R"] and crit["C2"]["R"] and crit["H_R"]
    out = dict(
        criterios=crit, custo_extra_mes=custo,
        veredito=("INVÁLIDO (C_V22)" if not ok_v22 else
                  "R PASSA: a camada rápida é candidata a complemento da v2.2 (sombra)" if passa_r else
                  "R NÃO PASSA: " + ", ".join(k for k, v in (("C1", c1["R"]), ("C2", crit["C2"]["R"]),
                                                             ("H_R", crit["H_R"])) if not v)),
        LR=("CABE NO CUSTO" if ok_v22 and c1["LR"] and crit["C2"]["LR"] else "NÃO CABE"),
        dist={b: {f: med(b, f) for f in ("det", "det5", "inicio", "banda", "avf", "avfm", "av24", "avf26", "horas")}
              for b in ("CD", "R", "LR", "L")},
        D_TRIP=d_trip,
        lead_medio={b: {t: (lambda xs: round(float(np.mean(xs)), 2) if xs else None)(
            [res[c]["lead"][b][t] for c in COMPS if res[c]["lead"][b] and res[c]["lead"][b].get(t) is not None])
            for t in trips} for b in ("CD", "R", "LR", "L")},
        variante_1803={b: dict(det_medio=round(float(np.mean([res[c]["var"][b]["det"] for c in COMPS])), 3),
                               avf_medio=round(float(np.mean([res[c]["var"][b]["avf"] for c in COMPS])), 3),
                               pega_1803=int(sum(bool(res[c]["var"][b]["det1803"]) for c in COMPS))) for b in ("CD", "R")},
        C_V22_dif={c: {f: str(v) for f, v in d.items()} for c, d in c_v22.items() if d},
        cobertura_nossas_series=cobertura, segundos=round(time.time() - t0))
    (SAIDA / "n8_resultado.json").write_text(json.dumps(dict(out, composicoes={c: res[c] for c in COMPS}), indent=1,
                                                        ensure_ascii=False, default=str))
    for k in ("criterios", "custo_extra_mes", "dist", "D_TRIP", "lead_medio", "variante_1803", "veredito", "LR"):
        print(k.upper(), json.dumps(out[k], ensure_ascii=False, default=str), flush=True)


if __name__ == "__main__":
    main()
