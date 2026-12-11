#!/usr/bin/env python3
"""N14, etapa 2: mede a Lrel na régua do Thallys (mede_110, 16 composições), com os níveis do N13.
Pré-registro e critérios no cabeçalho de n14_mancal_relativo.py. N14_COMPS (lista separada por vírgula) restringe as
composições: só para conferir a execução, nunca no resultado.

Uso: python n14_regua.py <pasta insumos do Thallys> <pasta das séries v22> <saída>   (N8_SERIES_NOSSAS com as séries)
"""
import json
import os
import sys
import time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import n8_v22_mais_mancal as N8  # noqa: E402  (lê PASTA, SV22, SAIDA de sys.argv[1:4])

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

NIVEIS = ["L", "Lrel", "CD|L|R", "CD|Lrel|R", "DUPLA", "UNICA", "DUPLA_rel", "UNICA_rel"]
MEM = "24h"


def recente(a, idx):
    return pd.Series(a.astype(np.int8), index=pd.DatetimeIndex(idx)).rolling(MEM).max().fillna(0).to_numpy().astype(bool)


def main():
    t0 = time.time()
    N8.SAIDA.mkdir(parents=True, exist_ok=True)
    M113 = N8.carrega_113()
    M, E, R, IDX = N8.prepara_regua(M113)
    M110 = M["M110"]
    G = M113.GRADES
    fontes = {"R": (N8.TASK_N7, "serie_so_rapido"), "L": (N8.TASK_N5, "serie_so_mancal"),
              "Lrel": (None, "serie_so_mancal_rel")}
    nossa = {k: {g: N8.serie_nossa(tid, art, IDX[g]) for g in G} for k, (tid, art) in fontes.items()}
    rec = {k: {g: recente(nossa[k][g][0], IDX[g]) for g in G} for k in nossa}
    comps = os.environ.get("N14_COMPS", "").split(",") if os.environ.get("N14_COMPS") else M113.COMPS
    res = {}
    for c in comps:
        cd = {g: pd.read_parquet(N8.SV22 / f"v22_CD_{c}_{g}.parquet") for g in G}
        al = {"CD": [cd[g]["alarme_alta"].to_numpy() for g in G]}
        vg = {"CD": [cd[g]["vigiado"].to_numpy() for g in G]}
        for k in nossa:
            al[k] = [nossa[k][g][0] for g in G]
            vg[k] = [nossa[k][g][1] for g in G]
        for nome in ("CD|L|R", "CD|Lrel|R"):
            ks = nome.split("|")
            al[nome] = [np.logical_or.reduce([al[k][i] for k in ks]) for i in range(len(G))]
            vg[nome] = [np.logical_or.reduce([vg[k][i] for k in ks]) for i in range(len(G))]
        for suf, lk, un in (("", "L", "CD|L|R"), ("_rel", "Lrel", "CD|Lrel|R")):
            al["DUPLA" + suf], al["UNICA" + suf] = [], []
            for i, g in enumerate(G):
                n = recente(al["CD"][i], IDX[g]).astype(int) + rec[lk][g].astype(int) + rec["R"][g].astype(int)
                al["DUPLA" + suf].append(al[un][i] & (n >= 2))
                al["UNICA" + suf].append(al[un][i] & ~(n >= 2))
            vg["DUPLA" + suf] = vg["UNICA" + suf] = vg[un]
        m = {b: M110.mede_110(*al[b], *vg[b]) for b in NIVEIS}
        res[c] = {b: dict(det=m[b]["det"], avf=m[b]["avf"], av24=m[b]["av24"], avf26=m[b]["avf26"], avfm=m[b]["avfm"],
                          hv=m[b]["hv_r"] + m[b]["hv24"] + m[b]["hv26"], ev=m[b]["ev"]) for b in NIVEIS}
        lead = {}
        for b in ("L", "Lrel"):
            ev = E.P.por_evento(pd.Series(al[b][0] & vg[b][0], index=R["idx"]), list(R["alvo7"]))
            lead[b] = {str(r.trip)[:10]: (round(float(r.lead_h), 2) if r.det else None) for r in ev.itertuples()}
        res[c]["lead"] = lead
        print(c, {b: (res[c][b]["det"], res[c][b]["avf"]) for b in NIVEIS}, f"{time.time() - t0:.0f} s", flush=True)

    def fpm(b, c):
        x = res[c][b]
        return (x["avf"] + x["av24"] + x["avf26"]) / (x["hv"] / 730.0)

    def prec(b, c):
        x = res[c][b]
        return x["det"] / (x["det"] + x["avf"]) if (x["det"] + x["avf"]) else 0.0

    mean = lambda f, b: round(float(np.mean([f(b, c) for c in comps])), 3)  # noqa: E731
    tab = {b: dict(det=mean(lambda b, c: res[c][b]["det"], b), avfm=mean(lambda b, c: res[c][b]["avfm"], b),
                   fpm=mean(fpm, b), prec=mean(prec, b)) for b in NIVEIS}
    n8 = json.loads((AQUI / "n8_resultado.json").read_text())["dist"]
    ok_b = all(abs(tab[a]["det"] - n8[b]["det"]) <= 1e-3 and abs(tab[a]["avfm"] - n8[b]["avfm"]) <= 1e-3
               for a, b in (("L", "L"), ("CD|L|R", "LR")))
    e1 = json.loads(Path(os.environ["N14_ETAPA1"]).read_text()) if os.environ.get("N14_ETAPA1") else {}
    ok_a = bool(e1.get("C0a", {}).get("ok"))
    L, Lr, D, Dr = tab["L"], tab["Lrel"], tab["DUPLA"], tab["DUPLA_rel"]
    if (Lr["det"] >= L["det"] and Lr["fpm"] <= 0.8 * L["fpm"]) or (Lr["det"] >= L["det"] + 1 and Lr["fpm"] <= L["fpm"]):
        h1 = "MELHOR"
    elif Lr["det"] < L["det"] and Lr["fpm"] > 0.8 * L["fpm"]:
        h1 = "PIOR"
    else:
        h1 = "TROCA"
    if (Dr["det"] >= D["det"] and Dr["prec"] >= D["prec"] + 0.05) or (Dr["det"] >= D["det"] + 0.5 and Dr["fpm"] <= D["fpm"]):
        h2 = "MELHORA"
    elif Dr["det"] < D["det"] and Dr["prec"] <= D["prec"]:
        h2 = "PIORA"
    else:
        h2 = "NEUTRO"
    if not (ok_a and ok_b):
        ver = "INVÁLIDO"
    elif h1 == "MELHOR" or h2 == "MELHORA":
        ver = "Lrel CANDIDATA à sombra-mancal/4 (exige TI_0323 no export; falta teste funcional)"
    else:
        ver = "A LENTA FICA COMO ESTÁ"
    trips = list(res[comps[0]]["L"]["ev"].keys())
    d_trip = {b: {t: int(sum(bool(res[c][b]["ev"][t]) for c in comps)) for t in trips} for b in NIVEIS}
    out = dict(criterios=dict(C0a=e1.get("C0a"), C0b=ok_b, C0b_ref={k: n8[k] for k in ("L", "LR")}),
               calibracao={k: e1.get("calibracao", {}).get(k) for k in ("Lrel", "ep_mes", "meses")},
               H1=h1, H2=h2, veredito=ver, tabela=tab, D_TRIP=d_trip,
               lead_c0={b: res[comps[0]]["lead"][b] for b in ("L", "Lrel")}, composicoes_usadas=comps,
               segundos=round(time.time() - t0))
    (N8.SAIDA / "n14_resultado.json").write_text(json.dumps(dict(out, composicoes=res), indent=1, ensure_ascii=False,
                                                            default=str))
    for k in ("criterios", "calibracao", "tabela", "D_TRIP", "lead_c0", "H1", "H2", "veredito"):
        print(k.upper(), json.dumps(out[k], ensure_ascii=False, default=str), flush=True)


if __name__ == "__main__":
    main()
