#!/usr/bin/env python3
"""N13 -- níveis de alerta e curva de orçamento de avisos falsos (v2.2 + sombra do mancal), na régua do Thallys.

POR QUÊ (11/12/2026)
  Os avisos falsos não vão cair muito mais mexendo no modelo (avaliação do supervisor, coerente com N8/N12). A proposta
  é apresentá-los como ALERTA em níveis, com um orçamento (teto) de avisos falsos por mês por nível. Duas perguntas:
  (1) Um nível "corroborado" (duas ou mais camadas concordando) acerta mais que um nível "uma camada só"? Se não, os
  níveis por concordância não informam nada ao operador. (2) Para cada teto de avisos falsos por mês, qual combinação de
  camadas detecta mais trips? É a curva que permite ao supervisor escolher o limite.

ENTRADAS (as mesmas do N8, task af6e4f324583409ea365b6ea1c07d2ae): séries da v2.2 (CD, EXP 113 refeito, 16
  composições; artefato `series_v22` do N8 no Cica), N5 `serie_so_mancal` (lenta, L), N7 `serie_so_rapido` (rápida, R),
  e a régua do Thallys (mede_110: grades r, 24 e 26; 7 trips na grade r).

NÍVEIS (séries de alarme; o vigiado de cada uma = OU dos vigiados das camadas que entram):
  CD, L, R, CD|R (a pipeline oficial), CD|L, CD|L|R.
  Memória de 24 h: a camada k está "recente" em t se teve alarme em (t - 24 h, t] (dentro da sua série, 2 min).
  DUPLA(t)  = (CD|L|R)(t) E (número de camadas recentes em t >= 2)          -> nível "corroborado"
  UNICA(t)  = (CD|L|R)(t) E NÃO DUPLA(t)                                     -> nível "atenção"

MEDIDAS (por nível e composição, mede_110): det (de 7, grade r), avf (avisos falsos, grade r), av24, avf26, horas
  vigiadas hv_r, hv24, hv26. Taxa de avisos falsos total fpm = (avf + av24 + avf26) / ((hv_r + hv24 + hv26) / 730).
  Precisão na grade r: prec = det / (det + avf) (trip detectado contra aviso falso; aproximação: um trip = um aviso).
  Tudo em média nas 16 composições.

CRITÉRIOS (fixados antes)
  C_V22 (bloqueante): mede_110 de CD = res113_final em todas as composições (como no N8). Falha -> INVÁLIDO.
  C_OF  (bloqueante): CD|R reproduz o braço R do N8 (det e avfm médios iguais a 0,001). Falha -> INVÁLIDO.
  H1 (decisão): r = prec(DUPLA) / prec(UNICA), com as precisões médias nas 16 composições.
     r >= 1,5 -> "OS NÍVEIS POR CONCORDÂNCIA SEPARAM"; r <= 1,1 -> "NÃO SEPARAM"; entre os dois -> "SEPARAÇÃO FRACA".
     Se prec(UNICA) = 0 e prec(DUPLA) > 0 -> SEPARAM.
  H2 (descritivo): curva de orçamento: para os tetos {0,25; 0,5; 0,75; 1,0; 1,25; 1,5; 2,0} avisos falsos por mês,
     o nível (dos 8 acima) de maior det médio com fpm médio <= teto (empate: menor fpm); e a fronteira de Pareto
     (det médio x fpm médio). Precisão e fpm de cada camada sozinha (CD, L, R).

EXPECTATIVAS: C_V22 e C_OF passam ~95 %. H1: SEPARAM ~40 %, FRACA ~30 %, NÃO SEPARAM ~30 % (concordância costuma
  marcar rampas longas, que são os trips de mancal; mas 08/04/2026 teve v2.2 e lenta juntas sem trip). Na curva, CD|R
  na fronteira de Pareto ~70 %.

JÁ VISTO, DECLARADO: resultados do N8 (CD, R, LR, L), do N12 e a lista de episódios da composição 0000 do relatório
  técnico (8 acertos e 20 avisos falsos na união; 08/04/2026 com v2.2 e lenta). Nenhuma série DUPLA/UNICA foi medida.

LIMITES: 7 trips na grade r (cada um ~14 pontos de det); a régua usa o registro de 10 trips, e o N12 mostrou 30
  paradas com proteção fora dele; os tetos de orçamento são ilustrativos até a operação dar os custos.

Uso (local):
  python n13_niveis_de_alerta.py <pasta insumos do Thallys, com data_local montado> <pasta das séries v22> <saída>
"""
import json
import sys
import time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import n8_v22_mais_mancal as N8  # noqa: E402  (lê PASTA, SV22, SAIDA de sys.argv[1:4] e prepara o ambiente)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

TETOS = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
NIVEIS = ["CD", "L", "R", "CD|R", "CD|L", "CD|L|R", "DUPLA", "UNICA"]
MEM = "24h"


def recente(a, idx):
    s = pd.Series(a.astype(np.int8), index=pd.DatetimeIndex(idx))
    return s.rolling(MEM).max().fillna(0).to_numpy().astype(bool)


def main():
    t0 = time.time()
    N8.SAIDA.mkdir(parents=True, exist_ok=True)
    M113 = N8.carrega_113()
    M, E, R, IDX = N8.prepara_regua(M113)
    M110 = M["M110"]
    G = M113.GRADES
    ref = json.loads((N8.PASTA / "insumos" / "res113_final.json").read_text())
    nossa = {k: {g: N8.serie_nossa(tid, art, IDX[g]) for g in G}
             for k, (tid, art) in {"R": (N8.TASK_N7, "serie_so_rapido"), "L": (N8.TASK_N5, "serie_so_mancal")}.items()}
    rec_s = {k: {g: recente(nossa[k][g][0], IDX[g]) for g in G} for k in ("L", "R")}
    res, c_v22 = {}, {}
    for c in M113.COMPS:
        cd = {g: pd.read_parquet(N8.SV22 / f"v22_CD_{c}_{g}.parquet") for g in G}
        al = {"CD": [cd[g]["alarme_alta"].to_numpy() for g in G], "L": [nossa["L"][g][0] for g in G],
              "R": [nossa["R"][g][0] for g in G]}
        vg = {"CD": [cd[g]["vigiado"].to_numpy() for g in G], "L": [nossa["L"][g][1] for g in G],
              "R": [nossa["R"][g][1] for g in G]}
        for nome in ("CD|R", "CD|L", "CD|L|R"):
            ks = nome.split("|")
            al[nome] = [np.logical_or.reduce([al[k][i] for k in ks]) for i in range(len(G))]
            vg[nome] = [np.logical_or.reduce([vg[k][i] for k in ks]) for i in range(len(G))]
        al["DUPLA"], al["UNICA"] = [], []
        for i, g in enumerate(G):
            n_rec = recente(al["CD"][i], IDX[g]).astype(int) + rec_s["L"][g].astype(int) + rec_s["R"][g].astype(int)
            u = al["CD|L|R"][i]
            al["DUPLA"].append(u & (n_rec >= 2))
            al["UNICA"].append(u & ~(n_rec >= 2))
        vg["DUPLA"] = vg["UNICA"] = vg["CD|L|R"]
        m = {b: M110.mede_110(*al[b], *vg[b]) for b in NIVEIS}
        c_v22[c] = {f: (m["CD"][f], ref["composicoes"][c]["CD"][f]) for f in M113.CAMPOS_J
                    if not M113.igual(m["CD"][f], ref["composicoes"][c]["CD"][f])}
        res[c] = {b: dict(det=m[b]["det"], avf=m[b]["avf"], av24=m[b]["av24"], avf26=m[b]["avf26"], avfm=m[b]["avfm"],
                          hv=m[b]["hv_r"] + m[b]["hv24"] + m[b]["hv26"], ev=m[b]["ev"]) for b in NIVEIS}
        print(c, {b: (res[c][b]["det"], res[c][b]["avf"]) for b in NIVEIS}, f"{time.time() - t0:.0f} s", flush=True)

    COMPS = M113.COMPS

    def fpm(b, c):
        x = res[c][b]
        return (x["avf"] + x["av24"] + x["avf26"]) / (x["hv"] / 730.0)

    def prec(b, c):
        x = res[c][b]
        return x["det"] / (x["det"] + x["avf"]) if (x["det"] + x["avf"]) else 0.0

    tab = {b: dict(det=round(float(np.mean([res[c][b]["det"] for c in COMPS])), 3),
                   avfm=round(float(np.mean([res[c][b]["avfm"] for c in COMPS])), 3),
                   fpm=round(float(np.mean([fpm(b, c) for c in COMPS])), 3),
                   prec=round(float(np.mean([prec(b, c) for c in COMPS])), 3)) for b in NIVEIS}
    ok_v22 = not any(c_v22.values())
    n8 = json.loads((AQUI / "n8_resultado.json").read_text()) if (AQUI / "n8_resultado.json").exists() else None
    if n8 is None:
        from clearml import Task
        n8 = json.loads(Path(Task.get_task(task_id="af6e4f324583409ea365b6ea1c07d2ae")
                             .artifacts["n8_resultado"].get_local_copy()).read_text())
    ref_r = n8["dist"]["R"]
    ok_of = abs(tab["CD|R"]["det"] - ref_r["det"]) <= 1e-3 and abs(tab["CD|R"]["avfm"] - ref_r["avfm"]) <= 1e-3
    pd_, pu = tab["DUPLA"]["prec"], tab["UNICA"]["prec"]
    if pu == 0:
        r = float("inf") if pd_ > 0 else 1.0
    else:
        r = pd_ / pu
    h1 = "OS NÍVEIS POR CONCORDÂNCIA SEPARAM" if r >= 1.5 else "NÃO SEPARAM" if r <= 1.1 else "SEPARAÇÃO FRACA"
    curva = {}
    for teto in TETOS:
        cab = [b for b in NIVEIS if tab[b]["fpm"] <= teto]
        curva[str(teto)] = (sorted(cab, key=lambda b: (-tab[b]["det"], tab[b]["fpm"]))[0] if cab else None)
    pareto = [b for b in NIVEIS if not any(tab[o]["det"] >= tab[b]["det"] and tab[o]["fpm"] <= tab[b]["fpm"] and
                                           (tab[o]["det"] > tab[b]["det"] or tab[o]["fpm"] < tab[b]["fpm"]) for o in NIVEIS)]
    trips = list(res[COMPS[0]]["CD"]["ev"].keys())
    d_trip = {b: {t: int(sum(bool(res[c][b]["ev"][t]) for c in COMPS)) for t in trips} for b in NIVEIS}
    out = dict(criterios=dict(C_V22=ok_v22, C_OF=ok_of, C_OF_ref=ref_r),
               H1=dict(veredito=h1, razao=r, prec_dupla=pd_, prec_unica=pu),
               tabela=tab, curva_orcamento=curva, pareto=pareto, D_TRIP=d_trip,
               veredito=(h1 if ok_v22 and ok_of else "INVÁLIDO"),
               C_V22_dif={c: {f: str(v) for f, v in d.items()} for c, d in c_v22.items() if d},
               segundos=round(time.time() - t0))
    (N8.SAIDA / "n13_resultado.json").write_text(json.dumps(dict(out, composicoes=res), indent=1, ensure_ascii=False,
                                                            default=str))
    for k in ("criterios", "H1", "tabela", "curva_orcamento", "pareto", "D_TRIP", "veredito"):
        print(k.upper(), json.dumps(out[k], ensure_ascii=False, default=str), flush=True)


if __name__ == "__main__":
    main()
