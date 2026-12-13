#!/usr/bin/env python3
"""K1 -- comparação justa: a pipeline OCSVM de produção (com E5) medida NA RÉGUA DO THALLYS (mede_110), lado a lado com
a v2.2. Local, sem treino.

PRÉ-REGISTRO (13/12/2026, commitado antes de cruzar as séries)
Pergunta (pedido do usuário, 13/12): "acertávamos bem mais que o Thallys, mas com muito mais FP". Os números que
  sustentam isso vêm de réguas diferentes: a nossa (8/8, 2,816 FP/mês) funde episódios a < 2 h, conta 8 trips (inclui o
  elétrico de 26/02/2026) e divide por mês de estado `on`; a dele (v2.2: 6,75 de 7, 1,19 aviso falso/mês) funde avisos
  a < 48 h, tira o 26/02/2026 do alvo e divide por 730 h vigiadas. K1 mede as duas na mesma régua.
JÁ VISTO, DECLARADO: todos os números da OCSVM na nossa régua (A0-H1, T-a, F1); a v2.2 na régua dele (N8, N13,
  res113_final); a lista de trips. Nenhuma série da OCSVM foi levada à grade do Thallys antes deste pré-registro.

SÉRIES
  OC   a pipeline final de produção com E5: `f1_congelado.decide` sobre os canais de `point_anomalies_final.csv`
       (01/07/2024 00:00 a 20/04/2026 00:00, hora local). Alarme = decisão final; vigiado = operational_state == "on".
       Hora local + 3 h = UTC (conferido no C0b). Levada às grades r e 24 por reindexação exata nos instantes de 2 min
       (os episódios têm >= 45 min, então a perda é só de borda); fora da cobertura: sem alarme e não vigiado. A grade
       26 (mai-nov/2026) fica vazia: é o K2 (F1 na remessa).
  V22  a v2.2, série da PESQUISA (CD do EXP 113, `series_v22/`, 16 composições), como no N8. Principal = média das 16;
       a composição 0000 vai junto.
MEDIDA: `mede_110` (EXP 110): alvo = 7 trips de fev/2025-abr/2026 (26/02/2026 fora do alvo: aviso que o toca conta como
  falso), detecção = episódio toca [T-48 h, T], início/banda, avisos = episódios fundidos a < 48 h, por 730 h vigiadas,
  p_acaso (chance de uma janela de 48 h qualquer ter alarme) e P = binomial(det | 7, p_acaso).
DUAS VERSÕES DO DENOMINADOR
  A (principal, "como cada um roda"): cada série com o seu vigiado.
  B (mesmo denominador): as duas com vigiado = vigiado_OC E vigiado_V22.
  No trecho 24, a V22 é restrita à cobertura da OC (>= 01/07/2024 03:00 UTC). Lembrete: na OC, 07/2024-06/2025 é
  período de treino (dentro da amostra); a v2.2 é causal (bundles só com o passado).
FORA DA AMOSTRA DA OC: régua r a partir de 01/07/2025 03:00 UTC (trips 04/11 e 09/12/2025): det e avisos falsos/730 h.

CONTROLES (bloqueantes)
  C0a  OC na nossa régua = produção com E5: 8/8, 41 FP, 2,816 FP/mês.
  C0b  fuso: os trips da lista da OC + 3 h caem a <= 2 min dos 7 alvos da régua r.
  C0c  V22: mede_110 = res113_final nas 16 composições (como no N8).
HIPÓTESES (régua r, versão A, V22 = média das 16)
  H1 detecção: OC "detecta mais" se det_OC >= det_V22 + 0,5; "menos" se det_OC <= det_V22 - 0,5; senão "empata".
  H2 custo: razão = avfm_OC / avfm_V22. "OC mais cara" se >= 1,5; "parecida" se entre 0,67 e 1,5; "mais barata" se <= 0,67.
  H3 acaso: cada série "acima do acaso" se P <= 0,05.
  LEITURA: a lembrança ("acerta mais, FP bem maior") se confirma só com H1 = mais e H2 = mais cara.
DESCRITIVO: versão B; trecho 24 (avisos/730 h); fora da amostra da OC; lead por trip; horas em alarme; variante com o
  26/02/2026 como alvo (a régua da OC); lista dos avisos falsos da OC na régua r (para o K3 e o diário).
EXPECTATIVAS: C0 ~90 %. det_OC = 7 ~65 % (o 26/02 não conta; o risco é a fusão de 48 h ou o vigiado). H1 "empata"
  ~80 % (a v2.2 já tem 6,75 de 7). H2 "mais cara" ~60 %, "parecida" ~35 %. H3: V22 acima do acaso ~85 %; OC ~45 % (o
  canal 4 fica aceso ~47 % do tempo e infla p_acaso).
RESULTADO (13/12/2026, local; pré-registro c437397, correção de execução no C0b sem mudar critérios). C0a, C0b
  (0 min nos 7) e C0c (16 de 16) PASSAM.
  Versão A (régua r):   det   início banda avisos falsos  /730 h  horas em alarme  p_acaso   P
    V22 (média 16)     6,75   5,0   4,0     13,25        1,185      1.531          0,19    <0,001
    OC                 7      7     7       46           4,061        124          0,27     0,0001
  H1 EMPATA (7 contra 6,75). H2 OC MAIS CARA (razão 3,43). H3: as duas acima do acaso (V22 nas 16 composições).
  Versão B (mesmo vigiado): OC 6 de 7, banda 5, 26 avisos falsos (2,36/730 h); V22 6,75, 1,25/730 h.
  Trecho 24 (07/2024-01/2025, treino da OC): OC 5,25 avisos/730 h, V22 0,63.
  Fora da amostra da OC (jul/2025-abr/2026): OC 2 de 2, 3,63/730 h; V22 1,75 de 2, 1,16/730 h.
  Lead (h): OC 33,8 / 31,2 / 43,2 / 19,8 / 36,7 / 13,7 / 8,3; V22 48,0 / 39,6 / 27,3 / 27,0 / 37,5 / 8,8 / 31,4 (12 de 16).
  Com o 26/02/2026 como alvo: OC 8 de 8 e 45 avisos falsos; V22 7,25.
  PLACAR: ACERTEI C0, det_OC = 7 (~65 %), H1 empata (~80 %), H2 mais cara (~60 %), H3 da V22. ERREI: H3 da OC (dei
  ~45 % para ficar acima do acaso; ficou). Não previ a perda de 1 trip na versão B nem as horas em alarme 12 vezes menores na OC.
  LEITURA: na mesma régua a OC não detecta mais (7 contra 6,75), mas tem toda a antecedência dentro da banda (7 de 7,
  contra 4). O custo depende da unidade: em número de avisos falsos a OC é 3,4 vezes mais cara; em horas de alarme é ~12
  vezes mais barata, porque os avisos dela são curtos (~1-2 h) e os da v2.2 duram dias. A lembrança "acerta mais e tem
  muito mais FP" vale só em parte: muito mais avisos, não mais trips.
LIMITES: 7 trips; as duas pipelines tiveram a camada de decisão escolhida olhando esses trips; a OC é dentro da amostra
  até 06/2025. O teste limpo é o K2 (dado novo).

Uso (duas etapas, processos separados por memória):
  ~/miniconda3/bin/python frente_ocsvm/k1_comparacao_justa.py serie
  ~/miniconda3/bin/python frente_ocsvm/k1_comparacao_justa.py regua <insumos do Thallys> <series_v22> <saida>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
SERIE = AQUI / "dados" / "k1" / "oc_utc.parquet"
H3 = pd.Timedelta(hours=3)
COB_INI = pd.Timestamp("2024-07-01 03:00", tz="UTC")
SPLIT_UTC = pd.Timestamp("2025-07-01 03:00", tz="UTC")
N8_DIR = Path.home() / "FRENTE_THALLYS/pacote-respostas-engenharia/testes_remessa_dez2026"
SENSORES = Path.home() / ".clearml/cache/storage_manager/datasets/ds_a97ba56ba14840fbb1125c2a82f883c9/sensores_full_2024_2026_30s.csv"


def serie():
    sys.path.insert(0, str(AQUI))
    import comum as C
    import f1_congelado as F
    df = C.carrega_canais()
    pontos = {g: pd.DataFrame({"is_anom_point": df[f"canal_{g}"].astype(bool), "operational_state": df["operational_state"]})
              for g in ("temperatura", "vibracao", "oleo_pressao")}
    cat = F.le_catalogo(C.DADOS / "alarmes_selecionados_turbina_a.csv")
    txt = F.le_texto(str(SENSORES))
    ft = F.le_trips(C.DADOS / "alarmes_francisco_falhas.csv")
    canais, final, op, cls, met = F.decide(pontos, cat, txt, ft)
    ftp = ft[(ft >= op.index.min()) & (ft <= op.index.max())].reset_index(drop=True)
    P = C.por_trip(cls, ftp)
    c0a = dict(det=int(P.deteccao.notna().sum()), fp=int((cls.classe == "falso_positivo").sum()),
               fp_mes=round(float(met["falso_positivo_por_mes"]), 3))
    c0a["ok"] = c0a["det"] == 8 and c0a["fp"] == 41 and abs(c0a["fp_mes"] - 2.816) < 0.001
    out = pd.DataFrame({"alarme": final.astype(bool), "vigiado": (op == "on"),
                        **{f"c_{g}": canais[g].astype(bool) for g in canais}})
    out.index = (pd.DatetimeIndex(out.index) + H3).tz_localize("UTC")
    SERIE.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(SERIE)
    (SERIE.parent / "serie_info.json").write_text(json.dumps(dict(
        C0a=c0a, trips_oc_utc=[str(t + H3) for t in ft], inicio=str(out.index[0]), fim=str(out.index[-1])), indent=1))
    print("C0a", c0a, "| série", out.shape, out.index[0], out.index[-1], flush=True)


def regua(pasta, sv22, saida):
    sys.argv = [sys.argv[0], str(pasta), str(sv22), str(saida)]
    sys.path.insert(0, str(N8_DIR))
    import n8_v22_mais_mancal as N8
    from regua import metricas as MT
    saida = Path(saida)
    saida.mkdir(parents=True, exist_ok=True)
    info = json.loads((SERIE.parent / "serie_info.json").read_text())
    M113 = N8.carrega_113()
    M, E, R, IDX = N8.prepara_regua(M113)
    M110, M106, M99 = M["M110"], M["M106"], M["M99"]
    G = M113.GRADES
    assert tuple(G) == ("r", "24", "26"), G
    alvo7 = list(R["alvo7"])

    # C0b fuso
    oc_trips = [pd.Timestamp(t).tz_localize("UTC") for t in info["trips_oc_utc"]]
    c0b = {str(t): min(abs((t - x).total_seconds()) for x in oc_trips) / 60 for t in alvo7}
    c0b_ok = all(v <= 2 for v in c0b.values())

    oc = pd.read_parquet(SERIE, columns=["alarme", "vigiado"])

    def leva(idx):
        s = oc.reindex(pd.DatetimeIndex(idx))
        return s["alarme"].fillna(False).astype(bool).to_numpy(), s["vigiado"].fillna(False).astype(bool).to_numpy()

    OC = {g: leva(IDX[g]) for g in G}
    cob24 = np.asarray(pd.DatetimeIndex(IDX["24"]) >= COB_INI)
    ref = json.loads((Path(pasta) / "insumos" / "res113_final.json").read_text())
    idx_r = pd.DatetimeIndex(IDX["r"])
    dentro = np.asarray(M106.ST["dentro"])
    fora = dentro & np.asarray(idx_r >= SPLIT_UTC)
    T_FORA = E.TRIP_FORA

    def extras(al_r, vg_r):
        als = pd.Series(al_r & vg_r, index=idx_r)
        hv_f = float((vg_r & fora).sum()) * 2 / 60
        av_f, avf_f = M106.avisos(als, SPLIT_UTC, E.FIM_NOVO, alvo7)
        ev = E.P.por_evento(als, alvo7)
        lead = {str(r.trip)[:10]: (round(float(r.lead_h), 2) if r.det else None) for r in ev.itertuples()}
        alvo8 = sorted(alvo7 + [T_FORA])
        m8 = E.mede(M99.res_de(al_r, pd.Series(vg_r, index=idx_r), idx_r), alvo8, E.INICIO_NOVO, E.FIM_NOVO)
        _, avf8 = M106.avisos(als, E.INICIO_NOVO, E.FIM_NOVO, alvo8)
        return dict(fora=dict(det=sum(1 for t in alvo7 if t >= SPLIT_UTC and lead[str(t)[:10]] is not None),
                              avf=avf_f, hv=round(hv_f, 1), avfm=round(avf_f / (hv_f / 730), 3) if hv_f else None),
                    lead=lead, var2602=dict(det=m8["det"], avf=avf8))

    def mede(al, vg):
        return M110.mede_110(*al, *vg)

    res, c0c = {}, {}
    for c in M113.COMPS:
        cd = {g: pd.read_parquet(Path(sv22) / f"v22_CD_{c}_{g}.parquet") for g in G}
        al_v = [cd[g]["alarme_alta"].to_numpy().astype(bool) for g in G]
        vg_v = [cd[g]["vigiado"].to_numpy().astype(bool) for g in G]
        m_full = mede(al_v, vg_v)
        c0c[c] = {f: (m_full[f], ref["composicoes"][c]["CD"][f]) for f in M113.CAMPOS_J
                  if not M113.igual(m_full[f], ref["composicoes"][c]["CD"][f])}
        vg_v24 = [vg_v[0], vg_v[1] & cob24, vg_v[2]]
        vA = mede(al_v, vg_v24)
        inter = [vg_v[i] & OC[g][1] for i, g in enumerate(G)]
        vB = mede(al_v, inter)
        res[c] = dict(A=vA, B=vB, ex=extras(al_v[0], vg_v[0]))
        print(c, "V22 A", vA["det"], vA["avfm"], "B", vB["det"], vB["avfm"], flush=True)
    oc_al = [OC[g][0] for g in G]
    oc_vg = [OC[g][1] for g in G]
    ocA = mede(oc_al, oc_vg)
    # versão B da OC: vigiado = OC E V22, para cada composição (o vigiado da v2.2 muda pouco entre composições)
    ocB = {}
    for c in M113.COMPS:
        cd = {g: pd.read_parquet(Path(sv22) / f"v22_CD_{c}_{g}.parquet") for g in G}
        ocB[c] = mede(oc_al, [OC[g][1] & cd[g]["vigiado"].to_numpy().astype(bool) for g in G])
    ocEx = extras(oc_al[0], oc_vg[0])

    # lista dos avisos falsos da OC (régua r, versão A)
    als = pd.Series(oc_al[0] & oc_vg[0], index=idx_r)
    rg = []
    for a, b in MT.episodios_de_serie(als.loc[E.INICIO_NOVO:E.FIM_NOVO]):
        if rg and (a - rg[-1][1]) < M106.AVISO_GAP:
            rg[-1] = (rg[-1][0], b)
        else:
            rg.append((a, b))
    lista = pd.DataFrame([dict(inicio=a, fim=b, falso=not any(a <= t and b >= t - MT.JANELA for t in alvo7)) for a, b in rg])
    lista.to_csv(saida / "k1_avisos_oc_regua_r.csv", index=False)

    COMPS = M113.COMPS

    def media(v, f):
        xs = [res[c][v][f] for c in COMPS if res[c][v][f] is not None]
        return round(float(np.mean(xs)), 3) if xs else None

    campos = ("det", "inicio", "banda", "avf", "avfm", "avm24", "horas", "p_acaso", "P")
    V22 = {v: {f: media(v, f) for f in campos} for v in ("A", "B")}
    OCt = {"A": {f: ocA.get(f) for f in campos},
           "B": {f: round(float(np.mean([ocB[c][f] for c in COMPS])), 3) for f in campos if ocA.get(f) is not None}}
    det_v, det_o = V22["A"]["det"], OCt["A"]["det"]
    H1 = "mais" if det_o >= det_v + 0.5 else ("menos" if det_o <= det_v - 0.5 else "empata")
    razao = OCt["A"]["avfm"] / V22["A"]["avfm"]
    H2 = "OC mais cara" if razao >= 1.5 else ("mais barata" if razao <= 0.67 else "parecida")
    H3 = dict(OC=ocA["P"] <= 0.05, V22=float(np.mean([res[c]["A"]["P"] for c in COMPS])) <= 0.05,
              V22_comps_acima=int(sum(res[c]["A"]["P"] <= 0.05 for c in COMPS)))
    lead_v = {t: [res[c]["ex"]["lead"][t] for c in COMPS] for t in ocEx["lead"]}
    lead_v = {t: (round(float(np.mean([x for x in v if x is not None])), 2) if any(x is not None for x in v) else None,
                  sum(x is not None for x in v)) for t, v in lead_v.items()}
    fora_v = {k: round(float(np.mean([res[c]["ex"]["fora"][k] for c in COMPS])), 3) for k in ("det", "avf", "hv", "avfm")}
    out = dict(
        C0a=info["C0a"], C0b=dict(ok=c0b_ok, min_por_trip=c0b), C0c=dict(ok=not any(c0c.values()),
                                                                         dif={c: str(d) for c, d in c0c.items() if d}),
        V22=V22, V22_0000=dict(A={f: res["0000"]["A"].get(f) for f in campos}), OC=OCt,
        H1=dict(veredito=H1, det_OC=det_o, det_V22=det_v), H2=dict(veredito=H2, razao=round(razao, 3)), H3=H3,
        fora_da_amostra=dict(OC=ocEx["fora"], V22=fora_v), lead=dict(OC=ocEx["lead"], V22_media_e_n=lead_v),
        var2602=dict(OC=ocEx["var2602"], V22=dict(det=round(float(np.mean([res[c]["ex"]["var2602"]["det"] for c in COMPS])), 3),
                                                   avf=round(float(np.mean([res[c]["ex"]["var2602"]["avf"] for c in COMPS])), 3))),
        avisos_OC=dict(total=len(lista), falsos=int(lista.falso.sum()) if len(lista) else 0),
    )
    (saida / "k1_resultado.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({k: out[k] for k in ("C0a", "C0b", "C0c", "V22", "OC", "H1", "H2", "H3", "fora_da_amostra")},
                     indent=1, default=str))


if __name__ == "__main__":
    if sys.argv[1] == "serie":
        serie()
    else:
        regua(*sys.argv[2:5])
