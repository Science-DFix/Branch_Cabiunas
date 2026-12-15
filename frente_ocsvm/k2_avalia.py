#!/usr/bin/env python3
"""K2, avaliação. Commitado ANTES de abrir os artefatos da task do K2 (k2_pontos, k2_episodios, k2_metrics). Critérios do
pré-registro (k2_f1_remessa.py, c437397, e o F1, 3d10b16) e emendas (k2_cica.py), sem mudança.

PERÍODO NOVO: instantes depois de 20/04/2026 00:00 (hora local). O período de referência só aquece as janelas; os
  episódios são os da série inteira (C.avalia), e entram no período novo os que começam depois desse instante.
P1  trips novos (FALHA_CURADA depois de 20/04/2026; na remessa, só o 01/09/2026): detecção e antecedência. Com < 4
    trips novos, só relatado.
P2  FP/mês no período novo (FP = episódios `falso_positivo`; mês = dias em `on` / 30,4375) <= 4,3 -> PASSA; IC de
    Poisson exato de 95 %.
S1  canal 4 sem PI_6240319_AL: APROVADA se mantém todos os trips novos que a congelada detecta e corta >= 25 % dos FP
    do período novo.
S2  prioridade "dois modelos": episódio ALTA se >= 2 dos 3 canais OCSVM ativos no mesmo instante dentro dele.
S3  prioridade "alerta repetido": episódio ALTA se outro episódio terminou nos 7 d antes do seu início.
    S2/S3 APROVADAS se todo trip novo detectado tem episódio de detecção em ALTA e >= 30 % dos FP novos ficam em BAIXA.
RÉGUA DO THALLYS (mede_110, trecho 26 = 01/05-21/11/2026): OC (alarme = decisão final, vigiado = `on`, hora local + 3 h)
    contra a v2.2 da pesquisa (CD do EXP 113, 16 composições) e a do pacote (EXP 117, `serie_lote.parquet`:
    `is_anomaly`, todas as prioridades, e o `vigiado` dela). OC "comparável" se avfm26_OC <= 1,5 x avfm26 da v2.2 da
    pesquisa (média das 16); senão "mais cara". 01/09/2026: det e lead, só relatados.
CONSISTÊNCIA (não muda veredito): as métricas recalculadas da série inteira = `k2_metrics.json` da task.

Uso: ~/miniconda3/bin/python frente_ocsvm/k2_avalia.py <artefatos da task> <insumos do Thallys> <series_v22> \
        <serie_lote.parquet> <saida>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
NOVO = pd.Timestamp("2026-04-20")
H3 = pd.Timedelta(hours=3)
N8_DIR = Path.home() / "FRENTE_THALLYS/pacote-respostas-engenharia/testes_remessa_dez2026"
TAG_S1 = "PI_6240319_AL"


def poisson_ic(k, exp):
    lo = chi2.ppf(0.025, 2 * k) / 2 if k > 0 else 0.0
    return round(lo / exp, 3), round(chi2.ppf(0.975, 2 * k + 2) / 2 / exp, 3)


def nossa_regua(art: Path):
    import comum as C
    import f1_congelado as F
    df = pd.read_parquet(art / "k2_pontos.parquet")
    idx, op = df.index, df["operational_state"]
    ft = F.le_trips(art / "trips_k2.csv")
    ft = ft[(ft >= idx.min()) & (ft <= idx.max())].reset_index(drop=True)
    can = {c: df[c].astype(bool) for c in C.CANAIS}
    fin = df["is_anom_point"].astype(bool)
    cls, met = C.avalia(fin, op, ft)
    ref = json.loads((art / "k2_metrics.json").read_text())
    consist = {k: (met[k], ref[k]) for k in ("falhas_detectadas", "n_episodios_falso_positivo", "n_episodios_inconclusivo")
               if met[k] != ref[k]}
    novos = ft[ft > NOVO].reset_index(drop=True)
    meses = C.compute_operational_period_days(pd.DataFrame({"operational_state": op[idx > NOVO]})) / 30.4375

    def recorte(c):
        n = c[c.start > NOVO]
        pt = C.por_trip(c, novos)
        return n, pt, int((n.classe == "falso_positivo").sum())

    n0, pt0, fp0 = recorte(cls)
    P1 = dict(n_trips=len(novos), det=int(pt0.deteccao.notna().sum()),
              por_trip=[dict(trip=str(r.trip), det=bool(pd.notna(r.deteccao)), lead_h=None if pd.isna(r.lead_h) else r.lead_h)
                        for r in pt0.itertuples()],
              veredito="só relatado (< 4 trips novos)" if len(novos) < 4 else
              ("PASSA" if pt0.deteccao.notna().mean() >= 0.75 else "FALHA"))
    fpm = fp0 / meses
    P2 = dict(fp=fp0, meses_on=round(meses, 2), fp_mes=round(fpm, 3), ic95=poisson_ic(fp0, meses),
              veredito="PASSA" if fpm <= 4.3 else "FALHA", inconclusivos=int((n0.classe == "inconclusivo").sum()),
              episodios=len(n0))

    # S1: canal 4 sem o PI_6240319_AL
    cat = F.le_catalogo(art / "catalogo_k2.csv")
    c4 = C.canal_alarme(idx, cat.loc[cat["Tag"].isin([t for t in C.TAGS_C4 if t != TAG_S1]), "Data da Ocorrencia"],
                        C.REF["janela_c4_h"])
    can1 = dict(can, canal_alarme_processo=c4)
    fin1 = C.decide(can1, **{k: C.REF[k] for k in ("min_votes", "dur_min", "refrat_h")})
    cls1, _ = C.avalia(fin1, op, ft)
    n1, pt1, fp1 = recorte(cls1)
    mantem = all(pd.notna(b) for a, b in zip(pt0.deteccao, pt1.deteccao) if pd.notna(a))
    corte = 1 - fp1 / fp0 if fp0 else 0.0
    S1 = dict(fp=fp1, corte=round(corte, 3), mantem_trips=mantem, det=int(pt1.deteccao.notna().sum()),
              instantes_c4_diferentes=int((c4 != can["canal_alarme_processo"]).loc[idx > NOVO].sum()),
              veredito="APROVADA" if mantem and corte >= 0.25 else "REPROVADA")

    # S2 / S3: prioridade dos episódios do período novo
    n_oc = sum(can[c].astype(int) for c in C.CANAIS[:3])
    fim_ant = cls.sort_values("start").end.shift()

    def prioridade(alta):
        c = n0.assign(alta=alta)
        det = c[c.classe == "deteccao"]
        trips_alta = {pd.Timestamp(t) for t in det.loc[det.alta, "falha_associada"]}
        trips_det = {pd.Timestamp(t) for t in det.falha_associada}
        fp = c[c.classe == "falso_positivo"]
        baixa = float((~fp.alta).mean()) if len(fp) else 0.0
        return dict(trips_det=len(trips_det), trips_alta=len(trips_alta & trips_det), fp_baixa=int((~fp.alta).sum()),
                    fp=len(fp), frac_fp_baixa=round(baixa, 3),
                    veredito="APROVADA" if trips_det <= trips_alta and baixa >= 0.30 else "REPROVADA")

    a2 = np.array([bool((n_oc[(idx >= s) & (idx <= e)] >= 2).any()) for s, e in zip(n0.start, n0.end)])
    fa = fim_ant.reindex(n0.index)
    a3 = np.array([pd.notna(f) and (s - f) <= pd.Timedelta(days=7) for s, f in zip(n0.start, fa)])
    S2, S3 = prioridade(a2), prioridade(a3)
    lista = n0[["start", "end", "classe", "falha_associada"]].assign(alta_S2=a2, alta_S3=a3)
    return dict(consistencia=dict(ok=not consist, dif=consist), P1=P1, P2=P2, S1=S1, S2=S2, S3=S3), lista, df


def regua_thallys(df, pasta, sv22, serie_lote):
    sys.argv = [sys.argv[0], str(pasta), str(sv22), "/tmp"]
    sys.path.insert(0, str(N8_DIR))
    import n8_v22_mais_mancal as N8
    M113 = N8.carrega_113()
    M, E, R, IDX = N8.prepara_regua(M113)
    M110 = M["M110"]
    G = M113.GRADES
    assert tuple(G) == ("r", "24", "26"), G
    oc = pd.DataFrame({"alarme": df["is_anom_point"].astype(bool), "vigiado": df["operational_state"] == "on"})
    oc.index = (pd.DatetimeIndex(oc.index) + H3).tz_localize("UTC")
    lt = pd.read_parquet(serie_lote, columns=["is_anomaly", "vigiado"])

    def leva(s, a, v, idx):
        x = s.reindex(pd.DatetimeIndex(idx))
        return x[a].fillna(False).astype(bool).to_numpy(), x[v].fillna(False).astype(bool).to_numpy()

    def mede(serie, a, v):
        p = [leva(serie, a, v, IDX[g]) for g in G]
        return M110.mede_110(*[x[0] for x in p], *[x[1] for x in p])

    campos = ("avf26", "hv26", "avfm26", "fp26", "fpm26", "h26", "det0109", "lead0109")
    m_oc = mede(oc, "alarme", "vigiado")
    m_pac = mede(lt, "is_anomaly", "vigiado")
    v = []
    for c in M113.COMPS:
        cd = {g: pd.read_parquet(Path(sv22) / f"v22_CD_{c}_{g}.parquet") for g in G}
        v.append(M110.mede_110(*[cd[g]["alarme_alta"].to_numpy().astype(bool) for g in G],
                               *[cd[g]["vigiado"].to_numpy().astype(bool) for g in G]))
    v22 = dict(avfm26=round(float(np.mean([x["avfm26"] for x in v])), 3),
               avf26=round(float(np.mean([x["avf26"] for x in v])), 3),
               hv26=round(float(np.mean([x["hv26"] for x in v])), 1),
               h26=round(float(np.mean([x["h26"] for x in v])), 1),
               det0109=int(sum(bool(x["det0109"]) for x in v)),
               lead0109=[x["lead0109"] for x in v])
    if m_oc["avfm26"] is None:  # sem horas vigiadas da OC no trecho 26
        razao, ver = None, "sem dado da OC no trecho 26"
    else:
        razao = round(m_oc["avfm26"] / v22["avfm26"], 3) if v22["avfm26"] else float("inf")
        ver = "comparável" if razao <= 1.5 else "mais cara"
    return dict(OC={k: m_oc.get(k) for k in campos}, V22_pesquisa=v22, V22_pacote={k: m_pac.get(k) for k in campos},
                razao_avfm26=razao, veredito=ver)


def main(art, pasta, sv22, serie_lote, saida):
    art, saida = Path(art), Path(saida)
    saida.mkdir(parents=True, exist_ok=True)
    r, lista, df = nossa_regua(art)
    lista.to_csv(saida / "k2_episodios_periodo_novo.csv", index=False)
    r["regua_thallys"] = regua_thallys(df, pasta, sv22, serie_lote)
    (saida / "k2_resultado.json").write_text(json.dumps(r, indent=1, ensure_ascii=False, default=str))
    print(json.dumps(r, indent=1, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main(*sys.argv[1:6])
