#!/usr/bin/env python3
"""MODO SOMBRA -- alarme dedicado do mancal radial LNA do compressor (TI_0305) do TC-33003A.

NÃO É ALARME OPERACIONAL. Roda ao lado do `tc33003a_exemplo.py`, com o mesmo CSV, e não altera nada da saída
oficial (CSV, JSON do dashboard, episódios do v2). Serve para acumular evidência com trips novos antes de qualquer
proposta de produção. Protocolo, critérios de promoção e origem: ../SOMBRA_MANCAL.md.

Regra (congelada; mudar qualquer número zera a contagem da sombra):
  ti  = TI_0305 na grade de 2 min do pacote, só com a máquina em regime (RUNNING_A > 0,5 e T5 > 300 °C)
        e em 0 < ti < 200 °C;
  ref = mediana móvel de 7 d de ti (mín. 12 h de dado), atrasada 1 h;
  mc  = mediana móvel de 10 min de ti - ref  (°C);
  alarme = mc > 8,5 °C por 30 min seguidos, segurado por 2 h; só onde o pacote vigia (máscara com blackout).
O limiar 8,5 °C saiu de calibração cega em 2024 (<= 0,5 episódio/mês), na task N5 c43a14a8e25347b6a37def2afe7568ae.

    python3 sombra_mancal.py --csv /caminho/dados.csv --dias 7
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cabiunas_inference as ci  # noqa: E402

REGRA = dict(versao="sombra-mancal/1", tag="954005_624_TI_0305", faixa_c=[0.0, 200.0], ref_dias=7,
             ref_min_pontos=360, atraso_pontos=30, mediana_curta="10min", limiar_c=8.5, sustenta_pontos=15,
             segura_pontos=60, origem="N5 task c43a14a8e25347b6a37def2afe7568ae, commit 011e92e")
HIST_MIN = pd.Timedelta(days=REGRA["ref_dias"]) + pd.Timedelta(hours=1)
LOG = "sombra_mancal_log.csv"


def serie_mancal(g: pd.DataFrame) -> pd.DataFrame:
    """g = grade de 2 min do pacote (`ci.preparar_grade`). Devolve mc, alarme e vigiado por instante."""
    tag = REGRA["tag"]
    g = g.asfreq(ci.GRID)
    mask, estavel, _, _ = ci._mascara(g)
    mask, estavel = (s.reindex(g.index).fillna(False).astype(bool) for s in (mask, estavel))
    lo, hi = REGRA["faixa_c"]
    ti = g[tag].where(estavel & (g[tag] > lo) & (g[tag] < hi))
    ref = ti.rolling(f"{REGRA['ref_dias']}D", min_periods=REGRA["ref_min_pontos"]).median().shift(REGRA["atraso_pontos"])
    mc = ti.rolling(REGRA["mediana_curta"], min_periods=3).median() - ref
    acima = (mc > REGRA["limiar_c"]).astype(float)
    n = REGRA["sustenta_pontos"]
    sust = acima.rolling(n, min_periods=n).min().fillna(0) > 0
    alarme = (sust.astype(float).rolling(REGRA["segura_pontos"], min_periods=1).max() > 0) & mask
    return pd.DataFrame({"mc": mc, "alarme_mancal": alarme, "vigiado": mask})


def episodios(alarme: pd.Series) -> pd.DataFrame:
    a = alarme.astype(bool)
    ini = a & ~a.shift(fill_value=False)
    fim = a & ~a.shift(-1, fill_value=False)
    return pd.DataFrame({"inicio": a.index[ini], "fim": a.index[fim]})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="o mesmo CSV de entrada do tc33003a_exemplo.py")
    ap.add_argument("--dias", type=int, default=7, help="dias finais a reportar")
    ap.add_argument("--saida", default=str(Path(__file__).resolve().parent), help="pasta da série e do log")
    a = ap.parse_args()
    print("[SOMBRA mancal] NÃO É ALARME OPERACIONAL: só registro para avaliação.")
    g = ci.preparar_grade(ci.carregar_dados(a.csv))
    s = serie_mancal(g)
    corte = s.index[-1] - pd.Timedelta(days=a.dias)
    if corte < s.index[0] + HIST_MIN:
        print(f"        AVISO: menos de {HIST_MIN} de histórico antes do corte; a referência de 7 d fica curta.")
    rep = s.loc[s.index > corte]
    out = Path(a.saida)
    rep.rename_axis("ts").to_csv(out / "tc33003a_sombra_mancal.csv")
    eps = episodios(s["alarme_mancal"])
    eps = eps[eps["fim"] > corte]
    log = out / LOG
    novo = eps.assign(regra=REGRA["versao"], gravado_em=pd.Timestamp.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"))
    if log.exists():   # um episódio ainda aberto volta com fim maior: fica a versão mais nova (mesmo início)
        novo = pd.concat([pd.read_csv(log, parse_dates=["inicio", "fim"]), novo])
    novo["inicio"] = pd.to_datetime(novo["inicio"], utc=True)
    novo = novo.sort_values("gravado_em").drop_duplicates("inicio", keep="last").sort_values("inicio")
    novo.to_csv(log, index=False)
    ult = rep["mc"].dropna()
    print(f"        últimos {a.dias} d: {int(rep['alarme_mancal'].sum())} instantes em alarme de mancal, "
          f"{len(eps)} episódio(s); mc atual = {ult.iloc[-1]:.1f} °C" if len(ult) else "        mc indisponível")
    for _, e in eps.iterrows():
        print(f"        episódio {e.inicio:%Y-%m-%d %H:%M} .. {e.fim:%Y-%m-%d %H:%M}")
    print(f"        série: {out / 'tc33003a_sombra_mancal.csv'} | log: {log}")
    print("        regra:", json.dumps(REGRA, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
