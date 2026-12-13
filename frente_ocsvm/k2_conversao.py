#!/usr/bin/env python3
"""K2, conversão do canal 4 e controle K2a (pré-registro e critérios em k2_f1_remessa.py, commit c437397).

O diário da remessa (hora local) vira o formato de `alarmes_selecionados_turbina_a.csv`, só com as 5 tags do canal 4.
K2a, no período de referência (instantes de 30 s da produção): canal reconstruído = original em >= 99 % dos instantes
e igual nas 48 h antes de cada um dos 8 trips.

Uso: python frente_ocsvm/k2_conversao.py <Tabela_Alarmes...csv> <pasta de saída>
"""
import json
import sys
from pathlib import Path

import pandas as pd

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))


def converte_catalogo(diario, tags):
    d = pd.read_csv(diario, sep=";", encoding="latin1", dtype=str)
    d = d[d["Tag"].isin(tags)]
    t = pd.to_datetime(d["Data da Ocorrência"], format="%d/%m/%Y %H:%M:%S.%f")
    return pd.DataFrame({"Data da Ocorrência": t.dt.floor("s"), "Tag Alarme": d["Tag"],
                         "Status": d["Status"]}).sort_values("Data da Ocorrência")


def main(diario, saida):
    import comum as C
    import f1_congelado as F
    saida = Path(saida)
    saida.mkdir(parents=True, exist_ok=True)
    converte_catalogo(diario, C.TAGS_C4).to_csv(saida / "catalogo_c4_remessa.csv", index=False)
    idx = pd.read_csv(C.DADOS / "point_anomalies_final.csv", usecols=["data_datetime"],
                      parse_dates=["data_datetime"])["data_datetime"]
    idx = pd.DatetimeIndex(idx)

    def canal(arq):
        a = F.le_catalogo(arq)
        a = a[a["Tag"].isin(C.TAGS_C4)]
        return a, F.P.alarm_channel_bool(idx, a["Data da Ocorrencia"], F.P.ALARM_WINDOW_HOURS)

    a0, c0 = canal(C.DADOS / "alarmes_selecionados_turbina_a.csv")
    a1, c1 = canal(saida / "catalogo_c4_remessa.csv")
    ig = c0 == c1
    ft = F.le_trips(C.DADOS / "alarmes_francisco_falhas.csv")
    ft = ft[(ft >= idx[0]) & (ft <= idx[-1])]
    trips = {str(t): int((~ig.loc[t - pd.Timedelta("48h"):t]).sum()) for t in ft}

    def chaves(a):
        a = a[(a["Data da Ocorrencia"] >= idx[0] - pd.Timedelta("24h")) & (a["Data da Ocorrencia"] <= idx[-1])]
        return set(zip(a["Tag"], a["Data da Ocorrencia"].dt.floor("s")))

    k0, k1 = chaves(a0), chaves(a1)
    r = dict(ok=bool(ig.mean() >= 0.99 and not any(trips.values())), igual=round(float(ig.mean()), 5),
             instantes_dif=int((~ig).sum()), duty_original=round(float(c0.mean()), 4), duty_remessa=round(float(c1.mean()), 4),
             dif_48h_antes_dos_trips=trips, ativacoes=dict(original=len(k0), remessa=len(k1), comuns=len(k0 & k1)),
             so_original=sorted(f"{t} {g}" for g, t in k0 - k1)[:20], so_remessa=sorted(f"{t} {g}" for g, t in k1 - k0)[:20])
    (saida / "k2a_resultado.json").write_text(json.dumps(r, indent=1, ensure_ascii=False))
    print(json.dumps(r, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main(*sys.argv[1:3])
