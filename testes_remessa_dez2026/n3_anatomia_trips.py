#!/usr/bin/env python3
"""N3 -- anatomia dos trips: o que se move nas 48 h antes de cada trip, em TODAS as tags da remessa e nos 4 canais.

PRÉ-REGISTRO (07/12/2026, commitado antes de enviar)
Origem: N2 (task 6ba2e68e) -- o v2 pega 5 de 8 no período oficial; perde 11/04/2025, 29/04/2025 e 04/11/2025. O
  histórico do projeto diz que o que separa resultado é o SINAL, não o modelo nem o limiar. A remessa tem 85 tags; o
  detector usa 37. Pergunta: alguma tag (ou canal) se afasta do próprio normal antes dos trips mais do que se afasta
  em janelas normais?
Período: SÓ DESENVOLVIMENTO, 01/01/2024-30/04/2026. O holdout (01/05/2026 em diante, trip 01/09/2026) não é lido.
Eventos (9, registro_trips_utc.csv antes de 01/05/2026): 17/01/2024, 27/02, 17/03, 08/04, 11/04, 29/04, 04/11 e
  09/12/2025, 26/02/2026. Os perdidos pelo v2 (N2) são 11/04, 29/04 e 04/11/2025.
Dado: remessa 5d654497, 85 tags, mediana de 10 min; só instantes em regime (RUNNING_A > 0,5 e T5 > 300, a máscara do
  pacote), o resto vira NaN. Canais t, p, sp, vb: sinais causais da N2 (artefato `sinais_bundles_novos`), mediana de
  10 min, só onde mask = 1.
Janela de um instante e: W = (e-48 h, e]; referência B = os 7 d antes de W. Para o evento, e = trip - 30 min (fora
  o transitório do próprio trip). Medidas por tag (s = IQR(B)/1,349, piso 1e-6):
  nivel = |mediana das últimas 6 h de W - mediana(B)| / s
  pico  = maior |mediana móvel de 1 h em W - mediana(B)| / s
  var   = |log(desvio-padrão das últimas 6 h / desvio-padrão de B)|
Normal: e a cada 6 h no período, em regime, a >= 7 d de qualquer trip do registro e sem parada (queda da máscara)
  em (e, e + 48 h]. A medida do evento vira percentil contra as janelas normais DA MESMA TAG E MEDIDA.
Acerto: percentil >= 0,95. Contagem por (tag, medida) = em quantos dos 9 eventos acerta.
Acaso (placebo): 1.000 sorteios de 9 janelas normais; em cada um, a maior contagem entre todas as (tag, medida).
  Limiar de família = percentil 95 dessa máxima (controla as ~270 comparações).
CRITÉRIO:
  CANDIDATO FORTE      contagem > limiar de família.
  CANDIDATO EXPLORATÓRIO  não é forte, mas acerta em >= 2 dos 3 perdidos (11/04, 29/04, 04/11); entra na N4 só como
                       hipótese, com o aviso de que pode ser acaso.
  Nenhum dos dois -> com estas medidas, não há sinal nas tags que anteceda os trips perdidos; a N4 não vira canal novo.
EXPECTATIVA (honesta): com 9 eventos, o limiar de família deve ficar em 4-5 acertos; é provável que nada seja forte e
  que a lista seja exploratória. Os canais do v2 devem acertar nos trips que ele pega (controle de sanidade: sp/vb
  acertam no 09/12/2025, trip de mancal).

Uso:
  python testes_remessa_dez2026/n3_anatomia_trips.py --enqueue
"""
from clearml import Task  # noqa: F401  (antes do argparse: o worker injeta argumentos por patch)
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import n1_funcional_remessa as n1  # noqa: E402

NOME = "frente_thallys | N3 anatomia dos trips (todas as tags, só desenvolvimento)"
TASK_N2 = "6ba2e68ea8274905b3d1113ccbea2894"
SAIDA = Path(tempfile.gettempdir()) / "n3_saida"
INI, FIM = "2024-01-01", "2026-04-30 23:59:59"
PERDIDOS = ["2025-04-11", "2025-04-29", "2025-11-04"]
PASSO = "10min"
N6H, N1H, N48H, N7D = 36, 6, 288, 1008
SORTEIOS, SEMENTE = 1000, 20261207


def medidas(x, ends):
    """x: série de uma tag (10 min, NaN fora de regime). Devolve DataFrame (ends x [nivel, pico, var])."""
    import numpy as np
    import pandas as pd
    med6 = x.rolling(N6H, min_periods=N6H // 2).median()
    std6 = x.rolling(N6H, min_periods=N6H // 2).std()
    med1 = x.rolling(N1H, min_periods=N1H // 2).median()
    rmax = med1.rolling(N48H, min_periods=N6H).max()
    rmin = med1.rolling(N48H, min_periods=N6H).min()
    rb = x.rolling(N7D, min_periods=N7D // 7)
    medB = rb.median().shift(N48H)
    iqrB = (rb.quantile(.75) - rb.quantile(.25)).shift(N48H)
    stdB = rb.std().shift(N48H)
    s = np.maximum(iqrB / 1.349, 1e-6)
    d = pd.DataFrame({"nivel": (med6 - medB).abs() / s,
                      "pico": np.maximum(rmax - medB, medB - rmin) / s,
                      "var": np.log((std6 + 1e-9) / (stdB + 1e-9)).abs()})
    return d.reindex(ends)


def executa(ds_remessa):
    import numpy as np
    import pandas as pd
    from clearml import Dataset
    SAIDA.mkdir(parents=True, exist_ok=True)
    res = dict(insumos=dict(remessa=ds_remessa, task_n2=TASK_N2, commit=subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=AQUI, capture_output=True, text=True).stdout.strip()))
    rm = Path(Dataset.get(dataset_id=ds_remessa).get_local_copy())
    meses = [p for p in sorted((rm / "interp_30s").glob("*.parquet")) if p.stem <= FIM[:7]]
    raw = pd.concat([pd.read_parquet(p) for p in meses]).sort_index().loc[INI:FIM].astype("float64")
    G = raw.resample(PASSO).median()
    del raw
    regime = (G["RUNNING_A"] > .5) & (G["T5_AVG_A"] > 300)
    tags = [c for c in G.columns if G[c].notna().any()]
    # canais da N2 (causais), na mesma grade
    s2 = pd.read_parquet(Task.get_task(task_id=TASK_N2).artifacts["sinais_bundles_novos"].get_local_copy())
    s2.index = s2.index.tz_convert("UTC").tz_localize(None)
    s2 = s2.loc[INI:FIM]
    m2 = s2["mask"].astype(bool)
    for c in ("t", "p", "sp", "vb"):
        G["CANAL_" + c] = s2[c].where(m2).resample(PASSO).median().reindex(G.index)
    canais = ["CANAL_" + c for c in ("t", "p", "sp", "vb")]
    for c in tags:
        G[c] = G[c].where(regime)

    trips = pd.to_datetime(pd.read_csv(rm / "registro_trips_utc.csv").evento, utc=True).dt.tz_localize(None)
    ev = [t for t in trips if pd.Timestamp(INI) + pd.Timedelta(days=9) <= t <= pd.Timestamp(FIM)]
    ev_end = pd.DatetimeIndex([(t - pd.Timedelta("30min")).floor(PASSO) for t in ev])
    nomes_ev = [str(t.date()) for t in ev]
    # janelas normais
    quedas = G.index[regime.astype(int).diff().eq(-1).to_numpy()]
    cand = G.index[(G.index >= pd.Timestamp(INI) + pd.Timedelta(days=9))][::N6H]
    cand = cand[regime.reindex(cand).to_numpy()]
    tt = trips.to_numpy()
    longe = np.array([np.min(np.abs((tt - e).astype("timedelta64[s]").astype(float))) >= 7 * 86400 for e in cand.to_numpy()])
    qq = quedas.to_numpy()
    sem_parada = np.array([not ((qq > e) & (qq <= e + np.timedelta64(48, "h"))).any() for e in cand.to_numpy()])
    nor = cand[longe & sem_parada]
    res["eventos"] = nomes_ev
    res["janelas_normais"] = int(len(nor))
    print("eventos", nomes_ev, "| normais", len(nor), "| tags", len(tags) + 4, flush=True)

    linhas, P_nor = [], {}   # P_nor: percentis das próprias normais (para o placebo)
    ends = ev_end.append(nor)
    for c in tags + canais:
        d = medidas(G[c], ends)
        de, dn = d.iloc[:len(ev)], d.iloc[len(ev):]
        for f in ("nivel", "pico", "var"):
            vn = dn[f].dropna().to_numpy()
            if len(vn) < 100:
                continue
            vn_s = np.sort(vn)
            pe = [float(np.searchsorted(vn_s, v, side="left") / len(vn_s)) if np.isfinite(v) else np.nan
                  for v in de[f].to_numpy()]
            pn = np.searchsorted(vn_s, dn[f].to_numpy(), side="left") / len(vn_s)
            P_nor[(c, f)] = np.where(np.isfinite(dn[f].to_numpy()), pn, np.nan)
            ac = [n for n, p in zip(nomes_ev, pe) if p == p and p >= .95]
            linhas.append(dict(tag=c, medida=f, acertos=len(ac), eventos_acertados=";".join(ac),
                               acertos_perdidos=sum(n in PERDIDOS for n in ac),
                               **{f"pct_{n}": (round(p, 3) if p == p else None) for n, p in zip(nomes_ev, pe)}))
    tab = pd.DataFrame(linhas).sort_values(["acertos", "acertos_perdidos"], ascending=False)
    tab.to_csv(SAIDA / "n3_tabela.csv", index=False)

    # placebo: 9 janelas normais sorteadas, maior contagem entre todas as (tag, medida)
    rng = np.random.default_rng(SEMENTE)
    M = np.vstack(list(P_nor.values()))          # (n_feat, n_normais)
    maxs = []
    for _ in range(SORTEIOS):
        j = rng.choice(M.shape[1], size=len(ev), replace=False)
        maxs.append(int(np.nanmax((M[:, j] >= .95).sum(axis=1))))
    lim = float(np.percentile(maxs, 95))
    res["placebo"] = dict(limiar_familia=lim, max_mediana=float(np.median(maxs)), comparacoes=int(M.shape[0]))
    fortes = tab[tab.acertos > lim]
    explo = tab[(tab.acertos_perdidos >= 2) & ~tab.index.isin(fortes.index)]
    res["candidatos_fortes"] = fortes.head(30).to_dict("records")
    res["candidatos_exploratorios"] = explo.head(30).to_dict("records")
    res["canais_v2"] = tab[tab.tag.isin(canais)].to_dict("records")
    res["top_por_evento"] = {n: tab.sort_values(f"pct_{n}", ascending=False).head(10)[["tag", "medida", f"pct_{n}"]]
                             .to_dict("records") for n in nomes_ev}
    print("limiar de família:", lim, "| fortes:", len(fortes), "| exploratórios:", len(explo), flush=True)
    print(tab.head(25).to_string(), flush=True)
    txt = json.dumps(res, indent=1, ensure_ascii=False, default=str)
    (SAIDA / "n3_resultado.json").write_text(txt)
    tk = Task.current_task()
    if tk is not None:
        tk.upload_artifact("n3_resultado", artifact_object=str(SAIDA / "n3_resultado.json"))
        tk.upload_artifact("n3_tabela", artifact_object=str(SAIDA / "n3_tabela.csv"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enqueue", action="store_true")
    ap.add_argument("--remessa", default=n1.DS_REMESSA)
    a = ap.parse_args()
    if a.enqueue:
        t = Task.init(project_name="TesteMLCab", task_name=NOME)
        t.set_base_docker("python:3.12-slim", docker_setup_bash_script=["apt-get update -qq", "apt-get install -y -qq libgomp1"])
        t.set_packages(n1.PACOTES)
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
