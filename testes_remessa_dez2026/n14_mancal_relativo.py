#!/usr/bin/env python3
"""N14 -- camada lenta do mancal RELATIVA AO ÓLEO DE SUPRIMENTO (TI_0305 - TI_0323), como camada própria.

POR QUÊ (11/12/2026)
  A temperatura do mancal = óleo de suprimento + aquecimento por atrito (manual Solar, espec. 4.2.5; EXP 98 do Thallys).
  A lenta (N5, sombra-mancal/1) olha o TI_0305 contra a sua mediana de 7 d: sobe também quando só o óleo de suprimento
  esquenta. Descontar o óleo (TI_0323, "temperatura óleo header turbina") deve deixar só o atrito, que é o precursor.
  A lenta é a camada mais fraca (N13: 4 de 7 trips, precisão 0,50). O EXP 98 testou essa diferença só como ENTRADA do
  PCA da v2 (sem ganho); como camada própria, nunca. O N13 mostrou que concordância de camadas dobra a precisão.

JÁ VISTO, DECLARADO: N5, N7, N8, N12, N13 (inclusive a tabela do N13 por nível); o TI_0323 só por cobertura (0,5 % NaN,
  155 mil valores distintos na grade de 2 min). Nenhuma série da variante foi calculada antes deste pré-registro.

CAMADA (Lrel) -- tudo igual à lenta, só a grandeza muda
  x = TI_0305 - TI_0323, cada um só estável (máscara do pacote) e em (0, 200) °C;
  ref = mediana de 7 d (>= 360 pontos), atrasada 1 h; mc_rel = mediana de 10 min de x - ref;
  alarme = mc_rel > Lrel por 30 min seguidos, segurado 2 h, E vigiado (o mesmo vigiado da série do N5).
  CALIBRAÇÃO CEGA (a mesma do N5): Lrel = o menor valor da grade 1,0; 1,5; ...; 25,0 °C com <= 0,5 episódio/mês em
  10/01/2024-31/01/2025, fora de [T - 48 h, T + 6 h] dos trips do registro, só nos instantes estáveis. (A grade começa
  em 1,0 e não em 3,0 porque a diferença varia menos que o TI_0305 sozinho; fixado antes de calcular.)

MEDIDA (régua do Thallys, mede_110, 16 composições, como no N13). Níveis:
  L, Lrel, CD|L|R, CD|Lrel|R, DUPLA, UNICA (com L, como no N13), DUPLA_rel, UNICA_rel (com Lrel no lugar de L).
  det (de 7), fpm (avisos falsos por mês, três trechos), prec = det / (det + avf) na grade r; médias nas 16.

CRITÉRIOS (fixados antes)
  C0a (bloqueante): a lenta recalculada aqui = série `serie_so_mancal` do N5 (alarme e vigiado) em todos os instantes.
  C0b (bloqueante): na régua, L e CD|L|R = os braços L e LR do N8 (det e avfm médios a 0,001).
  H1 (camada): MELHOR se det(Lrel) >= det(L) e fpm(Lrel) <= 0,8 fpm(L), ou det(Lrel) >= det(L) + 1 e
     fpm(Lrel) <= fpm(L); PIOR se det(Lrel) < det(L) e fpm(Lrel) > 0,8 fpm(L); senão TROCA.
  H2 (nível corroborado): MELHORA se det(DUPLA_rel) >= det(DUPLA) e prec(DUPLA_rel) >= prec(DUPLA) + 0,05, ou
     det(DUPLA_rel) >= det(DUPLA) + 0,5 e fpm(DUPLA_rel) <= fpm(DUPLA); PIORA se det(DUPLA_rel) < det(DUPLA) e
     prec(DUPLA_rel) <= prec(DUPLA); senão NEUTRO.
  DECISÃO: C0a ou C0b falha -> INVÁLIDO. H1 = MELHOR ou H2 = MELHORA -> Lrel é CANDIDATA à sombra-mancal/4 (exige
     o TI_0323 no export; falta teste funcional). Senão a lenta fica como está.
  DESCRITIVO: Lrel calibrado e taxa de 2024; D_TRIP por nível; lead médio por trip de Lrel e de L.

EXPECTATIVAS: C0a e C0b ~90 %. Lrel entre 2 e 6 °C ~70 %. H1: MELHOR ~30 %, TROCA ~45 %, PIOR ~25 %.
  H2: MELHORA ~25 %, NEUTRO ~55 %, PIORA ~20 %.

LIMITES: 7 trips na grade r; a régua usa o registro de 10 trips (N12: 30 paradas com proteção fora dele); o TI_0323
  não está no CSV oficial de 38 tags.

Uso:
  local (só a etapa 1, a camada):  python n14_mancal_relativo.py --local ~/FRENTE_THALLYS/NOVOS_DADOS/levantamento --saida DIR
  Cica (as duas etapas):           python n14_mancal_relativo.py --enqueue
"""
from clearml import Task  # noqa: F401  (antes do argparse: o worker injeta argumentos por patch)
import argparse
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

AQUI = Path(__file__).resolve().parent
NOME = "frente_thallys | N14 lenta do mancal relativa ao óleo de suprimento (TI_0305 - TI_0323)"
DS_REMESSA = "5d65449716b743fd829f800e09f7d0a1"
TASK_N5 = "c43a14a8e25347b6a37def2afe7568ae"
TI, TO = "954005_624_TI_0305", "954005_624_TI_0323"
CALIB = ("2024-01-10", "2025-01-31 23:59:59")
L_N5 = 8.5
ALVO_EP_MES = 0.5


def camada(rm, n5_csv, saida):
    """Etapa 1: a lenta (controle) e a Lrel, na grade do pacote; grava serie_so_mancal_rel.csv.gz."""
    import numpy as np
    import pandas as pd
    sys.path.insert(0, str(AQUI))
    sys.path.insert(0, str(AQUI.parent / "estrutura_pra_prod" / "Cabiunas" / "scripts"))
    import cabiunas_inference as ci
    from regua.metricas import episodios_de_serie
    saida.mkdir(parents=True, exist_ok=True)
    trips = sorted(ci.carregar_trips(rm / "registro_trips_utc.csv"))
    raw = pd.concat([pd.read_parquet(p, columns=[TI, TO, "RUNNING_A", "T5_AVG_A"])
                     for p in sorted((rm / "interp_30s").glob("*.parquet"))]).sort_index().astype("float64")
    if raw.index.tz is None:
        raw.index = raw.index.tz_localize("UTC")
    with contextlib.redirect_stdout(io.StringIO()):
        g = ci.preparar_grade(raw)
    _, estavel, _, _ = ci._mascara(g)
    g = g.asfreq("2min")
    estavel = estavel.reindex(g.index).fillna(False).astype(bool)

    def valido(tag):
        return g[tag].where(estavel & (g[tag] > 0) & (g[tag] < 200))

    def mc_de(x):
        ref = x.rolling("7D", min_periods=360).median().shift(30)
        return x.rolling("10min", min_periods=3).median() - ref

    def alarme(mc, L):
        acima = (mc > L).astype(float)
        sust = acima.rolling(15, min_periods=15).min().fillna(0) > 0
        return sust.astype(float).rolling(60, min_periods=1).max() > 0

    ti, to = valido(TI), valido(TO)
    mc, mcr = mc_de(ti), mc_de(ti - to)
    cal = slice(pd.Timestamp(CALIB[0], tz="UTC"), pd.Timestamp(CALIB[1], tz="UTC"))
    fora = pd.Series(True, index=g.index)
    for t in trips:
        fora[(g.index >= t - pd.Timedelta("48h")) & (g.index <= t + pd.Timedelta("6h"))] = False
    meses = float((estavel & fora).loc[cal].sum()) * 2 / 60 / 730
    grade = {}
    for L in np.arange(1.0, 25.01, 0.5):
        grade[float(L)] = len(episodios_de_serie((alarme(mcr, L) & estavel & fora).loc[cal])) / meses
    ok = [L for L, r in grade.items() if r <= ALVO_EP_MES]
    Lrel = min(ok) if ok else 25.0
    print("CALIBRAÇÃO Lrel =", Lrel, "°C ->", round(grade[Lrel], 3), "ep/mês em", round(meses, 1), "meses", flush=True)

    n5 = pd.read_csv(n5_csv, index_col=0, parse_dates=True)
    if n5.index.tz is None:
        n5.index = n5.index.tz_localize("UTC")
    vig = n5["vigiado"].astype(bool)
    al_l = alarme(mc, L_N5).reindex(n5.index).fillna(False).astype(bool) & vig
    al_r = alarme(mcr, Lrel).reindex(n5.index).fillna(False).astype(bool) & vig
    dif = int((al_l != n5["alarme"].astype(bool)).sum())
    pd.DataFrame({"alarme": al_r.astype(int), "vigiado": vig.astype(int)}).rename_axis("ts").to_csv(
        saida / "serie_so_mancal_rel.csv.gz")
    mcr.to_frame("mc_rel").to_parquet(saida / "mc_rel.parquet")
    return dict(C0a=dict(ok=dif == 0, pontos_dif=dif, pontos=len(n5)),
                calibracao=dict(Lrel=Lrel, ep_mes=grade[Lrel], meses=meses, grade=grade, alvo=ALVO_EP_MES))


def executa(rm, procs_dir):
    """No worker: etapa 1 (camada) e etapa 2 (régua do Thallys, n14_regua.py) num subprocesso sem CLEARML_*."""
    from clearml import Dataset
    sys.path.insert(0, str(AQUI))
    import n8_cica as N8C
    base = Path(tempfile.mkdtemp(prefix="n14_"))
    nossas = base / "series_nossas"
    nossas.mkdir()
    for nome, tid in N8C.SERIES_NOSSAS.items():
        shutil.copy(Task.get_task(task_id=tid).artifacts[nome].get_local_copy(), nossas / f"{nome}.csv.gz")
    r1 = camada(rm, nossas / "serie_so_mancal.csv.gz", nossas)
    (base / "n14_etapa1.json").write_text(json.dumps(r1, indent=1, default=str))
    print("ETAPA 1", json.dumps({k: (v if k != "calibracao" else {x: v[x] for x in ("Lrel", "ep_mes", "meses")})
                                 for k, v in r1.items()}, default=str), flush=True)
    pasta = Path(Dataset.get(dataset_id=N8C.DS_THALLYS).get_mutable_local_copy(str(base / "insumos_thallys")))
    N8C.monta(pasta)
    t8 = Task.get_task(task_id="af6e4f324583409ea365b6ea1c07d2ae")
    sv22 = base / "series_v22"
    z = t8.artifacts["series_v22"].get_local_copy()
    shutil.copytree(z, sv22) if Path(z).is_dir() else shutil.unpack_archive(z, sv22)
    shutil.copy(t8.artifacts["n8_resultado"].get_local_copy(), AQUI / "n8_resultado.json")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("CLEARML_", "TRAINS_"))}
    env.update(EXP98_GRADE85=str(pasta / "insumos" / "grade2min_85tags.parquet"), MPLBACKEND="Agg",
               N8_SERIES_NOSSAS=str(nossas), N14_ETAPA1=str(base / "n14_etapa1.json"))
    saida = base / "n14_saida"
    N8C.roda([AQUI / "n14_regua.py", pasta, sv22, saida], env)
    tk = Task.current_task()
    if tk is not None:
        tk.upload_artifact("n14_resultado", artifact_object=str(saida / "n14_resultado.json"))
        tk.upload_artifact("serie_so_mancal_rel", artifact_object=str(nossas / "serie_so_mancal_rel.csv.gz"))
        tk.upload_artifact("mc_rel", artifact_object=str(nossas / "mc_rel.parquet"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", help="pasta com interp_30s/ e registro_trips_utc.csv (só a etapa 1)")
    ap.add_argument("--n5", help="serie_so_mancal.csv.gz do N5 (modo local; senão baixa da task)")
    ap.add_argument("--saida", default=str(Path(tempfile.gettempdir()) / "n14_local"))
    ap.add_argument("--enqueue", action="store_true")
    a = ap.parse_args()
    if a.local:
        n5 = a.n5 or Task.get_task(task_id=TASK_N5).artifacts["serie_so_mancal"].get_local_copy()
        r = camada(Path(a.local).expanduser(), n5, Path(a.saida))
        print(json.dumps({k: (v if k != "calibracao" else {x: v[x] for x in ("Lrel", "ep_mes", "meses")})
                          for k, v in r.items()}, default=str))
        return
    if a.enqueue:
        sys.path.insert(0, str(AQUI))
        import n8_cica as N8C
        t = Task.init(project_name="TesteMLCab", task_name=NOME)
        t.set_base_docker("python:3.12-slim", docker_setup_bash_script=["apt-get update -qq", "apt-get install -y -qq libgomp1"])
        t.set_packages(N8C.PACOTES)
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=AQUI, text=True).strip()
        t.set_script(repository="git@github.com:Science-DFix/Branch_Cabiunas.git",
                     branch="pacote-oficial/respostas-engenharia", commit=commit)
        t.execute_remotely(queue_name="default")
    if os.environ.get("CLEARML_TASK_ID"):
        Task.init(project_name="TesteMLCab", task_name=NOME)
        from clearml import Dataset
        executa(Path(Dataset.get(dataset_id=DS_REMESSA).get_local_copy()), None)


if __name__ == "__main__":
    raise SystemExit(main())
