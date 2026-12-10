#!/usr/bin/env python3
"""N9b -- hipótese única: a camada lenta do mancal sobre o RESÍDUO DE CARGA do TI_0305 (o que a carga não explica), com
referência longa e atrasada, avisa a degradação de semanas que a N5 absorve, sem o custo de oscilação de carga.

PRÉ-REGISTRO (10/12/2026, commitado antes de enviar)
Origem: a N9 (referência de 30 d sobre o TI_0305 cru, NÃO enviada) calibrou L = 16,5 °C em 2024, porque a oscilação
  de carga entre meses (ex.: NPT 69 em dez/2024 contra 84 em jan/2025) vira desvio. Diagnóstico só na calibração
  (10/01/2024-31/01/2025, hora a hora, máquina ligada): o NPT explica R² 0,46 do TI_0305 (MAD do resíduo 1,92 °C);
  somar T5, óleo (TI_0324/0325) ou os mancais vizinhos reduz o MAD só para 1,67-1,79 °C e pode absorver falha de
  lubrificação, por isso fica só o NPT. Fev/2024 (depois do trip de mancal de 17/01/2024) segue anômalo com a carga
  descontada (80 °C contra 74,9 em mar/2024 com o mesmo NPT): é provavelmente evento real e vai contar na calibração.
Regra (grade de 2 min do pacote; igual à N9, mas sobre o resíduo):
  ti, npt = TI_0305 e NPT_A da grade, só em regime estável (máscara do pacote), 0 < ti < 200 °C;
  r   = ti - (a + b * npt), com a e b por mínimos quadrados na CALIBRAÇÃO (estável, fora de [T-48 h, T+6 h] dos
        trips) e CONGELADOS daí em diante;
  ref = mediana móvel de 30 d de r (mín. 7 d de dado), atrasada 7 d;   mc = mediana móvel de 10 min de r - ref;
  alarme = mc > L por 30 min seguidos, segurado 2 h, só onde o pacote vigia;
  L = o menor de 3,0; 3,5; ...; 25,0 °C com no máximo 0,5 episódio/mês na calibração, fora de [T-48 h, T+6 h] de
      17/01/2024 (as mesmas regras da N5 e da N9). Nada aqui foi escolhido olhando dado depois de 31/01/2025.
Braços, controle, critérios e veredito: OS DA N9, sem mudança (ver n9_mancal_referencia_longa.py):
  CONTROLE v2 = N2 e N5 refeito = N5; D1 pega 08/04, 11/04 e 29/04/2025 com >= 1 h; D2 FP sozinho no M-OFICIAL <= 12;
  H2 FP sozinho no M-HOLDOUT <= 4; G (CONTAMINADO) pega o 04/11/2025 com >= 1 h.
  PROMISSOR = D1, D2, H2 e G; SEM GANHO = D1, D2, H2 sem G; CAI = sem D1; CUSTO ALTO = D1 e falha em D2 ou H2.
EXPECTATIVAS (antes de rodar, depois de ver só a calibração da N9): L entre 6 e 12 °C 60 %. D1 75 %. D2 45 %.
  H2 55 %. G 30 % (no 04/11 a janela da ref já tem parte de out/2025 quente). SEM GANHO 40 %, PROMISSOR 25 %,
  CUSTO ALTO 30 %, CAI 5 %.
JÁ VISTO, DECLARADO: tudo o que está no JÁ VISTO da N9, mais a calibração local da N9 (L = 16,5 °C; com 30 d de
  exclusão depois de 17/01/2024, 10,0 °C), os episódios dela em fev/2024 e jan/2025, e o diagnóstico de R² e MAD acima.

Uso:
  python testes_remessa_dez2026/n9b_mancal_residuo_carga.py --calib-local ~/FRENTE_THALLYS/NOVOS_DADOS/levantamento
  python testes_remessa_dez2026/n9b_mancal_residuo_carga.py --enqueue
"""
from clearml import Task  # noqa: F401  (antes do argparse: o worker injeta argumentos por patch)
import argparse
import contextlib
import io
import json
import os
import subprocess
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import n9_mancal_referencia_longa as n9  # noqa: E402

NOME = "frente_thallys | N9b mancal lento sobre o resíduo de carga (NPT), referência 30 d atrasada 7 d"
NPT = "NPT_A"
COLS = [n9.TI, NPT, "RUNNING_A", "T5_AVG_A"]


def grade(ci, raw):
    with contextlib.redirect_stdout(io.StringIO()):
        g = ci.preparar_grade(raw)
    _, estavel, _, _ = ci._mascara(g)
    g = g.asfreq("2min")
    estavel = estavel.reindex(g.index).fillna(False).astype(bool)
    ok = estavel & (g[n9.TI] > 0) & (g[n9.TI] < 200) & g[NPT].notna()
    return g, estavel, g[n9.TI].where(ok).astype("float64"), g[NPT].where(ok).astype("float64")


def ajusta_carga(ti, npt, trips):
    import numpy as np
    import pandas as pd
    m = ti.notna() & npt.notna()
    m &= (ti.index >= pd.Timestamp(n9.CALIB[0], tz="UTC")) & (ti.index <= pd.Timestamp(n9.CALIB[1], tz="UTC"))
    for t in trips:
        m &= ~((ti.index >= t - pd.Timedelta("48h")) & (ti.index <= t + pd.Timedelta("6h")))
    A = np.c_[np.ones(int(m.sum())), npt[m].to_numpy()]
    a, b = np.linalg.lstsq(A, ti[m].to_numpy(), rcond=None)[0]
    r = ti[m].to_numpy() - A @ np.array([a, b])
    return dict(a=float(a), b=float(b), n=int(m.sum()), r2=float(1 - r.var() / ti[m].var()),
                mad=float(np.median(np.abs(r - np.median(r))) * 1.4826))


def mc_residuo(ti, npt, coef):
    r = ti - (coef["a"] + coef["b"] * npt)
    ref = r.rolling("30D", min_periods=n9.PASSOS_7D).median().shift(n9.PASSOS_7D)
    return r.rolling("10min", min_periods=3).median() - ref


def calib_local(pasta):
    """Só a calibração, com dado até 31/01/2025: nada do período avaliado é lido."""
    import pandas as pd
    sys.path.insert(0, str(AQUI.parent / "estrutura_pra_prod" / "Cabiunas" / "scripts"))
    import cabiunas_inference as ci
    pasta = Path(pasta).expanduser()
    fim = pd.Timestamp(n9.CALIB[1], tz="UTC")
    trips = [t for t in sorted(ci.carregar_trips(pasta / "registro_trips_utc.csv")) if t <= fim]
    arqs = [p for p in sorted((pasta / "interp_30s").glob("*.parquet")) if p.stem <= "2025-01"]
    raw = pd.concat([pd.read_parquet(p, columns=COLS) for p in arqs]).sort_index().astype("float64")
    if raw.index.tz is None:
        raw.index = raw.index.tz_localize("UTC")
    raw = raw.loc[:fim]
    g, estavel, ti, npt = grade(ci, raw)
    coef = ajusta_carga(ti, npt, trips)
    mc = mc_residuo(ti, npt, coef)
    r = n9.calibra(mc, estavel, trips)
    print("AJUSTE DE CARGA:", {k: round(v, 4) if isinstance(v, float) else v for k, v in coef.items()}, flush=True)
    print("N9b L =", r["L"], "°C ->", round(r["ep_mes_no_L"], 3), "ep/mês em", round(r["meses_vigiados"], 2),
          "meses; grade:", {k: round(v, 2) for k, v in r["grade"].items() if k <= 16}, flush=True)
    print("arquivos lidos:", arqs[0].name, "...", arqs[-1].name, "| último instante:", raw.index[-1], flush=True)
    return coef, r, mc, estavel


def executa(ds_remessa):
    """A N9 (n9.executa) com o braço primário trocado pelo resíduo de carga."""
    def faz_mc(g, estavel, ti, trips):
        ok = ti.notna() & g[NPT].notna()
        ti2, npt = ti.where(ok).astype("float64"), g[NPT].where(ok).astype("float64")
        coef = ajusta_carga(ti2, npt, trips)
        print("AJUSTE DE CARGA:", coef, flush=True)
        return mc_residuo(ti2, npt, coef), dict(ajuste_carga=coef)
    n9.executa(ds_remessa, faz_mc=faz_mc, colunas=tuple(COLS), saida=n9.SAIDA.parent / "n9b_saida", rotulo="n9b")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enqueue", action="store_true")
    ap.add_argument("--calib-local", help="pasta com interp_30s/ e registro_trips_utc.csv (só a calibração)")
    ap.add_argument("--remessa", default=n9.n1.DS_REMESSA)
    a = ap.parse_args()
    if a.calib_local:
        calib_local(a.calib_local)
        return
    if a.enqueue:
        t = Task.init(project_name="TesteMLCab", task_name=NOME)
        t.set_base_docker("python:3.12-slim", docker_setup_bash_script=["apt-get update -qq", "apt-get install -y -qq libgomp1"])
        t.set_packages(n9.n1.PACOTES + ["scipy"])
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
