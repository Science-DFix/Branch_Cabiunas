#!/usr/bin/env python3
"""N2 -- linha de base: o detector v2 (pacote desta branch, sem alteração) na remessa de dez/2026, em replay causal.

PRÉ-REGISTRO (06/12/2026, commitado antes de enviar)
Pergunta: com o relógio corrigido (remessa em UTC) e os bundles mensais refeitos, quanto o detector v2 pega de fato?
  É a régua de qualquer melhoria posterior (N3 em diante). Nada aqui muda o detector.
Alvo a reproduzir (EXP 91 do Thallys, RELATORIO_EDA_REMESSA_DEZ2026, seção 9; base nova, 02/2025-04/2026, 16 bundles
  refeitos): 8 trips -> 5 de 8, 14 FP, 1,26 FP/mês, perde 11/04/2025, 29/04/2025 e 04/11/2025;
  sem o 26/02/2026 no alvo -> 4 de 7, 16 FP, 1,44 FP/mês.
Desenho:
  dados     remessa 5d654497, 37 colunas do detector, 30 s, UTC, convertidas para float64 (como o CSV de produção é lido).
  bundles   `constroi_bundle.py` desta branch, --mes 2025-01 ... 2026-11 (23), histórico = a remessa inteira,
            --trips = registro_trips_utc.csv. Os 16 primeiros são os do EXP 91; os 7 de 2026-05 a 2026-11 estendem.
  replay    igual a `nv.controle_sinais.sinais_causais` (exp/modos-de-falha d77de7d): cortes semanais desde
            2025-01-08 07:34 UTC; a cada corte, `preprocessar` recebe a janela de 75 d e só os trips anteriores; o
            intervalo novo é fatiado nos trips; só as linhas depois do corte anterior ficam. Entrada desde 2024-09-01
            (o complemento de 2024 do original). Decisão = `prever` com o detector do último bundle (as constantes da
            decisão são iguais em todos os bundles; só `trips_conhecidos` muda).
  régua     regua/metricas.py = cópia sem alteração de nv/avalia/metricas.py (janela 48 h, banda >= 4 h, FP = episódio
            fora de toda janela, FP/mês por 730 h vigiadas).
Medidas (todas reportadas; a decisão só usa M-OFICIAL):
  M-OFICIAL  02/2025-30/04/2026, 8 trips do registro.
  M-7        idem, sem o 26/02/2026 (elétrico) no alvo.
  M-HOLDOUT  01/05/2026-fim da remessa (trip 01/09/2026). SÓ LEITURA: nenhuma escolha futura olha este período
             antes do teste final de um candidato.
  M-TUDO     02/2025-fim, 9 trips.
CONTROLE DO HARNESS (antes do critério): o mesmo replay com os 16 bundles ORIGINAIS do pacote (feitos na base
  antiga) sobre a remessa = a linha "+ o dado novo" da decomposição do EXP 91: esperado 6 de 8, 14 FP. Se bater, o
  replay e a régua estão certos e a diferença dos bundles novos é só do retreino.
CRITÉRIO:
  REPRODUZ        M-OFICIAL = 5/8 com os mesmos 3 trips perdidos e FP 14.
  REPRODUZ PERTO  5/8 com os mesmos perdidos e FP 12-16: segue, com as diferenças conhecidas listadas (registro de
                  trips de 2024: 17/01/2024 10:57:30 no nosso, 16/01/2024 no do pacote; fim da série; float32->64).
  NÃO REPRODUZ    qualquer outra coisa: parar e achar a diferença antes de testar melhoria.

Uso:
  python testes_remessa_dez2026/n2_linha_de_base.py --enqueue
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
sys.path.insert(0, str(AQUI))
import n1_funcional_remessa as n1  # noqa: E402

NOME = "frente_thallys | N2 linha de base: v2 em replay causal na remessa dez/2026"
SAIDA = Path(tempfile.gettempdir()) / "n2_saida"
MESES = [f"{a}-{m:02d}" for a, m in [(2025, m) for m in range(1, 13)] + [(2026, m) for m in range(1, 12)]]
INICIO_REPLAY = "2025-01-08 07:34"
INICIO_ENTRADA = "2024-09-01"
JANELA_REPLAY_D = 75
PERIODOS = {  # nome: (início, fim, excluir do alvo)
    "M-OFICIAL": ("2025-02-01", "2026-04-30 23:59:59", []),
    "M-7": ("2025-02-01", "2026-04-30 23:59:59", ["2026-02-26"]),
    "M-HOLDOUT": ("2026-05-01", None, []),
    "M-TUDO": ("2025-02-01", None, []),
}


def replay(ci, modelos, df, trips, inicio):
    """Cópia da lógica de `nv.controle_sinais.sinais_causais` (d77de7d), recebendo a grade já pronta."""
    import pandas as pd
    janela = pd.Timedelta(days=JANELA_REPLAY_D)
    real = df["RUNNING_A"].notna() & df[[c for c in df.columns if c.startswith("TV_")]].notna().any(axis=1)
    df = df.loc[:df.index[real][-1]]
    fim = df.index[-1]
    cortes = [inicio]
    while cortes[-1] + pd.Timedelta(days=7) < fim:
        cortes.append(cortes[-1] + pd.Timedelta(days=7))
    cortes.append(fim)
    pedacos, anterior = [], None
    for c in cortes:
        sub = [f for f in trips if anterior is not None and anterior < f < c] + [c]
        for s in sub:
            conhecidos = trips if s == c else [t for t in trips if t < s]  # igual ao original (no corte, a janela termina em c)
            w =df.loc[max(df.index[0], s - janela):s]
            with contextlib.redirect_stdout(io.StringIO()):
                out = ci.preprocessar(modelos, w, trips=conhecidos)
            novo = out[out.index > anterior] if anterior is not None else out
            pedacos.append(novo[["t", "p", "sp", "vb", "mask", "reset"]])
            anterior = s
    res = pd.concat(pedacos)
    return res[~res.index.duplicated(keep="first")]


def executa(ds_remessa):
    import numpy as np
    import pandas as pd
    from clearml import Dataset
    from regua.metricas import avalia, episodios_de_serie
    n1.SAIDA = SAIDA
    SAIDA.mkdir(parents=True, exist_ok=True)
    pk = AQUI.parent / "estrutura_pra_prod" / "Cabiunas"
    sys.path.insert(0, str(pk / "scripts"))
    import cabiunas_inference as ci
    res = dict(insumos=dict(remessa=ds_remessa, commit=subprocess.run(["git", "rev-parse", "HEAD"], cwd=AQUI,
                                                                      capture_output=True, text=True).stdout.strip()))
    rm = Path(Dataset.get(dataset_id=ds_remessa).get_local_copy())
    reg = SAIDA / "registro_trips.csv"
    shutil.copy(rm / "registro_trips_utc.csv", reg)
    trips = sorted(ci.carregar_trips(reg))
    res["trips"] = [str(t) for t in trips]

    meses = sorted((rm / "interp_30s").glob("*.parquet"))
    raw = pd.concat([pd.read_parquet(p, columns=n1.DETECTOR) for p in meses]).sort_index().astype("float64")
    raw.index = raw.index.tz_localize("UTC")
    hp = SAIDA / "historico_detector_30s.parquet"
    raw.to_parquet(hp)

    # 1. bundles
    mdir = SAIDA / "modelos"
    if mdir.exists():
        shutil.rmtree(mdir)
    script = pk / "scripts" / "constroi_bundle.py"
    res["bundles"] = {}
    for m in MESES:
        r = n1.roda(script, ["--historico", hp, "--mes", m, "--trips", reg, "--saida", mdir], script.parent, f"bundle_{m}")
        res["bundles"][m] = r["codigo"]
    with contextlib.redirect_stdout(io.StringIO()):
        modelos = ci.carregar_modelos(mdir)
    res["bundles_pastas"] = sorted(p.name for p in mdir.iterdir() if p.is_dir())
    print(json.dumps(res, indent=1, default=str), flush=True)

    # 2. replay causal + 3. decisão e régua, para os bundles novos e (controle) os 16 originais do pacote
    with contextlib.redirect_stdout(io.StringIO()):
        g = ci.preparar_grade(raw.loc[INICIO_ENTRADA:])
        antigos = ci.carregar_modelos(pk / "modelos")

    def mede(mods, rotulo):
        proc = replay(ci, mods, g, trips, pd.Timestamp(INICIO_REPLAY, tz="UTC"))
        proc["mask"] = proc["mask"].astype(bool)
        proc["reset"] = proc["reset"].astype(bool)
        proc.to_parquet(SAIDA / f"sinais_causais_{rotulo}.parquet")
        with contextlib.redirect_stdout(io.StringIO()):
            dec = ci.prever(mods, proc)
        s = pd.DataFrame({"alarme": dec["is_anomaly"].astype(int), "vigiado": dec["vigiado"].astype(int)}).rename_axis("ts")
        s.to_csv(SAIDA / f"serie_{rotulo}.csv.gz")
        s = s.reindex(pd.date_range(s.index[0], s.index[-1], freq="2min"))
        al, vig = s["alarme"].fillna(0).astype(bool), s["vigiado"].fillna(0).astype(bool)
        out = {}
        for nome, (ini, fim, excl) in PERIODOS.items():
            T = [t for t in trips if str(t.date()) not in excl]
            r = avalia(al, vig, T, inicio_periodo=pd.Timestamp(ini, tz="UTC"),
                       fim_periodo=pd.Timestamp(fim, tz="UTC") if fim else None)
            out[nome] = dict(r.linha(), perdidos=[k[:10] for k, v in r.por_evento.items() if not v["det"]],
                             por_evento=r.por_evento)
            print(rotulo, nome, r.linha(), flush=True)
        return out, al

    ctl, _ = mede(antigos, "bundles_originais")
    c = ctl["M-OFICIAL"]
    res["controle_harness"] = dict(M_OFICIAL=c, M_7=ctl["M-7"], bate=(c["det"] == "6/8" and c["fp"] == 14))
    print("CONTROLE DO HARNESS (esperado 6/8, 14 FP):", c["det"], c["fp"], "->", res["controle_harness"]["bate"], flush=True)
    res["medidas"], al = mede(modelos, "bundles_novos")
    eps = episodios_de_serie(al)
    res["episodios"] = [dict(ini=str(a), fim=str(b), h=round((b - a).total_seconds() / 3600, 1)) for a, b in eps]
    mo = res["medidas"]["M-OFICIAL"]
    fp = mo["fp"]
    mesmos = sorted(mo["perdidos"]) == ["2025-04-11", "2025-04-29", "2025-11-04"]
    res["veredito"] = ("REPRODUZ" if mo["det"] == "5/8" and mesmos and fp == 14 else
                       "REPRODUZ PERTO" if mo["det"] == "5/8" and mesmos and 12 <= fp <= 16 else "NÃO REPRODUZ")
    print("VEREDITO:", res["veredito"], flush=True)
    txt = json.dumps(res, indent=1, ensure_ascii=False, default=str)
    (SAIDA / "n2_resultado.json").write_text(txt)
    tk = Task.current_task()
    if tk is not None:
        tk.upload_artifact("n2_resultado", artifact_object=str(SAIDA / "n2_resultado.json"))
        for rot in ("bundles_novos", "bundles_originais"):
            tk.upload_artifact(f"serie_{rot}", artifact_object=str(SAIDA / f"serie_{rot}.csv.gz"))
            tk.upload_artifact(f"sinais_{rot}", artifact_object=str(SAIDA / f"sinais_causais_{rot}.parquet"))
        tk.upload_artifact("modelos", artifact_object=str(mdir))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enqueue", action="store_true")
    ap.add_argument("--remessa", default=n1.DS_REMESSA)
    a = ap.parse_args()
    if a.enqueue:
        t = Task.init(project_name="TesteMLCab", task_name=NOME)
        t.set_base_docker("python:3.12-slim", docker_setup_bash_script=["apt-get update -qq", "apt-get install -y -qq libgomp1"])
        t.set_packages(n1.PACOTES + ["scipy"])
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
