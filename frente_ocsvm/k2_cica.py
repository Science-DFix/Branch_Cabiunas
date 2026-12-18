#!/usr/bin/env python3
"""K2 no Cica: converte a remessa dez/2026 (Dataset 5d654497) para o formato do F1, roda o controle K2b no período de
referência e a pipeline OCSVM congelada (F1) na remessa inteira. Pré-registro e critérios em k2_f1_remessa.py (c437397);
conversor do canal 4 e K2a em k2_conversao.py (12203a0, K2a PASSOU).

EMENDAS (15/12/2026, antes de converter os sensores ou rodar qualquer coisa do K2b/K2; critérios inalterados)
  E1 SÓ DADO NOVO (decisão do usuário): tudo sai da remessa. Sensores = parquets `interp_30s/`; canal 4 = diário da
     remessa (`Tabela_Alarmes...csv`, já validado no K2a: 100 % igual ao catálogo antigo); trips = `registro_trips_utc.csv`
     - 3 h, todos como FALHA_CURADA (no período de referência são os mesmos 8 do F1; o novo é só o 01/09/2026). O K2b
     deixa de usar o catálogo e a lista de trips antigos: roda a ferramenta do F1 com tudo da remessa no período de
     referência (até 20/04/2026), estatísticas tiradas da própria série (como no `confere`). Critério inalterado: 8/8
     e FP entre 39 e 43.
  E2 FALHA DE COMUNICAÇÃO (regra E5): a remessa interpolada é float32; os textos "Comm Fail"/"Out of Serv" viraram NaN
     (a contagem por mês está em `estados_texto_por_mes_tag.csv`, mas não o instante). Na conversão, NaN nos 14 sensores
     dos 3 canais vira o texto "Comm Fail" (assim a E5 o vê como falha; o caminho numérico o lê como NaN, como antes).
     Conferido antes de rodar: nesses 14 sensores, as 182.144 células não numéricas da remessa são TODAS texto (nenhuma
     "vazio"), então NaN = texto exatamente; só o rótulo do texto se perde, e a E5 não o usa.
  E3 REFERÊNCIA V0 (18/12/2026, A POSTERIORI, decisão do usuário depois do K2d): o K2b com a referência antiga falhou
     (task 1066f46e) e o K2d (97e0553) mostrou que a conversão está certa e as bases diferem (texto de falha real na
     remessa em 10/04/2025, relógio de 2024 no CSV antigo, paradas). O K2b passa a ser um controle de execução: repetir a
     V0 do K2d (7/8, 48 FP, 15 inconclusivos). P1, P2, S1-S3 e a régua do Thallys ficam inalterados.
  Os sensores vão em hora local (UTC - 3 h), coluna `data_datetime`, só as 15 colunas que os 3 canais usam
  (14 sensores + RUNNING_A).

SAÍDA (artefatos; nenhuma métrica do período novo é impressa no log)
  k2b_resultado.json  métricas do período de referência e o veredito do K2b
  k2_pontos.parquet, k2_episodios.csv, k2_metrics.json  a pipeline congelada na remessa inteira; lidos só por
     k2_avalia.py, commitado antes de abrir.

Uso:  python frente_ocsvm/k2_cica.py --enqueue      (exige o commit no GitHub: cabiunas/exp/ocsvm-validacao)
      python frente_ocsvm/k2_cica.py --local RM SAIDA [--so-prepara]   (RM = pasta da remessa com interp_30s/)
"""
from clearml import Task  # noqa: F401  (antes do argparse: o worker injeta argumentos por patch)
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
NOME = "ocsvm | K2 pipeline congelada (F1) na remessa dez/2026"
DS_REMESSA = "5d65449716b743fd829f800e09f7d0a1"
REPO, BRANCH = "git@github.com:Science-DFix/Branch_Cabiunas.git", "exp/ocsvm-validacao"
DOCKER = "pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime"  # o das tasks de produção
PACOTES = ["clearml", "numpy==2.3.5", "pandas==2.2.3", "scikit-learn==1.8.0", "scipy==1.16.3", "pyarrow",
           "tensorflow==2.20.0", "keras==3.13.0"]
FIM_REF = "2026-04-20"


def prepara(rm: Path, saida: Path, e2: bool = True):
    import f1_congelado as F
    import k2_conversao as K
    import comum as C
    saida.mkdir(parents=True, exist_ok=True)
    sens = [c for v in F.P.GROUP_SENSORS.values() for c in v]
    cols = sens + ["RUNNING_A"]
    partes = []
    for p in sorted((rm / "interp_30s").glob("*.parquet")):
        d = pd.read_parquet(p, columns=cols)
        d.index = pd.DatetimeIndex(d.index) - pd.Timedelta(hours=3)  # UTC ingênuo -> hora local
        partes.append(d)
    d = pd.concat(partes).sort_index()
    d = d[~d.index.duplicated()]
    nan = d[sens].isna()
    d = d.astype(object)
    if e2:  # emenda E2 (o K2d testa sem ela)
        d[sens] = d[sens].mask(nan, "Comm Fail")
    d.index.name = "data_datetime"
    d.to_csv(saida / "sensores_k2.csv", date_format="%Y-%m-%d %H:%M:%S")
    diario = next(rm.glob("Tabela_Alarmes*.csv"))
    K.converte_catalogo(diario, C.TAGS_C4).to_csv(saida / "catalogo_k2.csv", index=False)
    r = pd.read_csv(rm / "registro_trips_utc.csv")
    t = pd.to_datetime(r["evento"], utc=True).dt.tz_localize(None) - pd.Timedelta(hours=3)
    pd.DataFrame({"Tag Alarme": "FALHA_CURADA", "Data da Ocorrência": t.dt.floor("s"), "Status": "ACT"}) \
        .to_csv(saida / "trips_k2.csv", index=False)
    info = dict(linhas=len(d), inicio=str(d.index[0]), fim=str(d.index[-1]),
                nan_por_sensor={c: int(nan[c].sum()) for c in sens}, trips=[str(x) for x in t])
    (saida / "conversao.json").write_text(json.dumps(info, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in info.items() if k != "nan_por_sensor"}, ensure_ascii=False), flush=True)
    return saida / "sensores_k2.csv", saida / "catalogo_k2.csv", saida / "trips_k2.csv"


def k2b(sens, cat, trips, saida):
    import f1_congelado as F
    *_, met = F.roda(str(sens), str(cat), str(trips), FIM_REF, None)
    det, n, fp = met["falhas_detectadas"], met["n_falhas_catalogadas"], met["n_episodios_falso_positivo"]
    inc = met["n_episodios_inconclusivo"]
    r = dict(ok=bool(det == 7 and n == 8 and fp == 48 and inc == 15), det=det, n_trips=n, fp=fp,  # emenda E3: repete a V0
             inconclusivos=inc, fp_mes=round(float(met["falso_positivo_por_mes"]), 3),
             referencia=dict(det=7, fp=48, inconclusivos=15, fp_mes=3.281, origem="K2d V0, task 8af6b907"))
    (saida / "k2b_resultado.json").write_text(json.dumps(r, indent=1, ensure_ascii=False))
    print("K2b", json.dumps(r, ensure_ascii=False), flush=True)
    return r


def k2(sens, cat, trips, saida):
    import f1_congelado as F
    cong = json.loads(F.CONGELADO.read_text())
    pontos, _, canais, final, op, cls, met = F.roda(str(sens), str(cat), str(trips), None, cong)
    df = pd.DataFrame({**{f"canal_{k}": v.astype("int8") for k, v in canais.items()},
                       **{f"score_{k}": pontos[k]["score"].reindex(final.index) for k in pontos},
                       "is_anom_point": final.astype("int8"), "operational_state": op})
    df.to_parquet(saida / "k2_pontos.parquet")
    cls.to_csv(saida / "k2_episodios.csv", index=False)
    (saida / "k2_metrics.json").write_text(json.dumps(met, indent=1, default=str))
    print("K2 gravado (métricas só nos artefatos)", flush=True)


def executa(rm: Path, saida: Path, so_prepara=False):
    sens, cat, trips = prepara(rm, saida)
    if so_prepara:
        return
    tk = Task.current_task()
    for nome in ("conversao.json", "catalogo_k2.csv", "trips_k2.csv"):
        if tk is not None:
            tk.upload_artifact(nome.split(".")[0], artifact_object=str(saida / nome))
    r = k2b(sens, cat, trips, saida)
    if tk is not None:
        tk.upload_artifact("k2b_resultado", artifact_object=str(saida / "k2b_resultado.json"))
    if not r["ok"]:
        print("K2b FALHOU: a conversão não serve; o K2 não roda (INVÁLIDO).", flush=True)
        return
    k2(sens, cat, trips, saida)
    if tk is not None:
        for nome in ("k2_pontos.parquet", "k2_episodios.csv", "k2_metrics.json"):
            tk.upload_artifact(nome.rsplit(".", 1)[0], artifact_object=str(saida / nome))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enqueue", action="store_true")
    ap.add_argument("--local", nargs=2, metavar=("RM", "SAIDA"))
    ap.add_argument("--so-prepara", action="store_true")
    a = ap.parse_args()
    if a.local:
        executa(Path(a.local[0]), Path(a.local[1]), a.so_prepara)
        return
    if a.enqueue and not os.environ.get("CLEARML_TASK_ID"):  # no worker o --enqueue volta pelos argumentos
        raiz = AQUI.parent
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=raiz, text=True).strip()
        remoto = subprocess.check_output(["git", "ls-remote", "cabiunas", f"refs/heads/{BRANCH}"], cwd=raiz, text=True)
        assert remoto.startswith(commit), f"faça push de {commit[:7]} para cabiunas/{BRANCH} antes"
        t = Task.init(project_name="TesteMLCab", task_name=NOME, reuse_last_task_id=False)
        t.set_base_docker(DOCKER)
        t.set_packages(PACOTES)
        t.set_script(repository=REPO, branch=BRANCH, commit=commit)
        t.execute_remotely(queue_name="default")
    if os.environ.get("CLEARML_TASK_ID"):
        Task.init(project_name="TesteMLCab", task_name=NOME)
    from clearml import Dataset
    base = Path(tempfile.mkdtemp(prefix="k2_"))
    rm = Path(Dataset.get(dataset_id=DS_REMESSA).get_local_copy())
    executa(rm, base / "saida")


if __name__ == "__main__":
    main()
