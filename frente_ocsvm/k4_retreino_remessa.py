#!/usr/bin/env python3
"""K4 -- os 3 OCSVM retreinados do zero SÓ com a remessa dez/2026, mesma receita da produção, na mesma régua.

PRÉ-REGISTRO (18/12/2026, commitado antes de converter, treinar ou avaliar qualquer coisa)
Pergunta (pedido do usuário, 18/12): retreinar a OCSVM com a remessa nova. O K2d mostrou que a remessa difere do CSV
  antigo (texto de falha real em 10/04/2025, relógio de 2024, paradas): os modelos de produção foram treinados num dado
  com 2024 deslocado 3 h do catálogo. O K4 mede o que muda quando o treino também vem da remessa.
JÁ VISTO, DECLARADO: K1, K2d (a congelada na remessa, período de referência: V0 = 7/8, 48 FP, 15 inconclusivos,
  3,281 FP/mês); a remessa pela EDA e pelos N1-N14. O K2 (congelada no período novo) está rodando (task f20424f7) e não
  foi aberto quando este docstring foi escrito.

DADOS (tudo da remessa, Dataset 5d654497): sensores = `k2_cica.prepara` (hora local, E2 ligada: NaN dos 14 sensores
  -> "Comm Fail"); catálogo = o diário inteiro (todas as tags) no formato `alarmes_selecionados_turbina_a.csv`; trips =
  `registro_trips_utc.csv` - 3 h. Publicados como Dataset novo, com os nomes de arquivo que as configs esperam.
TREINO: as 3 tasks de produção clonadas (temp b494d457, vib 9c344688, óleo fc4123fb), mesmo código; muda SÓ:
  CLEARML_DATASET_ID = o Dataset novo; DATA_END_DATE = null (pontua até 21/11/2026; o treino continua só antes de
  AUTOML_OOS_SPLIT_DATE = 01/07/2025); percentil e debounce FIXOS nos de produção (temp p97,5/d1, vib p95/d4,
  óleo p99,9/d12), como no A5, para isolar o efeito do dado. Semente 42, nu 0,05, 50 mil amostras.
  Efeito colateral declarado: o clip das features é tirado da série inteira (como na produção), que agora inclui o
  período novo.
DECISÃO E RÉGUA: `f1_congelado.decide` (canal 4 com as 5 tags em 24 h, voto >= 2, 45 min, 48 h, E5), sobre os canais
  dos modelos retreinados; saída no formato do K2 (`k2_pontos.parquet` etc.) e avaliada com `k2_avalia.py` sem mudança
  (P1, P2, S1-S3 e a régua do Thallys no trecho 26).
CONTROLES
  C0 (bloqueante): as 3 tasks terminam com o percentil/debounce fixados e pontuam até >= 21/11/2026 (hora local).
HIPÓTESES
  H1 período de referência (01/07/2024-20/04/2026), contra a V0 do K2d: "não piora" se det >= 7 e FP <= 48;
     "piora" se det < 7 ou FP > 1,25 x 48 = 60; senão "misto".
  H2 período novo (P2 do F1): FP/mês <= 4,3 -> PASSA. 01/09/2026 (P1): só relatado.
  H3 retreinada x congelada no período novo (K2, mesma avaliação): "melhor" se FP_K4 <= 0,8 x FP_K2 e o 01/09 não se
     perde; "pior" se FP_K4 >= 1,25 x FP_K2 ou perde o 01/09 que a K2 pega; senão "parecida". Só se o K2 for válido.
  H4 régua do Thallys (trecho 26): "comparável" se avfm26_K4 <= 1,5 x avfm26 da v2.2 da pesquisa (o critério do K2).
EXPECTATIVAS: C0 ~85 %. H1 não piora ~45 %, misto ~35 %, piora ~20 % (corrigir o relógio de 2024 deve mudar os FP de
  2024, para mais ou para menos). H2 passa ~45 %. H3 parecida ~55 %, melhor ~25 %, pior ~20 %. H4 comparável ~35 %.
LIMITES: 8 trips no período de referência (5 dentro do treino), 1 trip novo (01/09/2026); a camada de decisão foi
  escolhida olhando os 8 trips; o canal 4 continua com as 5 tags escolhidas a posteriori.

Uso:
  python frente_ocsvm/k4_retreino_remessa.py --modo prepara --enqueue     # Cica: converte e publica o Dataset
  python frente_ocsvm/k4_retreino_remessa.py --modo gera --dataset ID     # escreve k4_configs/ (commitar e dar push)
  python frente_ocsvm/k4_retreino_remessa.py --modo envia            # clona as 3 tasks de produção e enfileira
  python frente_ocsvm/k4_retreino_remessa.py --modo junta --enqueue       # Cica: camada de decisão, artefatos no formato K2
  ~/miniconda3/bin/python frente_ocsvm/k2_avalia.py <artefatos do junta> <insumos Thallys> <series_v22> <serie_lote> <saída>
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
RAIZ = AQUI.parent
sys.path.insert(0, str(AQUI))
import k2_cica as K2  # noqa: E402

CFG_DIR = AQUI / "k4_configs"
TASKS_JSON = AQUI / "k4_tasks.json"
FIXOS = {"temp": (97.5, 1), "vib": (95.0, 4), "oleo": (99.9, 12)}
CANAIS = {"temp": ("test_grupo_exp33_mancal_temperatura_isolada", "b494d457161347c293e0d9ccae7ee15a", "mancal_temperatura_isolada"),
          "vib": ("test_grupo_exp34_mancal_vibracao_isolada", "9c344688f7914fbda89963d7af693729", "mancal_vibracao_isolada"),
          "oleo": ("test_grupo_exp38_oleo_pressao_isolada", "fc4123fb935c4907931c69c065b6bc5d", "oleo_pressao_isolada")}
GRUPO = {"temp": "temperatura", "vib": "vibracao", "oleo": "oleo_pressao"}


def commit_publicado():
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=RAIZ, text=True).strip()
    remoto = subprocess.check_output(["git", "ls-remote", "cabiunas", f"refs/heads/{K2.BRANCH}"], cwd=RAIZ, text=True)
    assert remoto.startswith(commit), f"faça push de {commit[:7]} para cabiunas/{K2.BRANCH} antes"
    return commit


def no_cica(nome, modo):
    t = Task.create(project_name="TesteMLCab", task_name=nome, repo=K2.REPO, branch=K2.BRANCH, commit=commit_publicado(),
                    script="frente_ocsvm/k4_retreino_remessa.py", argparse_args=[("modo", modo)],
                    docker=K2.DOCKER, packages=K2.PACOTES)
    Task.enqueue(t, queue_name="default")
    print(nome, t.id, flush=True)


def prepara():
    from clearml import Dataset
    import k2_conversao as KC
    rm = Path(Dataset.get(dataset_id=K2.DS_REMESSA).get_local_copy())
    saida = Path(tempfile.mkdtemp(prefix="k4_"))
    sens, _, trips = K2.prepara(rm, saida)
    diario = next(rm.glob("Tabela_Alarmes*.csv"))
    tags = pd.read_csv(diario, sep=";", encoding="latin1", dtype=str, usecols=["Tag"])["Tag"].dropna().unique()
    pasta = saida / "dataset"
    pasta.mkdir()
    sens.rename(pasta / "sensores_full_2024_2026_30s.csv")
    KC.converte_catalogo(diario, tags).to_csv(pasta / "alarmes_selecionados_turbina_a.csv", index=False)
    trips.rename(pasta / "trips_k4.csv")
    ds = Dataset.create(dataset_project="TesteMLCab", dataset_name="K4 remessa dez2026 no formato de produção")
    ds.add_files(str(pasta))
    ds.upload()
    ds.finalize()
    print("DATASET", ds.id, flush=True)
    tk = Task.current_task()
    if tk is not None:
        tk.upload_artifact("dataset_id", artifact_object={"dataset_id": ds.id})


def gera(dataset_id):
    CFG_DIR.mkdir(exist_ok=True)
    for canal, (cfg, _, _) in CANAIS.items():
        d = json.loads((RAIZ / "configs/calibracao_v4_eq" / f"{cfg}.json").read_text(encoding="utf-8"))
        pct, deb = FIXOS[canal]
        d.update(CLEARML_DATASET_ID=dataset_id, DATA_END_DATE=None, AUTOML_THRESHOLD_PERCENTILES=[pct],
                 AUTOML_DEBOUNCE_GRID=[deb])
        (CFG_DIR / f"k4_{canal}.json").write_text(json.dumps(d, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"configs em {CFG_DIR}")


def envia():
    commit = commit_publicado()
    reg = json.loads(TASKS_JSON.read_text()) if TASKS_JSON.exists() else {}
    for canal, (cfg, tid, _) in CANAIS.items():
        if canal in reg:
            continue
        d = json.loads((CFG_DIR / f"k4_{canal}.json").read_text(encoding="utf-8"))
        t = Task.clone(source_task=tid, name=f"ocsvm-k4::{canal}::{cfg}")
        t.set_script(repository=K2.REPO, branch=K2.BRANCH, commit=commit)
        t.set_parameter("Args/config", f"frente_ocsvm/k4_configs/k4_{canal}.json")
        for k in ("CLEARML_DATASET_ID", "DATA_END_DATE", "AUTOML_THRESHOLD_PERCENTILES", "AUTOML_DEBOUNCE_GRID"):
            t.set_parameter(f"pipeline_config/{k}", str(d[k]))
        Task.enqueue(t, queue_name="default")
        reg[canal] = t.id
        print(canal, t.id, flush=True)
    TASKS_JSON.write_text(json.dumps(reg, indent=2) + "\n")


def junta():
    import f1_congelado as F
    from clearml import Dataset
    reg = json.loads(TASKS_JSON.read_text())
    ds_id = json.loads((CFG_DIR / "k4_temp.json").read_text())["CLEARML_DATASET_ID"]
    root = Path(Dataset.get(dataset_id=ds_id).get_local_copy())
    pontos, c0 = {}, {}
    for canal, (_, _, art) in CANAIS.items():
        t = Task.get_task(task_id=reg[canal])
        p = pd.read_csv(t.artifacts[f"{art}/csv/point_anomalies_all.csv"].get_local_copy(), index_col=0, parse_dates=True,
                        low_memory=False)
        hp = json.loads(Path(t.artifacts[f"{art}/best_model/best_hyperparameters.json"].get_local_copy()).read_text())
        c0[canal] = dict(status=t.status, percentil=hp.get("threshold_percentile"), debounce=hp.get("debounce"),
                         fim=str(p.index.max()))
        pontos[GRUPO[canal]] = p[["is_anom_point", "operational_state"]].assign(is_anom_point=lambda x: x.is_anom_point.astype(bool))
    ok = all(c0[c]["percentil"] == FIXOS[c][0] and int(c0[c]["debounce"]) == FIXOS[c][1] and
             pd.Timestamp(c0[c]["fim"]) >= pd.Timestamp("2026-11-21") for c in CANAIS)
    cat = F.le_catalogo(root / "alarmes_selecionados_turbina_a.csv")
    canais, final, op, cls, met = F.decide(pontos, cat, F.le_texto(str(root / "sensores_full_2024_2026_30s.csv")),
                                           F.le_trips(root / "trips_k4.csv"))
    saida = Path(tempfile.mkdtemp(prefix="k4j_"))
    pd.DataFrame({**{f"canal_{k}": v.astype("int8") for k, v in canais.items()}, "is_anom_point": final.astype("int8"),
                  "operational_state": op}).to_parquet(saida / "k2_pontos.parquet")
    cls.to_csv(saida / "k2_episodios.csv", index=False)
    (saida / "k2_metrics.json").write_text(json.dumps(met, indent=1, default=str))
    (saida / "k4_c0.json").write_text(json.dumps(dict(ok=ok, canais=c0), indent=1))
    import shutil
    shutil.copy(root / "trips_k4.csv", saida / "trips_k2.csv")
    import comum as C
    bruto = pd.read_csv(root / "alarmes_selecionados_turbina_a.csv", dtype=str)
    bruto[bruto["Tag Alarme"].isin(C.TAGS_C4)].to_csv(saida / "catalogo_k2.csv", index=False)
    print("C0", json.dumps(dict(ok=ok, canais=c0)), flush=True)
    tk = Task.current_task()
    if tk is not None:
        for f in ("k2_pontos.parquet", "k2_episodios.csv", "k2_metrics.json", "k4_c0.json", "trips_k2.csv", "catalogo_k2.csv"):
            tk.upload_artifact(f.rsplit(".", 1)[0], artifact_object=str(saida / f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modo", choices=["prepara", "gera", "envia", "junta"], required=True)
    ap.add_argument("--dataset")
    ap.add_argument("--enqueue", action="store_true")
    a = ap.parse_args()
    if a.enqueue and not os.environ.get("CLEARML_TASK_ID"):
        no_cica(f"ocsvm | K4 {a.modo}", a.modo)
        return
    if os.environ.get("CLEARML_TASK_ID"):
        Task.init(project_name="TesteMLCab", task_name=f"ocsvm | K4 {a.modo}")
    {"prepara": prepara, "junta": junta, "envia": envia}.get(a.modo, lambda: gera(a.dataset))()


if __name__ == "__main__":
    main()
