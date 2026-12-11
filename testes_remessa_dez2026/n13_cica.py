#!/usr/bin/env python3
"""N13 no Cica: monta os insumos do Thallys como no N8 (n8_cica.monta), baixa as séries da v2.2 do N8 no Cica
(artefato `series_v22` da task af6e4f324583409ea365b6ea1c07d2ae) e as do N5/N7, e roda n13_niveis_de_alerta.py
(pré-registro no cabeçalho dele) num subprocesso sem variáveis CLEARML_*/TRAINS_*.

Uso:  python testes_remessa_dez2026/n13_cica.py --enqueue
"""
from clearml import Task  # noqa: F401  (antes do argparse: o worker injeta argumentos por patch)
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import n8_cica as N8C  # noqa: E402

NOME = "frente_thallys | N13 níveis de alerta e curva de orçamento de avisos falsos"
TASK_N8 = "af6e4f324583409ea365b6ea1c07d2ae"


def executa():
    from clearml import Dataset
    base = Path(tempfile.mkdtemp(prefix="n13_"))
    pasta = Path(Dataset.get(dataset_id=N8C.DS_THALLYS).get_mutable_local_copy(str(base / "insumos_thallys")))
    N8C.monta(pasta)
    nossas = base / "series_nossas"
    nossas.mkdir()
    for nome, tid in N8C.SERIES_NOSSAS.items():
        shutil.copy(Task.get_task(task_id=tid).artifacts[nome].get_local_copy(), nossas / f"{nome}.csv.gz")
    t8 = Task.get_task(task_id=TASK_N8)
    sv22 = base / "series_v22"
    z = t8.artifacts["series_v22"].get_local_copy()
    if Path(z).is_dir():
        shutil.copytree(z, sv22)
    else:
        shutil.unpack_archive(z, sv22)
    shutil.copy(t8.artifacts["n8_resultado"].get_local_copy(), AQUI / "n8_resultado.json")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("CLEARML_", "TRAINS_"))}
    env.update(EXP98_GRADE85=str(pasta / "insumos" / "grade2min_85tags.parquet"), MPLBACKEND="Agg",
               N8_SERIES_NOSSAS=str(nossas))
    saida = base / "n13_saida"
    N8C.roda([AQUI / "n13_niveis_de_alerta.py", pasta, sv22, saida], env)
    tk = Task.current_task()
    if tk is not None:
        tk.upload_artifact("n13_resultado", artifact_object=str(saida / "n13_resultado.json"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enqueue", action="store_true")
    a = ap.parse_args()
    if a.enqueue:
        t = Task.init(project_name="TesteMLCab", task_name=NOME)
        t.set_base_docker("python:3.12-slim", docker_setup_bash_script=["apt-get update -qq", "apt-get install -y -qq libgomp1"])
        t.set_packages(N8C.PACOTES)
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=AQUI, text=True).strip()
        t.set_script(repository="git@github.com:Science-DFix/Branch_Cabiunas.git",
                     branch="pacote-oficial/respostas-engenharia", commit=commit)
        t.execute_remotely(queue_name="default")
    if os.environ.get("CLEARML_TASK_ID"):
        Task.init(project_name="TesteMLCab", task_name=NOME)
    executa()


if __name__ == "__main__":
    main()
