#!/usr/bin/env python3
"""N8 no Cica: refaz a v2.2 do Thallys (EXP 113, Dataset "EXP124 insumos") e roda o N8 (pré-registro em
n8_v22_mais_mancal.py, commit 297f9b0), como na execução local de 10/12/2026.

Passos no worker:
  1. cópia do Dataset a4b4f1bf (código e insumos do Thallys) numa pasta gravável;
  2. monta data_local/ (os resNNN_final.json, o S106.npz e o módulo da v2.1 nos caminhos que o código dele espera) e
     aponta a linha DADOS dos EXP 91 e 95 (fora das conferências de sha) para uma pasta local com os mesmos insumos;
  3. exporta_series_v22.py (EXP 113 completo; confere mede_110 = res113_final nas 16 composições);
  4. n8_v22_mais_mancal.py, com as séries do N5 e do N7 baixadas antes (o filho roda sem variáveis CLEARML_*).

Uso:  python testes_remessa_dez2026/n8_cica.py --enqueue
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
NOME = "frente_thallys | N8 v2.2 (EXP 113 refeito) OU camadas do mancal, na régua do Thallys"
DS_THALLYS = "a4b4f1bfc24e4e96ad69f9531bc4aea5"
PACOTES = ["numpy==2.3.5", "pandas==2.3.3", "scikit-learn==1.8.0", "scipy==1.16.3", "pyarrow", "tzdata", "clearml"]
FINAIS = {"100": "05c465d5", "104": "12a7b4cc", "106": "b76f1759", "107": "1dbae519", "108": "cf279805",
          "109": "d083dcac", "110": "502858ea", "113": "f6cd95c3", "121": "d0137961", "122": "a948f180",
          "123": "37471448"}
DADOS_ORIG = 'DADOS = Path("/home/thallys/Documents/projeto-petrobras/Analise-exploratoria-dos-dados/analise_cabiunas")'
SERIES_NOSSAS = {"serie_so_rapido": "7e0c298e19df457e8f7b83f727d9dbcb", "serie_so_mancal": "c43a14a8e25347b6a37def2afe7568ae"}


def liga(origem, destino):
    destino.parent.mkdir(parents=True, exist_ok=True)
    if destino.exists() or destino.is_symlink():
        destino.unlink()
    destino.symlink_to(origem)


def monta(pasta):
    ins = pasta / "insumos"
    for n, h in FINAIS.items():
        liga(ins / f"res{n}_final.json", pasta / "data_local" / f"exp{n}" / f"final_{h}" / "resultado.json")
    liga(ins / "S106.npz", pasta / "data_local" / "exp106" / "final_b76f1759" / "S.npz")
    liga(ins / "cabiunas_inference_v21.py", pasta / "data_local" / "exp113" / "insumos" / "cabiunas_inference_v21.py")
    dados = pasta / "dados_thallys"
    liga(ins / "data_2024-01-01_2026-11-21_raw.csv",
         dados / "dados" / "new_dados" / "csv_pacote" / "2024_2026" / "data_2024-01-01_2026-11-21_raw.csv")
    liga(ins / "grade2min_nova_38tags.parquet", dados / "dados" / "new_dados" / "parquet" / "grade2min_nova_38tags.parquet")
    for f in ("91_base_utc.py", "95_ae_config_igual.py"):
        p = pasta / "experiments" / f
        txt = p.read_text()
        assert txt.count(DADOS_ORIG) == 1, f
        p.write_text(txt.replace(DADOS_ORIG, f'DADOS = Path("{dados}")  # local (era /home/thallys/...)'))


def roda(args, env):
    print("$", " ".join(map(str, args)), flush=True)
    r = subprocess.run([sys.executable, *map(str, args)], env=env)
    assert r.returncode == 0, f"falhou ({r.returncode}): {args[0]}"


def executa(procs):
    from clearml import Dataset
    base = Path(tempfile.mkdtemp(prefix="n8_"))
    pasta = Path(Dataset.get(dataset_id=DS_THALLYS).get_mutable_local_copy(str(base / "insumos_thallys")))
    monta(pasta)
    nossas = base / "series_nossas"
    nossas.mkdir()
    for nome, tid in SERIES_NOSSAS.items():
        shutil.copy(Task.get_task(task_id=tid).artifacts[nome].get_local_copy(), nossas / f"{nome}.csv.gz")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("CLEARML_", "TRAINS_"))}
    env.update(EXP98_GRADE85=str(pasta / "insumos" / "grade2min_85tags.parquet"), EXP113_PROCS=str(procs),
               MPLBACKEND="Agg", N8_SERIES_NOSSAS=str(nossas))
    sv22, saida = base / "series_v22", base / "n8_saida"
    roda([AQUI / "exporta_series_v22.py", pasta, sv22], env)
    roda([AQUI / "n8_v22_mais_mancal.py", pasta, sv22, saida], env)
    tk = Task.current_task()
    if tk is not None:
        tk.upload_artifact("n8_resultado", artifact_object=str(saida / "n8_resultado.json"))
        tk.upload_artifact("confere_res113", artifact_object=str(sv22 / "confere_res113.json"))
        zp = shutil.make_archive(str(base / "series_v22"), "zip", sv22)
        tk.upload_artifact("series_v22", artifact_object=zp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enqueue", action="store_true")
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    if a.enqueue:
        t = Task.init(project_name="TesteMLCab", task_name=NOME)
        t.set_base_docker("python:3.12-slim", docker_setup_bash_script=["apt-get update -qq", "apt-get install -y -qq libgomp1"])
        t.set_packages(PACOTES)
        t.set_parameters({"General/procs": a.procs})
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=AQUI, text=True).strip()
        t.set_script(repository="git@github.com:Science-DFix/Branch_Cabiunas.git",
                     branch="pacote-oficial/respostas-engenharia", commit=commit)
        t.execute_remotely(queue_name="default")
    if os.environ.get("CLEARML_TASK_ID"):
        tk = Task.init(project_name="TesteMLCab", task_name=NOME)
        a.procs = int(tk.get_parameter("General/procs") or a.procs)
    executa(a.procs)


if __name__ == "__main__":
    main()
