#!/usr/bin/env python3
"""N1b -- fecha o C5 da N1: o retreino com a remessa de dez/2026 é determinístico?

PRÉ-REGISTRO (06/12/2026, commitado antes de enviar)
Origem: na N1 (task 3221cf5d) o C5 não foi medido: o script procurou a pasta do bundle pelo mês servido
  (model_*_2026-11-*), mas o `constroi_bundle.py` nomeia a pasta pelas datas do baseline
  (model_2026-10-02_2026-10-29_PCA4SINAIS). Os dois logs mostravam as mesmas estatísticas; os arquivos não foram
  comparados.
Desenho: mesmo pacote (estrutura_pra_prod/Cabiunas desta branch, sem alteração), mesma remessa (5d654497), mesmo
  histórico (37 colunas do detector, 01/2024-21/11/2026) e mesmo registro UTC da N1. `constroi_bundle.py --mes`
  2026-09, 2026-10 e 2026-11, duas vezes, cada vez numa pasta vazia. A pasta nova de cada execução é achada pela
  diferença de conteúdo da pasta (antes x depois), não pelo nome.
  Também compara com os bundles que a N1 gerou (artefato `bundles_modelos_dir` da task 3221cf5d).
CRITÉRIO: C5 passa se, nos 3 meses, os arquivos das duas execuções têm o mesmo sha256 (todos os arquivos, mesmo
  nome de pasta). A comparação com a N1 é informativa (outro processo, outro worker possível).
EXPECTATIVA: passa nos 3 meses e bate com a N1 (o pacote declara sha256 idêntico entre execuções).

Uso:
  python testes_remessa_dez2026/n1b_determinismo.py --enqueue
"""
from clearml import Task  # noqa: F401  (antes do argparse: o worker injeta argumentos por patch)
import argparse
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import n1_funcional_remessa as n1  # noqa: E402

NOME = "frente_thallys | N1b determinismo do retreino com a remessa dez/2026"
TASK_N1 = "3221cf5dbfdb49f585fb42d07a40f80d"
SAIDA = n1.SAIDA.parent / "n1b_saida"


def gera(script, hist, trips, mes, destino, nome):
    destino.mkdir(parents=True, exist_ok=True)
    antes = {p.name for p in destino.iterdir()}
    r = n1.roda(script, ["--historico", hist, "--mes", mes, "--trips", trips, "--saida", destino], script.parent, nome)
    novas = sorted(p for p in destino.iterdir() if p.is_dir() and p.name not in antes)
    r["pasta"] = novas[-1].name if novas else None
    r["sha256"] = n1.sha(novas[-1]) if novas else {}
    return r


def executa(ds_remessa):
    import pandas as pd
    from clearml import Dataset
    n1.SAIDA = SAIDA                       # os logs do `roda` vão para a pasta desta task
    SAIDA.mkdir(parents=True, exist_ok=True)
    pk = AQUI.parent / "estrutura_pra_prod" / "Cabiunas"
    script = pk / "scripts" / "constroi_bundle.py"
    rm = Path(Dataset.get(dataset_id=ds_remessa).get_local_copy())
    trips = SAIDA / "registro_trips.csv"
    shutil.copy(rm / "registro_trips_utc.csv", trips)
    meses = sorted((rm / "interp_30s").glob("*.parquet"))
    hist = pd.concat([pd.read_parquet(p, columns=n1.DETECTOR) for p in meses]).sort_index()
    hist.index = hist.index.tz_localize("UTC")
    hp = SAIDA / "historico_detector_30s.parquet"
    hist.to_parquet(hp)
    # bundles da N1
    n1_dir = SAIDA / "bundles_n1"
    try:
        z = Task.get_task(task_id=TASK_N1).artifacts["bundles_modelos_dir"].get_local_copy()
        if Path(z).is_dir():
            n1_dir = Path(z)
        else:
            zipfile.ZipFile(z).extractall(n1_dir)
    except Exception as e:  # informativo: não derruba o teste
        print("aviso: bundles da N1 indisponíveis:", e, flush=True)
    res = dict(insumos=dict(remessa=ds_remessa, task_n1=TASK_N1,
                            commit=subprocess.run(["git", "rev-parse", "HEAD"], cwd=AQUI, capture_output=True,
                                                  text=True).stdout.strip()), meses={})
    for m in n1.MESES:
        a = gera(script, hp, trips, m, SAIDA / "exec_a", f"a_{m}")
        b = gera(script, hp, trips, m, SAIDA / "exec_b", f"b_{m}")
        c = n1.sha(n1_dir / a["pasta"]) if a["pasta"] and (n1_dir / a["pasta"]).is_dir() else None
        res["meses"][m] = dict(pasta=a["pasta"], codigos=[a["codigo"], b["codigo"]], arquivos=len(a["sha256"]),
                               mesma_pasta=a["pasta"] == b["pasta"],
                               identicos_a_b=bool(a["sha256"]) and a["sha256"] == b["sha256"],
                               diferentes_a_b=sorted(k for k in a["sha256"] if a["sha256"].get(k) != b["sha256"].get(k)),
                               identico_a_n1=None if c is None else c == a["sha256"],
                               sha256=a["sha256"])
    res["C5"] = all(v["identicos_a_b"] and v["mesma_pasta"] for v in res["meses"].values())
    txt = json.dumps(res, indent=1, ensure_ascii=False)
    print(txt, flush=True)
    (SAIDA / "n1b_resultado.json").write_text(txt)
    tk = Task.current_task()
    if tk is not None:
        tk.upload_artifact("n1b_resultado", artifact_object=str(SAIDA / "n1b_resultado.json"))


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
