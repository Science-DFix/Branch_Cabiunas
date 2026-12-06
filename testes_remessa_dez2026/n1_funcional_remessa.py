#!/usr/bin/env python3
"""N1 -- teste funcional do pacote oficial (3a67aaa) com a remessa de dez/2026.

PRÉ-REGISTRO (06/12/2026, commitado antes de enviar)
Origem: a remessa de dez/2026 (interpolado 30 s, 01/2024-21/11/2026, UTC) substitui a base antiga, que tinha
  2025-26 em hora local (relatório de exploração de 06/12). A branch oficial da entrega,
  SIMPred-Petrobras/cabiunas-models feat/pacote-respostas-engenharia 3a67aaa, ainda não foi usada com ela.
  Antes de qualquer teste caro (EXP 91, retreino de 16 meses), conferir que o pacote, SEM MUDAR UMA LINHA, lê a
  remessa convertida, retreina e infere de ponta a ponta.
Insumos: pacote = estrutura_pra_prod/Cabiunas DESTA branch (Science-DFix/Branch_Cabiunas pacote-oficial/respostas-engenharia,
  cópia sem alteração do 3a67aaa: código + 16 bundles; o teste não muda nenhum arquivo dela);
  remessa = Dataset com os 35 parquets convertidos (prefixo bapiha02- retirado, texto do PI -> NaN, índice UTC),
  a tabela de alarmes e o registro de trips em UTC (registro antigo +3 h em 2025-26; 17/01/2024 no lugar de
  16/01; + 01/09/2026). Pilha declarada pelo pacote: Python 3.12, numpy 2.4, pandas 3, scikit-learn 1.8.
Passos e critérios:
  C-NEG controle negativo: `diagnostico_entrada` dos 16 bundles sobre 7 d da remessa com os nomes COMO CHEGAM
        (prefixo bapiha02-). Esperado: tags exigidas tidas como ausentes (mostra que a conversão é necessária).
  C0    controle: `tc33003a_exemplo.py` com os 16 bundles do pacote sobre a entrada nova. Esperado: código 2
        (bundle vencido; o último baseline termina em mar/2026).
  C1    entrada convertida (CSV 01/07-21/11/2026, 85 tags): `diagnostico_entrada` sem tag exigida ausente.
  C2    `constroi_bundle.py --mes 2026-09, 2026-10, 2026-11` sobre o histórico da remessa (37 colunas do detector),
        com o registro UTC: código 0 ou 4 (4 = alerta de baseline fora da faixa histórica; esperado em 2026-09 e
        2026-10, porque a parada de mai-ago/2026 espalha os 20.000 pontos estáveis).
  C3    `tc33003a_exemplo.py --dias 82` (reporta 01/09-21/11/2026) com os 16 + 3 bundles e o registro UTC:
        código 0, contrato JSON gerado; registrar estado da saída, episódios, tempo e pico de RAM.
  C5    determinismo: o bundle 2026-11 gerado duas vezes tem os mesmos sha256.
EXPECTATIVA: C-NEG e C0 se comportam como descrito; C1, C2, C3 e C5 passam. Estado da saída não-PLENA em parte
  de set-out/2026 (a base de 400 h estáveis do vb recomeça depois da parada). O trip de 01/09/2026 cai 51 h após a
  volta: espero que NÃO saia alarme antes dele (vb sem base); não é critério.
CRITÉRIO: funcional = C1, C2, C3 e C5 passam e C-NEG e C0 dão o esperado. Qualquer falha: registrar o erro exato e
  parar (este teste não corrige o pacote; qualquer ajuste vira commit próprio nesta branch, depois).

Uso:
  python testes_remessa_dez2026/n1_funcional_remessa.py --enqueue
"""
from clearml import Task  # noqa: F401  (antes do argparse: o worker injeta argumentos por patch)
import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

NOME = "frente_thallys | N1 funcional: pacote 3a67aaa com a remessa dez/2026"
DS_REMESSA = "5d65449716b743fd829f800e09f7d0a1"  # remessa dez/2026 convertida + alarmes + registro UTC
PACOTES = ["numpy>=2.4,<3", "pandas>=3.0,<4", "scikit-learn>=1.8,<1.9", "pyarrow>=16", "tzdata", "clearml"]
AQUI = Path(__file__).resolve().parent
SAIDA = Path(tempfile.gettempdir()) / "n1_saida"
MESES = ["2026-09", "2026-10", "2026-11"]
ENTRADA = ("2026-07-01", "2026-11-22")
# as 37 colunas do detector, nos nomes do pacote
DETECTOR = ["954005_624_TI_0325", "954005_624_TI_0315", "954005_624_TI_0317", "954005_624_TI_0305",
            "954005_624_TI_0307", "954005_624_TI_0303", "954005_624_TI_0301", "TC382_01_A", "TC382_02_A",
            "TC382_03_A", "TC382_04_A", "TC382_05_A", "TC382_06_A", "T5_AVG_A", "954005_624_PI_0315",
            "954005_624_PI_0319", "954005_624_PI_0340", "954005_624_PI_0339", "954005_624_PDI_0317",
            "954005_624_PDI_0302", "954005_624_PDIT_0305", "954005_624_PI_0307", "954005_624_PI_0308", "PI_5134001",
            "954005_624_PDI_0338", "954005_624_PDI_0301", "TV_351X_A", "TV_351Y_A", "TV_352X_A", "TV_352Y_A",
            "TV_353X_A", "TV_353Y_A", "TV_354X_A", "TV_354Y_A", "TV_355X_A", "TV_355Y_A", "RUNNING_A"]

# roda um script do pacote em processo novo e mede o pico de RAM do próprio processo
_WRAP = ("import resource,runpy,sys,json\n"
         "alvo=sys.argv[1]; sys.argv=sys.argv[1:]; rc=0\n"
         "try:\n    runpy.run_path(alvo, run_name='__main__')\n"
         "except SystemExit as e:\n    rc=e.code if isinstance(e.code,int) else (0 if e.code is None else 1)\n"
         "print('@@RSS_MB', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024, flush=True)\n"
         "sys.exit(rc)\n")


def env_limpo():
    e = {k: v for k, v in os.environ.items() if not k.startswith(("CLEARML_", "TRAINS_"))}
    e.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    return e


def roda(script, args, cwd, nome):
    t0 = time.perf_counter()
    p = subprocess.run([sys.executable, "-c", _WRAP, str(script), *map(str, args)], cwd=cwd, env=env_limpo(),
                       capture_output=True, text=True)
    dt = time.perf_counter() - t0
    rss = next((float(l.split()[1]) for l in p.stdout.splitlines() if l.startswith("@@RSS_MB")), None)
    (SAIDA / f"{nome}.log").write_text(p.stdout + "\n--- stderr ---\n" + p.stderr)
    print(f"== {nome}: código {p.returncode}, {dt:.1f} s, RSS {rss} MB", flush=True)
    print(p.stdout[-3000:], flush=True)
    if p.stderr.strip():
        print("stderr:", p.stderr[-2000:], flush=True)
    return dict(codigo=p.returncode, segundos=round(dt, 2), rss_mb=rss)


def sha(d):
    return {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(Path(d).iterdir()) if f.is_file()}


def executa(ds_remessa):
    import numpy as np
    import pandas as pd
    from clearml import Dataset
    SAIDA.mkdir(parents=True, exist_ok=True)
    res = dict(ambiente=dict(python=platform.python_version(), pandas=pd.__version__, numpy=np.__version__,
                             nucleos=os.cpu_count()), insumos=dict(remessa=ds_remessa))
    pk = AQUI.parent / "estrutura_pra_prod" / "Cabiunas"           # o pacote desta branch, sem alteração
    res["insumos"]["commit"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=AQUI, capture_output=True, text=True).stdout.strip()
    rm = Path(Dataset.get(dataset_id=ds_remessa).get_local_copy())
    eq = SAIDA / "Cabiunas"
    if eq.exists():
        shutil.rmtree(eq)
    shutil.copytree(pk, eq)
    scripts = eq / "scripts"
    sys.path.insert(0, str(scripts))
    import cabiunas_inference as ci
    import sklearn
    res["ambiente"]["sklearn"] = sklearn.__version__
    shutil.copy(rm / "registro_trips_utc.csv", eq / "registro_trips.csv")
    res["registro_trips"] = pd.read_csv(eq / "registro_trips.csv").evento.tolist()

    # dados
    meses = sorted((rm / "interp_30s").glob("*.parquet"))
    hist = pd.concat([pd.read_parquet(p, columns=DETECTOR) for p in meses]).sort_index()
    hist.index = hist.index.tz_localize("UTC")
    hist.to_parquet(SAIDA / "historico_detector_30s.parquet")
    ent = pd.concat([pd.read_parquet(p) for p in meses if p.stem >= ENTRADA[0][:7]]).sort_index()
    ent = ent.loc[ENTRADA[0]:ENTRADA[1]]
    ddir = eq / "dados" / "2026_2026"; ddir.mkdir(parents=True, exist_ok=True)
    csv = ddir / f"data_{ent.index[0]:%Y-%m-%d}_{ent.index[-1]:%Y-%m-%d}_raw.csv"
    ent.index.name = "data_datetime"
    ent.to_csv(csv)
    res["entrada"] = dict(arquivo=csv.name, linhas=len(ent), colunas=ent.shape[1], ini=str(ent.index[0]),
                          fim=str(ent.index[-1]), mb=round(csv.stat().st_size / 1e6, 1))
    res["historico"] = dict(linhas=len(hist), colunas=hist.shape[1], ini=str(hist.index[0]), fim=str(hist.index[-1]))
    print(json.dumps(res, indent=1, default=str), flush=True)

    mod_antigos = ci.carregar_modelos(eq / "modelos")
    # C-NEG: nomes como chegam
    bruto = ci.carregar_dados(csv).iloc[-20160:]
    neg = bruto.copy(); neg.columns = ["bapiha02-" + c for c in neg.columns]
    d_neg = ci.diagnostico_entrada(mod_antigos, neg)
    res["C_NEG"] = {k: d_neg.get(k) for k in ("nivel", "mensagem", "tags_mortas") if k in d_neg} | {"chaves": list(d_neg)}
    # C1: convertida
    d1 = ci.diagnostico_entrada(mod_antigos, ci.carregar_dados(csv))
    res["C1"] = {k: d1.get(k) for k in ("nivel", "mensagem", "tags_mortas") if k in d1} | {"chaves": list(d1)}
    # C0: bundles do pacote, sem retreino
    res["C0"] = roda(scripts / "tc33003a_exemplo.py", ["--csv", csv, "--dias", 82], scripts, "c0_bundles_antigos")
    # C2: retreino
    res["C2"] = {}
    for m in MESES:
        r = roda(scripts / "constroi_bundle.py", ["--historico", SAIDA / "historico_detector_30s.parquet", "--mes", m,
                                                  "--trips", eq / "registro_trips.csv", "--saida", eq / "modelos"],
                 scripts, f"c2_bundle_{m}")
        b = sorted((eq / "modelos").glob(f"model_*_{m}-*_PCA4SINAIS"))
        if b:
            mj = json.loads((b[-1] / "modelo.json").read_text())
            r["bundle"] = b[-1].name
            r["modelo"] = {k: mj.get(k) for k in ("baseline_inicio", "baseline_fim", "baseline_span_dias",
                                                  "baseline_folga_dias", "n_baseline", "trips_conhecidos", "alertas")}
        res["C2"][m] = r
    # C5: determinismo do 2026-11
    alt = SAIDA / "modelos_repete"; alt.mkdir(exist_ok=True)
    roda(scripts / "constroi_bundle.py", ["--historico", SAIDA / "historico_detector_30s.parquet", "--mes", "2026-11",
                                          "--trips", eq / "registro_trips.csv", "--saida", alt], scripts, "c5_repete")
    b1 = sorted((eq / "modelos").glob("model_*_2026-11-*_PCA4SINAIS"))
    b2 = sorted(alt.glob("model_*_2026-11-*_PCA4SINAIS"))
    res["C5"] = dict(identicos=bool(b1 and b2 and sha(b1[-1]) == sha(b2[-1])),
                     arquivos=len(sha(b1[-1])) if b1 else 0)
    # C3: inferência com os bundles novos
    res["C3"] = roda(scripts / "tc33003a_exemplo.py", ["--csv", csv, "--dias", 82, "--json", SAIDA / "contrato.json"],
                     scripts, "c3_inferencia")
    inf = scripts / "tc33003a_inferencia.csv"
    if inf.exists():
        shutil.copy(inf, SAIDA / "tc33003a_inferencia.csv")
        s = pd.read_csv(inf, index_col=0)
        res["C3"]["instantes"] = len(s)
        res["C3"]["severidade"] = s["severity"].value_counts().to_dict() if "severity" in s else None
    if (SAIDA / "contrato.json").exists():
        c = json.loads((SAIDA / "contrato.json").read_text())
        res["C3"]["contrato_chaves"] = list(c)
        res["C3"]["estado"] = c.get("estado") or c.get("estado_saida")
    # placar
    res["placar"] = dict(
        C_NEG=bool(res["C_NEG"].get("tags_mortas")),
        C0=res["C0"]["codigo"] == 2,
        C1=not res["C1"].get("tags_mortas"),
        C2=all(v["codigo"] in (0, 4) for v in res["C2"].values()),
        C3=res["C3"]["codigo"] == 0 and (SAIDA / "contrato.json").exists(),
        C5=res["C5"]["identicos"])
    res["placar"]["FUNCIONAL"] = all(res["placar"].values())
    txt = json.dumps(res, indent=1, ensure_ascii=False, default=str)
    print(txt, flush=True)
    (SAIDA / "n1_resultado.json").write_text(txt)
    from clearml import Task as Tk
    tk = Tk.current_task()
    if tk is not None:
        tk.upload_artifact("n1_resultado", artifact_object=str(SAIDA / "n1_resultado.json"))
        for f in sorted(SAIDA.glob("*.log")) + [SAIDA / "contrato.json", SAIDA / "tc33003a_inferencia.csv"]:
            if f.exists():
                tk.upload_artifact(f.stem, artifact_object=str(f))
        novos = [b for b in (eq / "modelos").iterdir() if any(f"_{m}-" in b.name for m in MESES)]
        if novos:
            arq = shutil.make_archive(str(SAIDA / "bundles_novos"), "zip", root_dir=eq / "modelos",
                                      base_dir=".", )
            tk.upload_artifact("bundles_modelos_dir", artifact_object=arq)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enqueue", action="store_true")
    ap.add_argument("--remessa", default=DS_REMESSA)
    a = ap.parse_args()
    if a.enqueue:
        t = Task.init(project_name="TesteMLCab", task_name=NOME)
        t.set_base_docker("python:3.12-slim", docker_setup_bash_script=["apt-get update -qq", "apt-get install -y -qq libgomp1"])
        t.set_packages(PACOTES)
        t.set_parameters({"General/remessa": a.remessa})
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=AQUI, text=True).strip()
        t.set_script(repository="git@github.com:Science-DFix/Branch_Cabiunas.git", branch="pacote-oficial/respostas-engenharia", commit=commit)
        t.execute_remotely(queue_name="default")
    if os.environ.get("CLEARML_TASK_ID"):
        tk = Task.init(project_name="TesteMLCab", task_name=NOME)
        a.remessa = tk.get_parameter("General/remessa") or a.remessa
    executa(a.remessa)


if __name__ == "__main__":
    main()
