#!/usr/bin/env python3
"""N4 -- hipótese única: a vibração acende também por DESLOCAMENTO LENTO de nível (6 h contra a semana anterior).

PRÉ-REGISTRO (07/12/2026, commitado antes de enviar)
Origem: N3 (task 3c7cba95). Nenhuma tag passou o limiar de família; os exploratórios mais coerentes são as sondas de
  vibração (TV_351X/Y, TV_353Y; medida "nível": mediana de 6 h contra os 7 d anteriores) nos perdidos 29/04 e
  04/11/2025. Conferido em 07/12 com a função do próprio pacote: o vb já é o MAIOR z entre as 10 sondas, mas é um z
  instantâneo contra 400 h; nele as sondas NÃO ficam extremas antes desses trips (04/11: TV_353Y 4,5 e TV_354Y 7,3,
  contra p95 normais de 10 e 17). O que a N3 viu é outra grandeza: deriva lenta de nível.
Hipótese: somar ao vb essa deriva lenta faz o detector pegar trips de vibração/mancal que hoje perde, a custo de FP
  aceitável. A STD_FLOW_A (outro exploratório) fica FORA: o holdout tem um trip só e não comporta duas hipóteses.
Canal vm (causal; nada escolhido olhando os trips):
  por sonda i (as 10 tags_vibracao do bundle), na grade de 10 min (mediana, rótulo à direita), só em regime estável
  (máscara do pacote): nivel_i = |mediana(6 h) - mediana(7 d terminando 48 h antes)| / (IQR(mesmos 7 d)/1,349),
  a mesma função `medidas` da N3. Normalização por sonda: nivel_i / p95_i, com p95_i medido em CALIBRAÇÃO
  (10/01/2024-31/01/2025, antes de todo período avaliado). vm_cru = máximo entre sondas. Escala: Q = p95 de vm_cru na
  calibração; vm = vm_cru / Q * (base_vb * k_nivel_a_vb), i.e. o vm passa o limiar A do vb em 5 % do tempo normal da
  calibração. Para a grade de 2 min: último valor de 10 min já fechado (sem futuro).
Integração: vb' = max(vb, vm). Sinais t, p, sp, vb, máscara e resets = os da N2 (artefato `sinais_bundles_novos` da task
  6ba2e68e). Decisão = `prever` do pacote, sem alteração, com o detector do último bundle da N2. Régua = regua/metricas.py.
CONTROLE: sem vm (vb' = vb) o resultado tem de ser IDÊNTICO à N2: M-OFICIAL 5/8 FP 15; M-HOLDOUT 0/1 FP 4.
CRITÉRIO (decidido antes):
  Desenvolvimento (02/2025-04/2026; a detecção aqui é CIRCULAR, porque a hipótese saiu destes trips -- só informa):
    D1 não perde nenhum trip que a N2 pega (27/02, 17/03, 08/04, 09/12/2025, 26/02/2026);
    D2 FP no M-OFICIAL <= 22 (1,5 x 15).
  Holdout (01/05/2026 em diante; NUNCA olhado nas sondas TV antes desta task):
    H1 pega o 01/09/2026 (janela de 48 h);
    H2 FP no holdout <= 6 (4 da N2 + 2).
  PROMISSOR = D1 e D2 e H1 e H2. Mesmo PROMISSOR, é 1 trip: vira candidato para modo sombra, não para produção.
  Falha em H1 -> a deriva lenta não antecipa o trip novo; a hipótese cai (não se ajusta nada e se reenvia).
  Falha em D1/D2/H2 com H1 ok -> custo alto demais nesta forma; registrar e discutir antes de qualquer variante.

Uso:
  python testes_remessa_dez2026/n4_vibracao_lenta.py --enqueue
"""
from clearml import Task  # noqa: F401  (antes do argparse: o worker injeta argumentos por patch)
import argparse
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import n1_funcional_remessa as n1  # noqa: E402
from n2_linha_de_base import PERIODOS  # noqa: E402
from n3_anatomia_trips import medidas  # noqa: E402

NOME = "frente_thallys | N4 vibração por deriva lenta (hipótese única, holdout 01/09/2026)"
TASK_N2 = "6ba2e68ea8274905b3d1113ccbea2894"
SAIDA = Path(tempfile.gettempdir()) / "n4_saida"
CALIB = ("2024-01-10", "2025-01-31 23:59:59")
DEV_DETECTADOS_N2 = ["2025-02-27", "2025-03-17", "2025-04-08", "2025-12-09", "2026-02-26"]


def executa(ds_remessa):
    import numpy as np
    import pandas as pd
    from clearml import Dataset
    from regua.metricas import avalia, episodios_de_serie
    SAIDA.mkdir(parents=True, exist_ok=True)
    pk = AQUI.parent / "estrutura_pra_prod" / "Cabiunas"
    sys.path.insert(0, str(pk / "scripts"))
    import cabiunas_inference as ci
    res = dict(insumos=dict(remessa=ds_remessa, task_n2=TASK_N2, commit=subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=AQUI, capture_output=True, text=True).stdout.strip()))
    t2 = Task.get_task(task_id=TASK_N2)
    proc = pd.read_parquet(t2.artifacts["sinais_bundles_novos"].get_local_copy())
    proc["mask"] = proc["mask"].astype(bool)
    proc["reset"] = proc["reset"].astype(bool)
    mz = t2.artifacts["modelos"].get_local_copy()
    mdir = Path(mz) if Path(mz).is_dir() else SAIDA / "modelos_n2"
    if not Path(mz).is_dir():
        zipfile.ZipFile(mz).extractall(mdir)
    dets = sorted(mdir.rglob("detector.json"))
    det = json.loads(dets[-1].read_text())
    res["detector_de"] = str(dets[-1].parent.name)
    TV = det["tags_vibracao"]
    thrA = det["base"]["vb"] * det["k_nivel_a"]["vb"]

    rm = Path(Dataset.get(dataset_id=ds_remessa).get_local_copy())
    raw = pd.concat([pd.read_parquet(p, columns=TV + ["RUNNING_A", "T5_AVG_A"])
                     for p in sorted((rm / "interp_30s").glob("*.parquet"))]).sort_index().astype("float64")
    raw.index = raw.index.tz_localize("UTC")
    with contextlib.redirect_stdout(io.StringIO()):
        g = ci.preparar_grade(raw)
    _, estavel, _, _ = ci._mascara(g)
    X10 = g[TV].where(estavel, axis=0).resample("10min", label="right", closed="right").median()
    N = pd.DataFrame({c: medidas(X10[c], X10.index)["nivel"] for c in TV})
    cal = N.loc[CALIB[0]:CALIB[1]]
    p95 = cal.quantile(.95)
    vm_cru = (N / p95).max(axis=1)
    Q = float(vm_cru.loc[CALIB[0]:CALIB[1]].quantile(.95))
    vm10 = vm_cru / Q * thrA
    res["calibracao"] = dict(p95_por_sonda=p95.round(3).to_dict(), Q=Q, limiar_A_vb=thrA,
                             amostras=int(cal.notna().any(axis=1).sum()))
    # para a grade de 2 min: o último valor de 10 min JÁ FECHADO (rótulo à direita = fim do bloco)
    vm = vm10.reindex(proc.index, method="ffill", tolerance=pd.Timedelta("10min"))
    vm.to_frame("vm").to_parquet(SAIDA / "vm.parquet")

    def mede(p, rotulo):
        with contextlib.redirect_stdout(io.StringIO()):
            dec = ci.prever({"detector": det}, p)
        s = pd.DataFrame({"alarme": dec["is_anomaly"].astype(int), "vigiado": dec["vigiado"].astype(int)})
        s.rename_axis("ts").to_csv(SAIDA / f"serie_{rotulo}.csv.gz")
        s = s.reindex(pd.date_range(s.index[0], s.index[-1], freq="2min"))
        al, vig = s["alarme"].fillna(0).astype(bool), s["vigiado"].fillna(0).astype(bool)
        trips = sorted(ci.carregar_trips(rm / "registro_trips_utc.csv"))
        out = {}
        for nome, (ini, fim, excl) in PERIODOS.items():
            T = [t for t in trips if str(t.date()) not in excl]
            r = avalia(al, vig, T, inicio_periodo=pd.Timestamp(ini, tz="UTC"),
                       fim_periodo=pd.Timestamp(fim, tz="UTC") if fim else None)
            out[nome] = dict(r.linha(), perdidos=[k[:10] for k, v in r.por_evento.items() if not v["det"]],
                             detectados=[k[:10] for k, v in r.por_evento.items() if v["det"]], por_evento=r.por_evento)
            print(rotulo, nome, r.linha(), "perdidos", out[nome]["perdidos"], flush=True)
        out["episodios_holdout"] = [dict(ini=str(a), fim=str(b)) for a, b in episodios_de_serie(al)
                                    if a >= pd.Timestamp("2026-05-01", tz="UTC")]
        return out

    ctl = mede(proc, "controle_sem_vm")
    c_of, c_ho = ctl["M-OFICIAL"], ctl["M-HOLDOUT"]
    res["controle"] = dict(ok=(c_of["det"] == "5/8" and c_of["fp"] == 15 and c_ho["det"] == "0/1" and c_ho["fp"] == 4),
                           M_OFICIAL=c_of, M_HOLDOUT=c_ho)
    print("CONTROLE (= N2?):", res["controle"]["ok"], flush=True)

    p4 = proc.copy()
    p4["vb"] = np.fmax(proc["vb"].to_numpy(), vm.to_numpy())   # fmax: NaN de um lado não apaga o outro
    res["fracao_vb_acima_A"] = dict(
        antes=float((proc["vb"][proc["mask"]] > thrA).mean()), depois=float((p4["vb"][p4["mask"]] > thrA).mean()))
    r4 = mede(p4, "com_vm")
    res["medidas"] = r4
    of, ho = r4["M-OFICIAL"], r4["M-HOLDOUT"]
    crit = dict(D1=all(d in of["detectados"] for d in DEV_DETECTADOS_N2), D2=of["fp"] <= 22,
                H1=ho["det"] == "1/1", H2=ho["fp"] <= 6)
    res["criterios"] = crit
    res["veredito"] = ("CONTROLE FALHOU" if not res["controle"]["ok"] else
                       "PROMISSOR" if all(crit.values()) else
                       "CAI (não antecipa o 01/09)" if not crit["H1"] else "CUSTO ALTO (H1 ok)")
    print("CRITÉRIOS:", crit, "| VEREDITO:", res["veredito"], flush=True)
    txt = json.dumps(res, indent=1, ensure_ascii=False, default=str)
    (SAIDA / "n4_resultado.json").write_text(txt)
    tk = Task.current_task()
    if tk is not None:
        tk.upload_artifact("n4_resultado", artifact_object=str(SAIDA / "n4_resultado.json"))
        tk.upload_artifact("vm", artifact_object=str(SAIDA / "vm.parquet"))
        for rot in ("controle_sem_vm", "com_vm"):
            tk.upload_artifact(f"serie_{rot}", artifact_object=str(SAIDA / f"serie_{rot}.csv.gz"))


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
