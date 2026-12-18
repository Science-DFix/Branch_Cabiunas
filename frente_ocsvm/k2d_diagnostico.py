#!/usr/bin/env python3
"""K2d -- diagnóstico do K2b que falhou (task 1066f46e: 7/8, 48 FP, 15 inconclusivos, 3,281 FP/mês, contra 8/41/25 e
2,816 da referência). Só dado novo: os sensores, o canal 4 e os trips saem da remessa dez/2026 (Dataset 5d654497).
Do passado entram só os modelos congelados (como no F1) e os NÚMEROS de referência; o CSV antigo de sensores não é lido.

PRÉ-REGISTRO (18/12/2026, commitado antes de rodar qualquer variante)
Pergunta: qual passo da conversão faz a pipeline congelada mudar de resultado na remessa?
JÁ VISTO, DECLARADO: o resultado agregado do K2b (acima); o RUNNING_A da remessa no período de referência é 0/1
  exato, com 1,2 % de lacunas; o limiar de transiente congelado (`f1_congelado.json`) é 0 nos três canais, o mesmo que
  a série nova dá, então ele não é a causa. Nenhum episódio do K2b foi visto (a task só gravou o agregado).
VARIANTES (período de referência, até 20/04/2026; régua e camada de decisão do F1, sem mudança)
  V0  o K2b de novo (E2 ligada; clip tirado da própria série). Controle de execução: tem de repetir 7/8, 48, 15.
  V1  sem a E2: NaN dos 14 sensores fica NaN (a regra E5 de falha de comunicação não vê nada).
  V2  E2 ligada, clip CONGELADO (`f1_congelado.json`, o mesmo do F1 para dado novo).
  V3  V1 + V2.
SAÍDA por variante: métricas, a lista de episódios classificados e, por trip, o 1º episódio de detecção.
LEITURA (fixada antes): uma variante "explica" se der 8/8 e FP entre 39 e 43 (o critério do K2b). Se nenhuma explicar,
  a causa está nos próprios valores da remessa (interpolação/precisão) e o próximo passo é dizer quais canais mudam,
  comparando os votos por canal entre variantes; o K2 segue INVÁLIDO até haver variante que explique.
  Se V2 ou V3 explicar, a correção vira emenda E3 do K2 (usar o clip congelado, que é o procedimento do F1 para dado
  novo); se só V1 explicar, a E2 sai e a E5 fica sem efeito na remessa (registrar como limitação).
EXPECTATIVAS: V0 repete ~95 %. V1 explica ~35 % (a queda de 25 para 15 inconclusivos não é da E5, que só mexe nos
  votos). V2 explica ~30 %. V3 ~45 %. Nenhuma ~40 %.
EXECUÇÃO: Cica, uma task por variante (~27 min e ~7 GB cada).

RESULTADO (18/12/2026; tasks V0 8af6b907, V1 41322c96, V2 46ebd1d9, V3 b875c527; pré-registro 9cf860f)
          det   FP  inconcl.  FP/mês
    V0    7/8   48     15     3,281   (repete o K2b: execução OK)
    V1    8/8   51     16     3,487
    V2    7/8   48     15     3,281   (= V0: o clip não importa)
    V3    8/8   51     16     3,487   (= V1)
  NENHUMA EXPLICA no critério (FP fora de 39-43). PLACAR: acertei V0 (~95 %); errei a ordem (apostei mais em V3/V2).
  DIAGNÓSTICO (a posteriori, só com a remessa e a lista de episódios da produção, que é resultado e não dado):
  (1) Os modelos leem a remessa igual: em V1 os 8 trips nascem no MESMO minuto da produção (25/02 22:51 ... 26/02 11:47).
  (2) O 11/04/2025 cai pela E5, não por erro da conversão: a remessa tem "Out of Serv" em 12 dos 14 sensores em
      10/04/2025 17:56-19:07 (hora local); a janela de 6 h da E5 cobre o nascimento do episódio (21:14). O CSV antigo não
      tinha esse texto ali (a produção com E5 manteve 8/8). A E2 é fiel: o texto existe, só o rótulo se perdeu.
  (3) 12 episódios sem par, quase todos de 2024, nascem exatamente 3 h ANTES dos da produção (ex.: 31/08/2024 10:31 x
      13:31). Coerente com o relatório da EDA da remessa (N1): no CSV antigo, 2024 estava em UTC e 2025-26 em hora local.
      Na remessa tudo vai para hora local; na produção, 2024 ficou 3 h fora do catálogo do canal 4.
  (4) 5 inconclusivos da produção em 2025 viram FP: na remessa não há parada nas 48 h seguintes (RUNNING_A = 1 e
      TC382_03_A > 150 o tempo todo). Não dá para ver, sem o CSV antigo, o que ele tinha ali (lacuna ou zero).
  LEITURA: o K2b não falha por defeito da conversão, e sim porque as duas bases diferem em texto de falha, relógio de 2024
  e paradas. A régua de referência da produção (8/8, 41 FP) não vale para a remessa. Pela regra fixada, o K2 segue
  INVÁLIDO; reabri-lo com outra referência (V0 = a congelada na remessa) é emenda a posteriori e fica para o usuário.

Uso:  python frente_ocsvm/k2d_diagnostico.py --enqueue V0 V1 V2 V3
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
import k2_cica as K2  # noqa: E402

VARIANTES = {"V0": (True, False), "V1": (False, False), "V2": (True, True), "V3": (False, True)}  # (E2, clip congelado)


def roda(var: str, rm: Path, saida: Path):
    import f1_congelado as F
    e2, congela = VARIANTES[var]
    sens, cat, trips = K2.prepara(rm, saida, e2)
    cong = json.loads(F.CONGELADO.read_text()) if congela else None
    pontos, _, canais, final, op, cls, met = F.roda(str(sens), str(cat), str(trips), K2.FIM_REF, cong)
    cls.to_csv(saida / f"k2d_{var}_episodios.csv", index=False)
    pd.DataFrame({k: v.astype("int8") for k, v in canais.items()}).assign(final=final.astype("int8"), op=op) \
        .to_parquet(saida / f"k2d_{var}_canais.parquet")
    det = cls[cls["classe"] == "deteccao"].groupby("falha_associada")["start"].min()
    r = dict(variante=var, e2=e2, clip_congelado=congela, det=met["falhas_detectadas"], n_trips=met["n_falhas_catalogadas"],
             fp=met["n_episodios_falso_positivo"], inconclusivos=met["n_episodios_inconclusivo"],
             fp_mes=round(float(met["falso_positivo_por_mes"]), 3), deteccao_por_trip={str(k): str(v) for k, v in det.items()})
    r["explica"] = bool(r["det"] == 8 and r["n_trips"] == 8 and 39 <= r["fp"] <= 43)
    (saida / f"k2d_{var}.json").write_text(json.dumps(r, indent=1, ensure_ascii=False))
    print("K2d", json.dumps(r, ensure_ascii=False), flush=True)
    tk = Task.current_task()
    if tk is not None:
        for f in (f"k2d_{var}.json", f"k2d_{var}_episodios.csv", f"k2d_{var}_canais.parquet"):
            tk.upload_artifact(f.split(".")[0], artifact_object=str(saida / f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enqueue", nargs="*")
    ap.add_argument("--variante")
    a = ap.parse_args()
    if a.enqueue and not os.environ.get("CLEARML_TASK_ID"):
        raiz = AQUI.parent
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=raiz, text=True).strip()
        remoto = subprocess.check_output(["git", "ls-remote", "cabiunas", f"refs/heads/{K2.BRANCH}"], cwd=raiz, text=True)
        assert remoto.startswith(commit), f"faça push de {commit[:7]} para cabiunas/{K2.BRANCH} antes"
        for var in a.enqueue:
            t = Task.create(project_name="TesteMLCab", task_name=f"ocsvm | K2d diagnóstico {var}",
                            repo=K2.REPO, branch=K2.BRANCH, commit=commit, script="frente_ocsvm/k2d_diagnostico.py",
                            argparse_args=[("variante", var)], docker=K2.DOCKER, packages=K2.PACOTES)
            Task.enqueue(t, queue_name="default")
            print(var, t.id, flush=True)
        return
    if os.environ.get("CLEARML_TASK_ID"):
        Task.init(project_name="TesteMLCab", task_name=f"ocsvm | K2d diagnóstico {a.variante}")
    from clearml import Dataset
    rm = Path(Dataset.get(dataset_id=K2.DS_REMESSA).get_local_copy())
    roda(a.variante, rm, Path(tempfile.mkdtemp(prefix="k2d_")))


if __name__ == "__main__":
    main()
