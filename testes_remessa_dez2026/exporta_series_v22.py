#!/usr/bin/env python3
"""Exporta as séries da v2.2 (alarme de alta prioridade = braço CD do EXP 113 do Thallys, e a vigilância) nas 16
composições e nas três grades da régua dele (r = fev/2025-abr/2026, 24 = 2024, 26 = 2026), rodando o código dele sem
mudança, do mesmo jeito que o EXP 124 as obtém (M113.main(); BUILD["AL"/"VG"][("CD", c)]).

Conferência: as métricas do CD (mede_110) em cada composição têm de ser IGUAIS às do res113_final.json.

Uso (local; a pasta é a cópia do Dataset "EXP124 insumos", com data_local/ montado):
  EXP98_GRADE85=<pasta>/insumos/grade2min_85tags.parquet python exporta_series_v22.py <pasta> <saida>
"""
import importlib.util
import json
import os
import sys
from pathlib import Path

PASTA, SAIDA = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
os.environ["EXP113_TESTE"] = "0"
os.environ.setdefault("EXP113_PROCS", "2")
sys.path.insert(0, str(PASTA / "experiments"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

s = importlib.util.spec_from_file_location("e113", PASTA / "experiments" / "113_prioridade_pela_carga_no_evt40f.py")
M113 = importlib.util.module_from_spec(s)
sys.modules["e113"] = M113
s.loader.exec_module(M113)
assert M113.main() in (0, None)
B = M113.BUILD
GRADES = M113.GRADES
SAIDA.mkdir(parents=True, exist_ok=True)

ref = json.loads((PASTA / "insumos" / "res113_final.json").read_text())
M110 = M113.M["M110"]
confere = {}
for c in M113.COMPS:
    al, vg = B["AL"][("CD", c)], B["VG"][("CD", c)]
    m = M110.mede_110(*al, *vg)
    dif = {f: (m[f], ref["composicoes"][c]["CD"][f]) for f in M113.CAMPOS_J
           if not M113.igual(m[f], ref["composicoes"][c]["CD"][f])}
    confere[c] = dif
    for i, g in enumerate(GRADES):
        pd.DataFrame({"alarme_alta": np.asarray(al[i], bool), "vigiado": np.asarray(vg[i], bool)},
                     index=pd.DatetimeIndex(B["IDX"][g], name="ts")).to_parquet(SAIDA / f"v22_CD_{c}_{g}.parquet")
ok = not any(confere.values())
(SAIDA / "confere_res113.json").write_text(json.dumps(dict(ok=ok, dif={c: {f: str(v) for f, v in d.items()}
                                                                      for c, d in confere.items() if d}), indent=1))
print("CONFERE COM O res113_final:", ok, "| composições:", len(M113.COMPS), "| saída:", SAIDA, flush=True)
