"""Converte os xlsx interpolados da remessa dez/2026 em parquet mensal e levanta a estrutura de cada mês."""
import json, re, sys, zipfile, collections
from pathlib import Path
import numpy as np, pandas as pd
from python_calamine import CalamineWorkbook

ZIP, OUT, TMP = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
(OUT / "interp_30s").mkdir(parents=True, exist_ok=True); TMP.mkdir(parents=True, exist_ok=True)
nome = lambda c: re.sub(r"^bapiha02-", "", str(c))
resumo, textos = [], []
with zipfile.ZipFile(ZIP) as z:
    arqs = sorted((n for n in z.namelist() if n.endswith(".xlsx")), key=lambda n: (n.split("/")[-2], n.split("/")[-1][:2]))
    for n in arqs:
        ano, mes = n.split("/")[-2], n.split("/")[-1][:2]
        z.extract(n, TMP); p = TMP / n
        wb = CalamineWorkbook.from_path(str(p))
        rows = wb.get_sheet_by_name(wb.sheet_names[0]).to_python()
        cab = [nome(c) for c in rows[0]]; corpo = rows[1:]; del rows
        idx = pd.DatetimeIndex([r[0] for r in corpo])
        dados, tipos = {}, collections.Counter()
        for j, c in enumerate(cab[1:], start=1):
            col = np.full(len(corpo), np.nan, dtype="float32")
            for i, r in enumerate(corpo):
                v = r[j]
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    col[i] = v
                elif v == "" or v is None:
                    tipos[(c, "vazio")] += 1
                else:
                    m = re.search(r'"Name":"([^"]+)"', str(v))
                    tipos[(c, m.group(1) if m else "outro:" + str(v)[:30])] += 1
            dados[c] = col
        del corpo
        df = pd.DataFrame(dados, index=idx); df.index.name = "data_datetime_utc"
        df.to_parquet(OUT / "interp_30s" / f"{ano}-{mes}.parquet")
        passo = df.index.to_series().diff().dropna()
        resumo.append(dict(mes=f"{ano}-{mes}", linhas=len(df), colunas=df.shape[1], ini=str(df.index[0]), fim=str(df.index[-1]),
                           passos_30s=int((passo == pd.Timedelta("30s")).sum()), passos_outros=int((passo != pd.Timedelta("30s")).sum()),
                           duplicados=int(df.index.duplicated().sum()), linhas_todas_nan=int(df.isna().all(axis=1).sum()),
                           celulas_texto=int(sum(v for (c, t), v in tipos.items() if t != "vazio")),
                           celulas_vazias=int(sum(v for (c, t), v in tipos.items() if t == "vazio")),
                           cabecalho=cab[0]))
        textos += [dict(mes=f"{ano}-{mes}", tag=c, estado=t, n=v) for (c, t), v in tipos.items()]
        p.unlink(); print("ok", n, len(df), flush=True)
        pd.DataFrame(resumo).to_csv(OUT / "estrutura_por_mes.csv", index=False)
        pd.DataFrame(textos).to_csv(OUT / "estados_texto_por_mes_tag.csv", index=False)
        (OUT / "colunas.json").write_text(json.dumps(cab, indent=0))
print("FIM", flush=True)
