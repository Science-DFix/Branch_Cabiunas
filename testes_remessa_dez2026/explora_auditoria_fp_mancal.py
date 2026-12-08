import pandas as pd, numpy as np, glob, sys
sys.path.insert(0,"/home/dvar/FRENTE_THALLYS/pacote-respostas-engenharia/testes_remessa_dez2026")
from regua.metricas import episodios_de_serie
FIM=pd.Timestamp("2026-04-30 23:59",tz="UTC"); INI=pd.Timestamp("2025-02-01",tz="UTC")
T=pd.read_csv("/home/dvar/FRENTE_THALLYS/pacote-respostas-engenharia/testes_remessa_dez2026/registro_trips_utc.csv",parse_dates=["evento"]).evento
T=[t for t in T if t<=FIM]
# episódios FP de cada camada (dev)
eps=[]
for nome,arq in (("lento","serie_so_mancal.parquet"),("rapido","serie_so_rapido.parquet")):
    s=pd.read_parquet(arq); al=s["alarme"].astype(bool)
    for a,b in episodios_de_serie(al):
        if not (INI<=a<=FIM): continue
        if any(a<=t and b>=t-pd.Timedelta("48h") for t in T): continue
        eps.append((nome,a,b))
v2=pd.read_parquet("serie_controle_v2.parquet")["alarme"].astype(bool)
# dados 30 s -> 2 min
cols=["954005_624_TI_0305","NGP_A","NPT_A"]
fs=[f for f in sorted(glob.glob("/home/dvar/FRENTE_THALLYS/NOVOS_DADOS/levantamento/interp_30s/*.parquet")) if "2025-01"<=f.split("/")[-1][:7]<="2026-05"]
X=pd.concat([pd.read_parquet(f,columns=cols) for f in fs]).sort_index(); X.index=X.index.tz_localize("UTC"); X=X.resample("2min").median()
X.columns=["ti","ngp","npt"]
r=pd.read_parquet("rapido_n7.parquet")
A=pd.read_csv("/home/dvar/FRENTE_THALLYS/NOVOS_DADOS/Tabela_Alarmes_TC_33003A_2024-2026.csv",sep=";",encoding="latin-1")
A["t"]=(pd.to_datetime(A["Data da Ocorrência"],format="%d/%m/%Y %H:%M:%S.%f")+pd.Timedelta(hours=3)).dt.tz_localize("UTC")
A=A[A["Status"].str.startswith("ACT")]
def ctx(a,b):
    """características num instante a (início) até b (fim do episódio)"""
    pre=X.loc[a-pd.Timedelta("1h"):a]; pos=X.loc[a:a+pd.Timedelta("6h")]
    npt0=pre.npt.median()
    queda=npt0-pos.npt.min() if len(pos) else np.nan
    para=bool((pos.ngp<60).any())
    w=A[(A.t>=a-pd.Timedelta("2h"))&(A.t<=b+pd.Timedelta("6h"))]
    tah=bool(w.Tag.str.contains("6240305").any())
    outros=";".join(sorted(set(w.Tag)-{"NGP_A","NPT_A"}))[:70]
    rr=r.loc[a:b]
    return dict(hs=round(float(rr.hs.dropna().iloc[0]),1) if rr.hs.notna().any() else np.nan,
                acima_max=round(float(rr.acima_ref.max()),1), ti_max=round(float(X.ti.loc[a:b].max()),1),
                npt_antes=round(npt0,1), queda_npt_6h=round(queda,1), sobe_npt_1h=round(float(pre.npt.iloc[-1]-pre.npt.iloc[0]),1) if len(pre) else np.nan,
                parou_6h=para, tah_mancal=tah, v2_junto=bool(v2.loc[a-pd.Timedelta("6h"):b].any()), alarmes=outros)
rows=[dict(camada=n,ini=a,h=round((b-a).total_seconds()/3600,1),**ctx(a,b)) for n,a,b in eps]
E=pd.DataFrame(rows).sort_values("ini")
pd.set_option("display.width",260); pd.set_option("display.max_colwidth",70)
print(E.to_string(index=False))
# linha de base: 400 instantes ao acaso em operação (NGP>60, >2h da partida), fora de janelas de trip, dev
rng=np.random.default_rng(1); on=X.ngp>60
cand=X.index[on & (X.index>=INI)&(X.index<=FIM)]
cand=[c for c in cand[::7] if not any(t-pd.Timedelta("48h")<=c<=t+pd.Timedelta("6h") for t in T)]
amos=rng.choice(len(cand),400,replace=False)
B=pd.DataFrame([ctx(cand[i],cand[i]+pd.Timedelta("1h")) for i in amos])
print("\nlinha de base (400 instantes ao acaso, ligado, sem trip):")
print(" queda NPT>10 em 6h:",(B.queda_npt_6h>10).mean().round(3)," parou em 6h:",B.parou_6h.mean().round(3),
      " TAH mancal:",B.tah_mancal.mean().round(3)," v2 junto:",B.v2_junto.mean().round(3))
print("FPs do mancal:")
print(" queda NPT>10 em 6h:",(E.queda_npt_6h>10).mean().round(3)," parou em 6h:",E.parou_6h.mean().round(3),
      " TAH mancal:",E.tah_mancal.mean().round(3)," v2 junto:",E.v2_junto.mean().round(3))
E.to_csv("auditoria_fp.csv",index=False)
