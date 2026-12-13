#!/usr/bin/env python3
"""K2 -- o F1 (pipeline OCSVM de produção CONGELADA) no dado novo da remessa dez/2026 (21/04 a 21/11/2026). Cica.

PRÉ-REGISTRO (13/12/2026, commitado antes de converter ou rodar qualquer dado novo)
O F1 (`f1_congelado.py`, pré-registro 3d10b16, 19/10/2026) já fixou as hipóteses P1, P2, S1, S2 e S3 para o dado
  depois de 20/04/2026. Elas ficam INALTERADAS. O K2 só acrescenta a conversão da remessa, os controles dela e a medida
  na régua do Thallys (trecho 26), para comparar com a v2.2 no mesmo dado.
JÁ VISTO, DECLARADO: a remessa só pela EDA, pelo levantamento de tags e pelas séries da v2.2 e da sombra do mancal
  (N1-N14); o trip de 01/09/2026 e o seu TI_0305. Nenhuma saída da OCSVM no período novo foi calculada.

CONVERSÃO (fixada antes)
  Sensores: os parquets `interp_30s/` da remessa (UTC) -> hora local (UTC - 3 h) -> o formato de
    `sensores_full_2024_2026_30s.csv` (mesmas colunas; nomes com prefixo `954005_624_` sem o prefixo, se for o caso).
  Catálogo do canal 4: `Tabela_Alarmes_TC_33003A_2024-2026.csv` (diário, hora local) -> o formato de
    `alarmes_selecionados_turbina_a.csv` (Tag Alarme, Data da Ocorrência, Status), só as 5 tags do canal 4.
  Trips: o registro da remessa (`registro_trips_utc.csv`) - 3 h, como FALHA_CURADA. No período novo: 01/09/2026 só.
CONTROLES (bloqueantes, no período de referência 01/07/2024-20/04/2026)
  K2a canal 4: o canal reconstruído do diário = o do catálogo original em >= 99 % dos instantes, e igual nas 48 h
      antes de cada um dos 8 trips. Se falhar, o canal 4 do período novo não é comparável e o K2 é INVÁLIDO.
  K2b sensores: `f1_congelado.py confere` com os sensores convertidos da remessa dá 8/8 e FP entre 39 e 43 (o
      original: 41). Se falhar, a conversão não serve.
HIPÓTESES: P1, P2, S1, S2 e S3 exatamente como no docstring do F1 (P2: FP/mês <= 4,3 no período novo, com IC de
  Poisson de 95 %; P1 só relatado, porque há 1 trip novo).
NA RÉGUA DO THALLYS (trecho 26, 01/05-21/11/2026, como no K1): avisos falsos/730 h vigiadas e o 01/09/2026 (det, lead),
  da OC congelada contra a v2.2 da pesquisa (res113) e a do pacote (EXP 117, `serie_lote.parquet`, com o vigiado dele).
  Critério: OC "comparável" se avfm26_OC <= 1,5 x avfm26 da v2.2 da pesquisa; senão "mais cara". Só relatado o det do
  01/09 (n = 1).
EXPECTATIVAS: K2a ~80 % (o diário pode ter mais ou menos linhas que o catálogo antigo). K2b ~75 %. P2 passa ~40 %: as
  duas manutenções longas de 2026 (53 d e 59 d) mudam o regime, e a OCSVM não retreina. 01/09 detectado ~70 % (rampa de
  mancal, o canal 4 costuma estar aceso). Na régua do Thallys, OC "mais cara" ~65 %.
EXECUÇÃO: Cica (o F1 usa ~7 GB e ~27 min; não cabe aqui). Exige a branch no GitHub: o push fica para o usuário confirmar.
IMPLEMENTAÇÃO: a seguir, sem mudar nada deste docstring; conversor e avaliação commitados antes de abrir a saída.
"""
