# Testes com a remessa de dados de dez/2026

Esta pasta é nossa (Science-DFix/Branch_Cabiunas, branch `pacote-oficial/respostas-engenharia`). A branch é uma cópia
da `feat/pacote-respostas-engenharia` do Thallys (base `3a67aaa`), sem ligação com o repositório original: o que
mudarmos aqui não chega à branch dele.

## Datasets no ClearML (projeto TesteMLCab)

| Dataset | Nome | Conteúdo | Uso |
|---|---|---|---|
| `5d65449716b743fd829f800e09f7d0a1` | remessa_dez2026 interpolado 30s parquet UTC + alarmes + registro UTC | `interp_30s/AAAA-MM.parquet` (35 meses, 01/2024 a 21/11/2026, 85 tags, float32, índice UTC, prefixo `bapiha02-` retirado, texto do PI virou NaN); `Tabela_Alarmes_TC_33003A_2024-2026.csv` (hora local, latin-1, `;`); `registro_trips_utc.csv`; `estrutura_por_mes.csv`; `estados_texto_por_mes_tag.csv`; `colunas.json`; `converte_remessa_dez2026.py` | entrada do N1 e dos próximos testes |
| `7d36b7810bac4c98be661f00b432bd72` | pacote Cabiunas 3a67aaa (feat/pacote-respostas-engenharia) | `Cabiunas/` = `git archive 3a67aaa estrutura_pra_prod/Cabiunas` (código e os 16 bundles, sem alteração) | **sem uso no momento.** Foi criado antes de o N1 passar a rodar direto desta branch. Fica como foto congelada do pacote oficial de 23/11. Pode servir para comparar o pacote original com as nossas modificações, ou para rodar o pacote sem depender do git. |

O rascunho `19d7e47b` (zip bruto, upload interrompido em 06/12/2026) foi apagado.

## Arquivos

- `converte_remessa_dez2026.py`: xlsx do portal → parquet mensal (o mesmo que está no Dataset).
- `registro_trips_utc.csv`: registro de trips em UTC. As datas de 2025–26 são as do registro antigo + 3 h; o
  16/01/2024 09:10, que era uma parada sem alarme, virou o trip de 17/01/2024 10:57:30; entra o trip novo de
  01/09/2026. O 29/04/2025 (extinção de chama) e o 26/02/2026 (elétrico) continuam, como no registro antigo; a
  decisão de tirá-los do alvo está pendente.
- `n1_funcional_remessa.py`: N1, o teste funcional do pacote desta branch com a remessa, com o pré-registro no
  topo. Task `3221cf5d` (06/12/2026).

Todos os IDs (branches, commits, Datasets e tasks) ficam em [IDS.md](IDS.md).

A análise que levou a estes arquivos (relógio, integridade, registro de trips) está no relatório
`NOVOS_DADOS/relatorio_exploracao/relatorio_exploracao_remessa_dez2026.pdf`, fora do git.

_(registrado em 06/12/2026)_
