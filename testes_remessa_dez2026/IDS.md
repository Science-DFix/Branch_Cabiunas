# Registro de IDs: o que cada teste usa

Referência única dos branches, commits, Datasets e tasks dos testes com a remessa de dez/2026. Atualizar a cada task
nova (uma linha por task). ClearML: https://cica.tail4d7f36.ts.net, projeto **TesteMLCab**.

## Código

| O quê | Onde | ID |
|---|---|---|
| Branch de trabalho (nossa cópia, sem ligação com a do Thallys) | Science-DFix/Branch_Cabiunas `pacote-oficial/respostas-engenharia` | https://github.com/Science-DFix/Branch_Cabiunas/tree/pacote-oficial/respostas-engenharia |
| Base da cópia = pacote oficial de 23/11/2026 | último commit da `feat/pacote-respostas-engenharia` do Thallys (SIMPred-Petrobras/cabiunas-models) | `3a67aaa306b23683dc2c1dd077a830339485b123` |
| N1 + conversor + registro UTC | nossa cópia | `f8dfc0d` |
| README dos Datasets | nossa cópia | `bdf38e9` |
| Primeira versão do N1 (não rodada; substituída pela da nossa cópia) | Science-DFix/Branch_Cabiunas `exp/ocsvm-validacao` | `f041173` |

## Datasets em uso

| Dataset | ID completo | Conteúdo |
|---|---|---|
| Remessa dez/2026 | `5d65449716b743fd829f800e09f7d0a1` | 35 parquets mensais 30 s UTC (01/2024–21/11/2026, 85 tags), tabela de alarmes, `registro_trips_utc.csv`, conversor, tabelas de estrutura |

## Datasets guardados, sem uso

| Dataset | ID completo | Por que existe |
|---|---|---|
| Pacote 3a67aaa congelado | `7d36b7810bac4c98be661f00b432bd72` | `git archive 3a67aaa estrutura_pra_prod/Cabiunas` (código e 16 bundles). Criado antes de o N1 rodar direto da branch. Guardado para comparar o original com as nossas mudanças. |
| (apagado) zip bruto da remessa | `19d7e47b056e4343a0484eb007176003` | upload interrompido em 06/12/2026; apagado no mesmo dia |

## Bases antigas (substituídas pela remessa; não usar em teste novo)

Têm 2025–26 em hora local rotulada como UTC, exceto o portal antigo. Ficam só para auditar números já publicados.

| Base | ID completo | Observação |
|---|---|---|
| a97: 30 s dos J1–J20 | `a97ba56ba14840fbb1125c2a82f883c9` | 2024 em UTC; 2025–26 em hora local |
| Grade de 2 min da pesquisa | `8b06a98f8b264820a9ecf2075a188395` | idem |
| CSV de produção de 2 min | `bb85d853f92545beb771d303354302ab` | mediana de 2 min da a97 (J16) |
| Grade + 15 tags do portal antigo | `341cecbd24b24df08cdb2d575c47cbd8` | as 15 tags do portal estão em UTC |
| Pacote entregue à engenharia | `bed2e62f62914fa087af7e0a28c9e296` | corresponde ao `e733279` (19/11), antes do `040c0e8` e do `135039e` |
| Insumos dos J1–J9 | `f5e1b16b56324d6ab242e49bce224d07` | pacote `e17bf27` + nv + CSV de produção |
| Controle v2 (atual, G168, B800) | `86e3990fde354c039ce38aab508f344d` | séries do Thallys usadas nos T3/T3b |

## Tasks

| Teste | Task (ID completo) | Branch e commit | Datasets | Data | Resultado |
|---|---|---|---|---|---|
| N1 funcional: pacote com a remessa | `3221cf5dbfdb49f585fb42d07a40f80d` | `pacote-oficial/respostas-engenharia` @ `f8dfc0d` | remessa `5d654497` | 06/12/2026 | completed. C-NEG, C0, C1, C2 e C3 passam; C5 NÃO MEDIDO (erro do script: procurou o bundle pelo mês servido, mas a pasta leva as datas do baseline). Bundles novos: set e out/2026 código 4 (baseline espalhado por 145 e 161 d), nov/2026 código 0 (02–29/10). Inferência 01/09–21/11: PLENA desde 03/10; 2 episódios: 31/08 02:10–01/09 22:32 (antes de 01/09 pontuado pelo bundle de mar/2026, vencido; força 1.413×) e 17/11 16:24–20/11 21:00 (toda a marcha que terminou em parada sem alarme de causa). RAM: retreino 4,8 GB (histórico inteiro), inferência 3,4 GB (143 d × 85 tags). |
| N1b determinismo do retreino (fecha o C5 da N1) | `915cf8b48fde45c58bde5be96a94fc83` | `pacote-oficial/respostas-engenharia` @ `edea5e7` | remessa `5d654497`; bundles da task N1 | 06/12/2026 | completed. **C5 PASSA**: set, out e nov/2026 com a mesma pasta e os 6 arquivos idênticos (sha256) nas duas execuções, e idênticos aos da N1. Códigos 4, 4 e 0, como na N1. Com isso a N1 fecha como **FUNCIONAL** (C-NEG, C0, C1, C2, C3 e C5). |
| N2 linha de base: v2 em replay causal (alvo EXP 91: 5/8, 14 FP; controle do harness com bundles originais: 6/8, 14 FP) | `6ba2e68ea8274905b3d1113ccbea2894` | `pacote-oficial/respostas-engenharia` @ `6626b0d` | remessa `5d654497` | 06/12/2026 | completed. **REPRODUZ PERTO.** Bundles novos, fev/2025–abr/2026: 5/8 com os mesmos perdidos do EXP 91 (11/04, 29/04, 04/11), FP 15 (EXP 91: 14), 1,31/mês; sem o 26/02: 4/7, FP 17 (EXP 91: 16). Controle com os bundles originais: 6/8, FP 15 (esperado 14). O +1 FP aparece igual nas duas rodadas, então vem do dado ou do fim da série, não do retreino (pendente: a lista de FP do Thallys). Bundles: 2026-06 a 2026-10 com código 4. **Holdout mai–nov/2026: 0/1 (perde 01/09/2026), FP 4, 2,4/mês.** No 01/09, sp passa o nível A às ~18 h e o B às ~21 h; vb aceso no nível B desde 06 h. O voto B (2 canais) fica completo ~1,5 h antes do trip, mas a duração mínima é de 120 min. Os bundles originais, vencidos, 'pegam' o 01/09 com 1.190 h de alarme no holdout: isso não é detecção. |
| N3 anatomia dos trips (todas as tags e os 4 canais, só desenvolvimento) | `3c7cba95022e4d2e9ef316404aa87bcb` | `pacote-oficial/respostas-engenharia` @ `ce1d48c` | remessa `5d654497`; sinais da task N2 | 07/12/2026 | completed. 1.652 janelas normais, 267 (tag, medida). Limiar de família (placebo) = 4 acertos: **nenhum candidato forte** (máximo 3 de 9). 7 exploratórios, todos de vibração por mancal (TV_351X/Y, TV_353Y: nível e pico, acertam 29/04 e 04/11/2025; TV_353Y pico também 26/02) e STD_FLOW_A var (11/04 e 29/04, mas os trips de abr/2025 não são independentes). Sanidade ok: sp pico e vb var no percentil 0,97 em 09/12/2025. No 04/11 os TV individuais ficam em 0,96–0,99, mas o canal vb agregado só em 0,70: o agregado dilui o mancal. |
| N4 vibração lenta: vb' = max(vb, vm), deriva de nível por sonda calibrada em 2024 (pré-registro; critérios D1, D2, H1, H2) | `52a4ae75438d48f09e7a8ca254f72411` | `pacote-oficial/respostas-engenharia` @ `a464fcb` | remessa `5d654497`; sinais e bundles da task N2 | 07/12/2026 | completed. **CAI** (H1 falha: não antecipa o 01/09/2026). Controle sem vm = N2 exato (M-OFICIAL 5/8, FP 15; holdout 0/1, FP 4). Com vm: M-OFICIAL 5/8, FP 17 (1,48/mês), mesmos perdidos (11/04, 29/04, 04/11/2025), nenhum trip ganho; M-7 4/7, FP 19. Holdout: 0/1, FP 4, horas de alarme idênticas ao controle (162 h): o vm não muda nada no holdout. D1 ok, D2 ok, H1 falha, H2 ok. Pelo pré-registro, a hipótese é descartada sem reajuste. _(registrado em 07/12/2026 20:30)_ |
| N5 alarme dedicado do mancal TI_0305 (mc > L por 30 min, L cego em 2024; OU com o v2; D1, D2, D3, H2; H1 só informativo, holdout contaminado) | `c43a14a8e25347b6a37def2afe7568ae` | `pacote-oficial/respostas-engenharia` @ `011e92e` | remessa `5d654497`; sinais e bundles da task N2 | 07/12/2026 | completed. **PROMISSOR (modo sombra)**: D1, D2, D3 e H2 passam. L calibrado em 2024 = 8,5 °C (0,43 ep/mês). Controle = N2 exato. v2 OU mancal: M-OFICIAL **7/8**, FP 20 (1,75/mês; v2: 5/8, 15); só perde o 04/11 (óleo). M-7 6/7, FP 22. Holdout 1/1, FP 4 (H1 contaminado: TI_0305 do 01/09 visto antes). Mancal sozinho: M-OFICIAL 4/8, FP 8 (0,70/mês). Antecedência do episódio que vai até o trip: 08/04 7,0 h; 11/04 4,7 h; 29/04 6,0 h; 01/09 4,6 h. O 09/12 conta pela régua, mas por um episódio que terminou 9,6 h antes (corrida anterior à repartida); o trip em si foi rápido. Os lentos de dev são todos de abr/2025. _(registrado em 07/12/2026 21:40)_ |
| N6 funcional do modo sombra do mancal (`sombra_mancal.py`, regra sombra-mancal/1; C0 pacote intocado, C1 réplica da N5, C2 janelas semanais de 60 d, C3 CLI) | `e1b3f3717f1440079730796c7ee1aac5` | `pacote-oficial/respostas-engenharia` @ `682837e` | remessa `5d654497`; artefatos da task N5 | 07/12/2026 | completed. **FUNCIONAL.** C0 pacote oficial intocado (sha256 = 3a67aaa). C1 réplica exata da N5 (mc dif 0,0, mesmos NaN; alarme 0 de 327.537 pontos diferentes). C2 95 cortes semanais com 60 d de entrada: 0 de 478.800 pontos diferentes da série inteira. C3 CLI código 0 nas duas rodadas, 168 h de série, log sem duplicar. Últimos 7 d da remessa: sem alarme de mancal, mc = −10,8 °C. A sombra está pronta para acompanhar dado novo. _(registrado em 07/12/2026)_ |
| N7 alarme rápido do mancal (sobe > R °C em 10 min E > ref+5 E partida há ≥ 2 h pelo NGP; R cego em 2024; D1, D2, D3, H2) | `7e0c298e19df457e8f7b83f727d9dbcb` | `pacote-oficial/respostas-engenharia` @ `416e42e` | remessa `5d654497`; sinais da N2, série da N5 | 07/12/2026 | completed. **PROMISSOR (segunda camada da sombra)**: D1, D2, D3 e H2 passam. R cego em 2024 = 4,0 °C/10 min (0,43 ep/mês). Controle ok (v2 = N2; lento = N5, 0 pontos dif.). Antecedência real do rápido: 17/03 10 min, 09/12 14,5 min, 08/04 12,5, 11/04 35,5, 29/04 42 (17/01/2024 11,5 e 01/09/2026 6,5: informativos). Rápido sozinho: M-OFICIAL FP 8 (0,70/mês), holdout FP 1. Combinado v2+lento+rápido: M-OFICIAL 7/8, FP 24; holdout 1/1, FP 4. **Achado: só as duas camadas do mancal, SEM o v2: M-OFICIAL 6/8, FP 13 (1,13/mês), 221 h de alarme (v2: 5/8, FP 15, 1.607 h); holdout 1/1, FP 2.** _(registrado em 07/12/2026)_ |

Log da N1: https://cica.tail4d7f36.ts.net/projects/16a532c685e44c6fa6db10c6ee421d08/experiments/3221cf5dbfdb49f585fb42d07a40f80d/output/log

_(registrado em 06/12/2026)_

## Execuções locais (10/12/2026)

| Teste | Onde | Commit | Insumos | Resultado |
|---|---|---|---|---|
| Séries da v2.2 (EXP 113 do Thallys refeito, sem mudança no código; só a linha `DADOS` dos EXP 91 e 95 aponta para uma cópia local, porque não entram no sha) | local, 18 min, 2,8 GB | `297f9b0` (`exporta_series_v22.py`) | Dataset `EXP124 insumos` (task `a4b4f1bfc24e4e96ad69f9531bc4aea5`, 752 MB) | **Reproduz**: as 16 composições têm mede_110 = `res113_final` (det 6,75; 1,185 aviso falso/mês). Séries em `~/FRENTE_THALLYS/series_v22/`. |
| N8: v2.2 OU camadas do mancal, na régua do Thallys (mede_110), 16 composições | local, 9 min | `297f9b0` (`n8_v22_mais_mancal.py`) | séries da v2.2 acima; N7 `7e0c298e` (`serie_so_rapido`); N5 `c43a14a8` (`serie_so_mancal`) | **R PASSA** (v2.2 OU rápido): 7/7 nas 16 composições (v2.2: 6,75; o 09/12 passa de 12 para 16 de 16), custo extra +0,203 aviso falso/mês (teto 0,6); C_V22, C1, C2 e H_R ok. Nas 4 composições em que a v2.2 perde o 09/12, o rápido avisa com ~14 min: conta como detecção, não como banda (banda 4,0 = v2.2). LR (v2.2 OU lento OU rápido): 7/7, +0,311/mês. L (v2.2 OU lento): 7/7, +0,23/mês, mas o 09/12 vem de um episódio da corrida anterior (fraco, ver N5). Variante com o 18/03/2025 como alvo: a v2.2 já pega o 18/03 nas 16 (det 7,75 → R 8,0). Ressalva: a regra do rápido foi explorada no desenvolvimento, que inclui o 09/12; só R foi calibrado cego em 2024. _(registrado em 10/12/2026)_ |
| N8 no Cica (EXP 113 refeito no worker + N8; `n8_cica.py`) | Cica, task `af6e4f324583409ea365b6ea1c07d2ae` | `9d5f474` | Dataset `a4b4f1bfc24e4e96ad69f9531bc4aea5` (EXP124 insumos); N7 `7e0c298e`; N5 `c43a14a8` | completed. **Idêntico à execução local** (n8_resultado.json igual em todos os campos): v2.2 conferida (res113_final nas 16); **R PASSA**, 7/7 nas 16 composições, +0,203 aviso falso/mês; LR cabe no custo (+0,311). Artefatos: n8_resultado, confere_res113, series_v22 (zip). _(registrado em 10/12/2026)_ |
| N10 funcional da sombra com as duas camadas (sombra-mancal/2: lenta da N5 OU rápida da N7) | Cica, task `5db70832c8904da79aa6fa974e1e2dfc` | `1b24327` | remessa `5d654497`; N5 `c43a14a8`; N7 `7e0c298e` | completed. **FUNCIONAL** (C0–C5). C0 pacote oficial intocado; C1 réplica exata (lenta = N5: 327.537 pontos, 0 dif; rápida = N7: 760.045 pontos, 0 dif, sobe10/acima_ref/hs dif 0); C2 95 janelas semanais de 60 d, 0 de 478.800 pontos diferentes nas duas camadas; C3 CLI ok, 168 h, log com camada sem duplicar; C4 CSV sem NGP_A: só a lenta, aviso de rápida indisponível; C5 log da /1 aceito. Últimos 7 d da remessa: sem alarme. A sombra das duas camadas está pronta para o dado novo (pós 21/11/2026). _(registrado em 10/12/2026)_ |
| N11 camada rápida com RUNNING_A no lugar de NGP_A (candidata a sombra-mancal/3) | local | pré-registro `9184579` (+2 correções de execução: leitura de 4 colunas; fuso UTC na grade) | remessa local `interp_30s`; N7 `7e0c298e` | **EQUIVALENTE**. C0 controle = N7 em 760.045 instantes; C1 0 pontos diferentes; C2 23 episódios = 23, todos casados; C3 mesmos trips, mesma antecedência, 8 avisos sem trip nos dois. Aplicado: `sombra_mancal.py` passa a `sombra-mancal/3` (RUNNING_A > 0,5), roda com o CSV oficial de 38 tags (camada rápida disponível; conferido) e o alarme rápido segue idêntico ao da N7. Resultado em `n11_resultado.json`. _(registrado em 10/12/2026)_ |
| N11 no Cica | Cica, task `0a3bfd81ece94773abd2e36acc2f03c9` | `c82a051` | remessa `5d654497`; N7 `7e0c298e` | completed. **EQUIVALENTE**, idêntico ao local: C0 0/760.045; C1 0 pontos diferentes; C2 23 = 23 episódios; C3 mesmos trips e antecedências, 8 = 8 avisos sem trip. Artefato `n11_resultado`. _(registrado em 11/12/2026)_ |
