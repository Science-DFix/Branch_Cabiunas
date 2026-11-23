# Cenário atual e branches (23/11/2026)

Retrato do projeto nesta data. O `README.md` principal ainda descreve o pipeline CNN-1D antigo. O que está em uso hoje é o detector PCA de 4 sinais do TC-33003A, em `estrutura_pra_prod/Cabiunas/` (ver `scripts/README.md` e `scripts/INTEGRACAO_DASHBOARD.md` lá dentro).

## Onde estamos

- **Modelo:** detector v2, que mede o desvio da operação normal em 4 sinais (temperatura e pressão por PCA, mancal contra os vizinhos, vibração contra o próprio histórico). O alarme exige concordância entre os sinais. Retreino mensal com scikit-learn; a inferência usa só numpy e pandas.
- **Desempenho de referência:** mediana de 8 composições do treino, 6,5 de 8 trips com 0,86 falso alarme por mês. O "8 de 8 com 0,344" é a composição mais favorável e não deve ser citado. A reprodução independente do Diego deu 7 de 8 com 0,81 por mês.
- **Entrega:** o pacote está com a engenharia do SIMPred. O Diego escreveu o motor incremental (`scripts/motor_estado.py`), que dá saída idêntica ao lote: 0 diferenças em 1.708 atualizações, com e sem reinício.
- **Ao vivo:** nada roda ainda. Os dados recebidos vão até 30/04/2026 e falta acesso à API do PI; isso e a integração ao dashboard estão com a engenharia. O último bundle vence em 30/05/2026, então a primeira execução real começa por um retreino com dado novo.
- **Pesquisa:** o EXP 88 (retreino mensal contra degradação lenta) fechou sem absorção significativa na decisão. O retreino corta, porém, 16 a 61 % das horas de alarme e cega o `monitor_drift` em rampas longas. O EXP 89 (tag dominante no alarme) espera aprovação.

## Branches em uso

"Remoto" é o `origin` (SIMPred-Petrobras/cabiunas-models). "+N" são commits locais ainda sem push.

### Entrega

| Branch | Papel | Situação |
|---|---|---|
| `feat/pacote-respostas-engenharia` | **Branch ativa da entrega.** É a consolidada mais o motor do Diego, o estado da saída (plena, aquecendo, degradada, indisponível) e o guia revisado para 60 d. É a referência para conferir os documentos do Diego. | remoto `c48d068`; local `e570964` (+1: docstring da dependência do scikit-learn) |
| `feat/pacote-consolidado` | Pacote combinado com o Diego em 07/10 (`RELATORIO_ESTADO_PACOTE`). Base da branch acima. | remoto `e17bf27`; local `8364998` (+1: `carregar_dados` com texto do PI no pandas 3). Já contida na de cima. |
| `fix/carregar-dados-texto` | Branch de trabalho da mesma correção (`8364998`). | Só local; redundante. |
| `release/v2.1` | Release candidata: a atenção também arma o refratário; notificação por episódio ("onde olhar" e prioridade pela carga). O alarme é idêntico ao v2. | remoto `9f1fe0c`; local `ce42757` (+1). Parte de `e17bf27`, **sem** a correção do `carregar_dados` e sem nada da respostas-engenharia. Não entregue. |
| `feat/v2.1-refratario-especificacao` | Especificação do refratário. | remoto `55e1159`; contida na `release/v2.1`. |

### Pesquisa

| Branch | Papel | Situação |
|---|---|---|
| `exp/v3-formulacao` | Pesquisa principal: harness dos EXP/M e `sombra.py`. Os 3 ledgers da sombra estão congelados no `1f26e34`. **Não editar o pacote aqui** (a sombra recusa) nem trocar a branch deste worktree. | Só local; 151 commits sobre `exp/regua-inicio-e-banda`. |
| `exp/sota` | Frente nova, EXP 13 a 87. Contém `exp/nova-visao` e `exp/modos-de-falha`. | remoto `44c7a97`; local `0d468d2` (+35). |
| `exp/tecnicas-projetos-irmaos` | EXP 88, técnicas trazidas do Constellation e do Transpetro. Sai da `exp/sota`. | Só local (2 commits). |
| `exp/drift-tese` | EXP 70 e 73 (drift). | Só local. |

### Paradas ou históricas

- **Propostas paradas, só locais, fora de qualquer entrega** (out/2026, esperam decisão):
  - `feat/avisos-de-entrada` (`5261290`): avisos para lacunas curtas de dado;
  - `feat/gestao-de-alarme-r1` (`43f987f`): gestão de alarme no contrato do dashboard.
- **Já contidas em outra branch:**
  - na consolidada: `fix/pacote-grade-30s`, `fix/pacote-monitor-drift`, `exp/regua-inicio-e-banda` e `feat/detector-4sinais`;
  - na v3: `exp/reducao-falsos-positivos`;
  - na sota: `exp/nova-visao` e `exp/modos-de-falha`.
- **`main`** (`b2ab30f`, 05/05/2026): pipeline CNN-1D antigo, sem o pacote.
- **Remotas de ago–set/2026** (`AE_*`, `exp14_*`, `exp/v16` a `exp/v19`, `feat/exp*` etc.): histórico da primeira fase. Não usar.

## Fora deste repositório

- **Repositório do Diego:** `Science-DFix/Branch_Cabiunas`, branch `frente-thallys/reproducao`, último commit `7faa671` (J20). O conteúdo entra na respostas-engenharia por cópia, não por merge, porque os commits de lá trazem coautoria.
- **ClearML:** o pacote chega ao Diego pelo Dataset `bed2e62f`, que corresponde ao `e733279`. Os commits de 23/11 (`040c0e8` em diante) estão só no `origin`.
- **PDF do guia:** `INTEGRACAO_DASHBOARD_TC33003A.pdf` sai de `scripts/_pdf/build_pdf.py`. Fica fora do git e é enviado à parte.

## Worktrees locais

Pastas em `~/Documents/projeto-petrobras/`. Cada branch tem o seu worktree; não se troca a branch de um worktree existente.

| Pasta | Branch |
|---|---|
| `Analise-exploratoria-dos-dados/analise_cabiunas/cabv2/cabiunas-models` | `exp/v3-formulacao` |
| `wt-respostas-engenharia` | `feat/pacote-respostas-engenharia` |
| `wt-carregar-dados` | `fix/carregar-dados-texto` |
| `wt-v21` | `release/v2.1` |
| `wt-nova-visao` | `exp/sota` |
| `wt-tecnicas` | `exp/tecnicas-projetos-irmaos` |
| `wt-drift-tese` | `exp/drift-tese` |
| `wt-diego`, `wt-chico` | cópias destacadas de branches antigas de colegas (`a8ac0cb`, `3dd81a6`), só para leitura |

## Pendências

- **Push:** `e570964` na respostas-engenharia; `exp/tecnicas-projetos-irmaos`, que ainda não tem remoto; `exp/sota` (+35). O +1 da consolidada é opcional, porque já está na respostas-engenharia.
- **`release/v2.1`:** decidir se é refeita sobre a respostas-engenharia ou se fica para depois.
- **Retreino** assim que chegar dado novo (o bundle vence em 30/05/2026).
- **Acesso à API do PI e integração ao dashboard:** com a engenharia.
- **EXP 89** e a referência de memória longa no `monitor_drift`: esperam aprovação.
