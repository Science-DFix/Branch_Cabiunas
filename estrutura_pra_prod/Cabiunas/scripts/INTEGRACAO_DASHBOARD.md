# TC-33003A — integração com o dashboard

Turbocompressor TC-33003A, UTGCA Cabiúnas. Detector físico de 4 sinais, gatilho
de dois níveis (v2). Este documento é o inventário para a integração: o que já
está pronto, o contrato entre o detector e a tela, como a integração deve ser
feita, e o que ainda falta.

**Princípio que guia o pacote:** nada de código fechado. O modelo é JSON legível;
a aritmética está escrita à vista; a inferência não depende de sklearn nem de
nenhuma biblioteca nossa.

---

## 1. O que existe

| Item | Onde | Status |
|---|---|---|
| Módulo de inferência | `scripts/cabiunas_inference.py` | pronto — autocontido, só numpy + pandas |
| Script de exemplo (4 passos) | `scripts/tc33003a_exemplo.py` | pronto — segue o padrão SIMPred |
| Retreino mensal | `scripts/constroi_bundle.py` | pronto — determinístico, ~1,5 s |
| Migração pickle → JSON | `scripts/migra_bundle_json.py` | pronto — executado nos 16 bundles |
| Bundles | `modelos/model_*_PCA4SINAIS/` | 16 bundles, 716 KB, **100 % JSON** |
| Dados | `dados/2025_2026/data_2025-01-01_2026-04-30_raw.csv` | 349.200 linhas, 484 d, 134,7 MB |
| Registro de trips | `registro_trips.csv` | 9 eventos |
| Catálogo de tags | `metadata.csv` | pronto |
| Contrato do dashboard | `contrato_dashboard()` + `--json` | **novo** |
| Diagnóstico da entrada | `diagnostico_entrada()` | **novo** |
| Estado da saída | `estado_saida()`, campo `estado_saida` do JSON | **novo** — plena / aquecendo / degradada / indisponível |
| Motor com estado | `scripts/motor_estado.py` | **novo** — da equipe de modelos (J15); mesmo resultado que o lote de 60 d |
| Teste de equivalência | `scripts/teste_equivalencia.py` | **novo** — motor × lote, roda sozinho |

### O modelo não tem código fechado

O bundle guardava `RobustScaler` e `PCA` em pickle. Mesmo sendo sklearn puro —
já melhor que a v1 da Transpetro, cujos pickles referenciavam classes internas —
pickle continua fechado: não se lê num diff, não se audita, exige a versão certa
do sklearn e **executa código ao carregar**. O dashboard roda em outro time.

O que os pickles guardavam são quatro vetores por família, e a aritmética inteira
é esta, publicada em `<família>_transformacao.json`:

```
Xs  = (X - center) / scale               RobustScaler.transform
Z   = Xs @ components.T - mean_proj      PCA.transform
rec = Z @ components + mean              PCA.inverse_transform
```

São 56 números na temperatura e 84 na pressão. Qualquer linguagem lê.

> **A ordem importa.** O sklearn centraliza *depois* de projetar
> (`decomposition/_base.py::_transform`: *"Apply the centering after the
> projection"*). Escrever `(Xs - mean) @ components.T` é algebricamente igual e
> difere em **5,7e-14**. Por isso o bundle publica `mean_proj = mean @ components.T`
> já calculado: bate bit a bit e dá menos conta para o consumidor fazer.

Conferido: os 32 JSON reproduzem os 16 pares de pickle bit a bit, e a saída do
detector nos 43.921 instantes é idêntica nas 10 colunas.

Os `.pkl` continuam na pasta por precaução. Para removê-los depois do aceite:

```bash
python3 migra_bundle_json.py --remover-pkl
```

### Dependências da inferência

```
numpy · pandas
```

Só isso. `scikit-learn` some do caminho de inferência (é usado apenas no
retreino, para *ajustar* o PCA). Não há torch — o detector não usa rede neural.
O motor com estado usa também o `pyarrow`, para gravar e reler o estado em parquet.

---

## 2. O contrato

### Entrada

CSV com a 1ª coluna de timestamp UTC e as tags nas demais:
`dados/<ano_ini>_<ano_fim>/data_<ini>_<fim>_raw.csv`. A entrada preferida é o
**export de 30 s do PI**. A grade de 2 min sai do próprio pacote, pela mediana de
cada janela, igual à do treino (`preparar_grade`). Uma grade de 2 min já pronta
também é aceita, mas o pacote não tem como saber se ela foi montada pela mediana.
O texto que o PI grava no lugar do valor ("Comm Fail", "Out of Serv") vira NaN já
na leitura.

**37 tags obrigatórias:** 14 de temperatura (`T5_AVG_A` entre elas), 12 de pressão,
10 de vibração e `RUNNING_A`. O mancal e a máscara reusam tags dessas famílias. Uma
tag ausente, como coluna ou sem dado, degrada o canal dela (ver §3).

**Para reportar N dias, alimente N + 30.** Os primeiros 30 dias de qualquer
entrada são aquecimento da referência rolante de 400 h. A conta exata é de posições
estáveis, não de dias, e quem a faz é o campo `estado_saida` (§3). Medido:

| dia desde o início da entrada | `vb` difere em |
|---|---|
| 0–21 | 100,0 % |
| 21–30 | 44,9 % |
| 30+ | 0,0 % |

`corte_valido()` recua o corte sozinho e avisa, em vez de devolver número errado
em silêncio.

### Saída

Duas peças, geradas na mesma execução:

```bash
python3 tc33003a_exemplo.py --dias 7 --json estado.json
```

**`tc33003a_inferencia.csv`** — a série, um instante por linha:

| coluna | significado |
|---|---|
| `t`, `p`, `sp`, `vb` | os 4 canais (z robusto acumulado por CUSUM) |
| `a_t`…`a_vb`, `b_t`…`b_vb` | qual canal acendeu, por nível |
| `canais_nivel_a/b` | a contagem |
| `forca` | quantas vezes o limiar específico |
| `vigiado` | o detector estava enxergando |
| `is_anomaly`, `severity` | `normal` / `atencao` / `alarme` |

**`estado.json`** — o que a tela precisa sem reimplementar o detector: limiares
(para desenhar a linha junto da curva), observabilidade, validade do bundle,
estado atual e episódios com os canais que participaram.

```json
{
  "schema": "simpred.cabiunas.tc33003a/1",
  "bundle":   { "vence_em": "...", "dias_restantes": 29, "vencido": false },
  "estado_saida": { "estado": "plena", "posicoes_base_vb": 263547,
                    "posicoes_base_vb_24h_antes": 263547, "dias_de_dado": 485.0,
                    "plena_desde": "2025-03-01T23:58:00Z" },
  "observabilidade": {
      "fracao_vigiada": 0.5912,
      "criterio": "RUNNING_A > 0.5 e T5_AVG_A > 300 °C",
      "entrada": { "veredito": "ok", "tags_mortas": [] }
  },
  "estado_atual": { "severity": "normal", "vigiado": false, "canais_nivel_a_acesos": [] },
  "episodios": [
      { "inicio": "...", "horas": 52.4, "forca_max": 2.87, "canais": ["t","p","sp","vb"] }
  ]
}
```

`--json-series` inclui a série inteira; para janelas longas prefira o CSV.

### O lote não guarda estado; o motor guarda, e dá o mesmo resultado

O `tc33003a_exemplo.py` recalcula tudo a partir da janela, inclusive o refratário e
o CUSUM. Não há banco, checkpoint nem ordem obrigatória entre execuções: duas
execuções com a mesma entrada dão a mesma saída. O preço é reprocessar 60 dias
toda vez, o que custa **0,41 s** só de detector.

O `motor_estado.py` faz a mesma conta de forma incremental. A cada atualização,
lê só 3 dias de bruto. Por equipamento, guarda três coisas, em ~3 a 4,3 MB de parquet
(varia com o período):
- o buffer de amostras estáveis do vb;
- 45 dias dos sinais já calculados;
- o instante do último ponto.

O `teste_equivalencia.py` compara o motor com o lote. Em 1.708 atualizações
(mar/2025 a abr/2026), deu **0 linhas diferentes** em t, p, sp, vb, máscara e
alarme, com e sem reinício a cada atualização: t e p na ordem de 1e-14, sp e vb
exatos. A §4 diz quando usar cada um.

---

## 3. O que a tela **tem** de mostrar

Três campos que não são enfeite. Um painel de preditiva que os omite mente por
omissão, e esse é o erro mais caro que um painel comete.

**1. `observabilidade.fracao_vigiada`.** O detector só enxerga a máquina de pé e
em regime. Na janela de março–abril/2026 ela ficou **59 % do tempo** vigiada.
Mostrar "normal" sem dizer que o detector está cego nos outros 41 % é afirmar
saúde onde houve ausência de medição.

**2. `observabilidade.entrada.veredito`.** Perder tag não levanta erro. Medido
nos 484 dias, apagando uma tag por vez:

| tag removida | canal | episódios | efeito |
|---|---|---|---|
| 1 de 14 termorresistências | `t` | 20 → **22** | canal morto 100 % do tempo |
| 1 de 12 tomadas de pressão | `p` | 20 → **15** | **5 episódios perdidos** |
| 1 de 10 sondas de vibração | `vb` | 20 → 20 | tolera (indisponível em 3,8 %) |
| `RUNNING_A` | máscara | 20 → **0** | **cego, reportando "normal" para sempre** |

A vibração aguenta porque `vb` é o *máximo* entre sondas; temperatura e pressão
não aguentam porque são reconstrução conjunta — `_recon_pca` exige todas as
colunas da família no instante.

`diagnostico_entrada()` classifica em `ok` / `degradado` / `cego`. **`cego` para
a execução com código de saída 3**, para o agendador detectar.

**3. `bundle.dias_restantes`.** O bundle vale 62 dias após o fim do baseline.
Vencido, o script recusa rodar — de propósito. Congelar o modelo custa duas
detecções e **quinze vezes** as horas de alarme falso:

| cadência | detecção | h/mês de FP |
|---|---|---|
| mensal | 8/8 | 7,15 |
| trimestral | 7/8 | 4,48 |
| congelado | 6/8 | **108,19** |

O dashboard deve alertar a partir de ~15 dias restantes.

---

### 4º campo: `observabilidade.drift_dados`

Diz se a referência de "normal" do modelo em vigor ainda representa os sensores.
**Não muda nenhum alarme**; avisa a equipe.

| veredito | significa | o que fazer |
|---|---|---|
| `ok` | o baseline representa os sensores | nada |
| `atencao` | uma tag passou de 10σ na última semana | acompanhar; pode ser a própria máquina |
| `degrau_persistente` | uma tag está acima de 10σ há duas semanas, no mesmo sentido | confirmar com operação e instrumentação: troca, rezero, regime novo **ou a própria máquina** |
| `sensor_travado` | o espalhamento de uma tag está abaixo de 10 % do próprio normal há 3 semanas | confirmar com a instrumentação: instrumento isolado, travado ou em falha — o que ele mede não está sendo vigiado |
| `sem_dado` | menos de 1 dia vigiado na última semana | nada |

Por que existe: a máquina volta de cada manutenção com um "normal" novo em muitos
sensores de uma vez, e o retreino mensal leva até um mês para absorver. Em nov/2025
o diferencial do filtro de gás de selagem foi de +0,245 para −0,400 kgf/cm² depois
da manutenção, e o canal `p` ficou aceso 96 % do mês. O monitor teria dado
`degrau_persistente` em 26/11. O campo traz também a data da última manutenção
(modo manutenção ligado ≥ 24 h, lido da tag `HSX_6240001A`).

Calibrado em 62 semanas de 2025–2026: 10σ numa semana só acontece em 11 % delas.
A persistência **não** separa instrumento de máquina: a excursão do mancal de
out/2025 durou duas semanas e dá `degrau_persistente`. O `sensor_travado` dispara
em 6 de 59 semanas, só em dois sensores e só depois da manutenção de nov/2025 — o
diferencial do filtro de gás de selagem e o gás do motor de partida, que pararam de
variar e ficaram assim.

O teste de Kolmogorov–Smirnov foi avaliado para este monitor e ficou de fora: o
p-valor dá < 0,05 em 99,9 % das semanas (a série é autocorrelacionada) e o D satura
em 1 nas mudanças que importam, sem acrescentar alerta que as duas regras não deem.

### 5º campo: `estado_saida`

Diz se a saída é o detector validado. Vale o primeiro estado da lista que se aplica:

| estado | quando | a tela mostra |
|---|---|---|
| `indisponivel` | bundle vencido (código 2), entrada cega (código 3), ou a base do vb com menos de **3.720** posições estáveis | detector indisponível, nunca "normal" |
| `degradada` | família de sensores incompleta (`observabilidade.entrada.veredito` = `degradado`) | o resultado, marcado como degradado |
| `aquecendo` | a base do vb entre 3.720 e **12.720** posições estáveis; ou cheia há menos de **24 h**; ou menos de **60 d** de dado desde o início | o resultado, marcado como aquecimento; não tratar como pleno |
| `plena` | a base do vb cheia há 24 h **e** 60 d de dado desde o início | o resultado validado |

Por que a vibração define o estado:
- **Sem o vb**, o detector acha 2 dos 8 trips, contra 7 (J11), e a saída parece normal.
- **Com a base truncada**, acha 8 de 8, mas com 15 a 19 falsos positivos, contra 9
  (J12).

O pacote continua votando nos dois casos. O estado é o que impede a tela de
apresentar isso como validado.

Por que a base cheia não basta (J18 a J20: 30 instalações de 100 d, motor contra o
lote de 60 d):
- **24 h depois da base cheia.** O vb entra no detector por um EWMA de 30 min de
  meia-vida, que leva para dentro da plena a diferença dos blocos com base truncada.
  Com a plena na base cheia, 8 das 30 instalações tinham o vb diferente nas ~12 h
  seguintes, com o alarme igual. Com 24 h, nenhuma. Somadas aos 60 d abaixo, as 24 h
  não mudaram nada nas 30 (aos 60 d a base já está cheia há muito mais tempo): ficam
  como salvaguarda.
- **60 d de dado desde o início.** A cadeia da decisão (refratário, episódios)
  montada sobre pouco dado demora a se alinhar à do lote. Instalada em 01/01/2026 com
  30 d de carga, a saída teve o alarme diferente de 02/01 a 23/01, com os sinais
  iguais. Exigindo os 60 d da janela do lote, nenhuma das 30 diverge em plena, nem
  nos sinais nem no alarme (J20).

No lote, o início é o primeiro instante da entrada. No motor, é o primeiro instante da
carga da instalação: guarde-o, porque o motor não guarda.

**A conta é de posições estáveis, não de dias.** A base do vb tem 12.000 posições
estáveis, mais 720 de guarda, antes do bloco de 6 h. Com menos de 3.000 + 720, as
sondas não opinam.

Quantos dias isso leva depende de quanto a máquina operou. Na régua (fev/2025 a
abr/2026), 60 dias sempre bastaram. Depois da parada de jun a ago/2024, nem 90
dias bastavam (ver §4). `estado_saida.posicoes_base_vb` traz a contagem,
`posicoes_base_vb_24h_antes` a de 24 h antes e `dias_de_dado` o tempo desde o início.
`estado_saida.plena_desde` traz o primeiro instante da entrada em que a saída é plena.
Antes dele, a saída do lote é aquecimento.

## 4. Como a integração deve ser feita

Recomendação, não contrato — o desenho que eu defenderia numa revisão de projeto,
com o motivo de cada escolha.

### Lote de 60 dias ou motor com estado: o mesmo resultado

Os dois caminhos dão o mesmo alarme (ver "O lote não guarda estado; o motor
guarda", na §2). O que muda é quanto cada execução lê. Isso decide se ela cabe no
limite de **1 milhão de células** do worker (`FEATURE_HISTORY_MAX_CELLS`), contado
na grade de 2 min × 37 tags:

| | Lote de 60 dias | Motor com estado |
|---|---|---|
| lê por execução | 60 d de bruto: 43.200 linhas, **1,6 M células** | 3 d de bruto mais o estado: **~409 mil células** |
| cabe em 1 M células | não (nenhum lote de 45 d ou mais cabe: 45 d = 1,2 M) | sim |
| instalação e recuperação | — | carga de 60 d em 2 blocos de 30 d, **≤ 879 mil células** cada (J9) |
| reinício | recalcula a janela | relê o estado (~3 a 4,3 MB) |
| detector por execução | 0,41 s | 0,21 s por atualização |

Se o worker ler o export de 30 s direto, as células quadruplicam e os blocos
encolhem para ~8 dias. Esse caso não foi medido.

O lote é o caminho mais simples, e é reproduzível e auditável por construção. O
motor é o caminho que cabe no limite de 1 M. Um serviço com estado introduz a
única classe de bug que o lote não tem: a tela mostrar algo diferente do que o
modelo calcularia rodando de novo. Por isso, só use o motor junto com o teste de
equivalência:
- **A cada versão nova do pacote, rode o `teste_equivalencia.py`.** O motor usa
  as funções do pacote sem alterá-las, mas troca a `_z_vibracao`, que é uma função
  interna, enquanto roda.
- **Quando algo do passado mudar, refaça a partir do ponto afetado**
  (`passo(..., desde=...)`). Medido pela equipe de modelos (J34, J6 a J9):

| evento | o que fazer |
|---|---|
| reinício | reler o estado |
| buraco ou dado atrasado | refazer desde o início do trecho |
| correção até 17 d atrás | refazer pelo estado (~0,6 s) |
| correção mais antiga | foto diária do estado e refazer em blocos de 30 d |
| trip registrado tarde | refazer desde o trip − 7 d |
| bundle novo ou atrasado | refazer desde o dia 1 do mês |

Ignorar esses eventos muda o resultado: um trip registrado tarde e ignorado leva a
11 FP, contra 9 (J34). Um bundle atrasado 7 d e ignorado perde um trip (J6).

O que já foi emitido não se reescreve na tela. Quem chama o motor guarda o que
emitiu num registro que só acrescenta (ver "O que já foi mostrado não se reescreve").

Tempo só do detector, sem ler o CSV, por janela de lote: 45 d 0,31 s · 60 d 0,41 s
· 90 d 0,74 s · 484 d 4,52 s. Sem GPU, sem serviço dedicado, sem fila. Rode com
1 thread de BLAS (`OMP_NUM_THREADS=1`; o exemplo já faz isso): a saída é a mesma,
byte a byte, e o uso de CPU cai.

### Quantos dias alimentar: 60

A referência do `vb` precisa de 12.720 posições **estáveis** antes de cada bloco
de 6 h (400 h de base mais 24 h de guarda). A máquina não fica de pé o tempo todo.
A tabela conta, antes de cada instante, quantas dessas posições cabem em cada
janela:

| Janela de entrada | Mínimo na régua (fev/2025–abr/2026) | Tempo abaixo de 12.720, na régua | Tempo abaixo, desde jun/2024 |
|---|---|---|---|
| 35 dias | 6.447 (215 h) | **12,2 %** | 24,7 % |
| 45 dias | 8.366 (279 h) | 4,9 % | 15,2 % |
| **60 dias** | 15.436 (515 h) | **0,0 %** | 9,9 % |
| 90 dias | 34.446 (1.148 h) | 0,0 % | 5,7 % |
| 120 dias | 52.876 (1.763 h) | 0,0 % | 0,0 % |

**Na régua, 60 dias e 90 dias dão o mesmo resultado que o histórico inteiro, em
todos os instantes, e 90 → 60 dias corta ~1/3 do custo.** 45 dias dão o mesmo
alarme, com o `vb` diferente na 6ª casa decimal. Com 35 e 30 dias, o FP sobe de 9
para 14 e 16 (J1).

**Nenhuma janela fixa resolve uma parada longa.** A máquina ficou parada de jun a
ago/2024. Depois disso, o lote de 60 dias e o de 90 dias diferem do histórico
inteiro de 01 a 18/09/2024, com o `vb` errando até 8,7.

É para isso que existe o `estado_saida`: nesse trecho ele diz `indisponivel` e
depois `aquecendo`, em vez de apresentar o resultado como validado. Numa
instalação nova logo depois de uma parada longa, leia para trás, em blocos de 30
dias, até a base ter 12.720 posições.

**Carga de 60 dias na instalação: para começar em plena.** A carga não é o que
deixa a saída certa: com ou sem carga, o `estado_saida` não declara plena antes de
60 d de dado desde o início (ver §3). A carga decide quando a plena começa (J20):

| carga na instalação | 0 d | 7 d | 30 d | 45 d | 60 d |
|---|---|---|---|---|---|
| plena a partir de | 60 d | 53 d | 30 d | 15 d | desde a instalação |

Até lá, a saída sai marcada `aquecendo`.

### De quanto em quanto tempo: 15 minutos

O limite não é computação — é quão rápido o alarme pode mudar. Um episódio precisa
de **120 min sustentados** para nascer (60 se for forte), então rodar a cada 2 min
não antecipa nada. Do outro lado, a menor antecedência já observada foi **2,8 h**:
uma cadência horária gastaria 36 % dela só esperando a próxima execução. Quinze
minutos custa 0,41 s com 60 dias e gasta 9 %.

O motor dá o mesmo resultado que o lote com atualização a cada 6 h (14 meses), a
cada 15 min (11 dias) e a cada 2 min (36 h, com reinício a cada atualização). Os
dois últimos foram conferidos em volta do trip de 04/11/2025.

Alinhe o disparo à grade de 2 min do historiador. Execuções fora da grade produzem
a mesma resposta, mas a borda da janela anda, e isso dificulta comparar duas
execuções quando alguém for investigar.

### Deduplicação: pela chave, nunca pela posição

Como o detector repontua tudo a cada execução, **o mesmo episódio volta em toda
resposta**. Uma integração que trate cada resposta como novidade emite ~96
notificações por dia para um único evento.

Pior: se a janela reportada for recortada antes de achar os episódios, todo
episódio mais velho que ela ganha um *início falso* — a borda do recorte — e passa
a parecer episódio novo, com duração congelada. Isso estava acontecendo e foi
corrigido; o contrato agora traz `id`, estável entre execuções:

| Execução | `id` devolvido | Duração |
|---|---|---|
| 02/04 08:00 | `TC-33003A:20260402T043200Z` | 3,50 h |
| 03/04 00:00 | `TC-33003A:20260402T043200Z` | 19,50 h |
| 03/04 16:00 | `TC-33003A:20260402T043200Z` | 35,50 h |
| 04/04 08:00 | `TC-33003A:20260402T043200Z` | 51,50 h |

A regra é curta: **`id` novo = notificar; `id` conhecido = atualizar** (duração,
força, canais, `em_curso`). Nunca notificar de novo pelo mesmo `id`.

### O que já foi mostrado não se reescreve

O lote repontua o passado com o registro de trips **de hoje**. Quando um trip
entra no registro, a referência do `vb` deixa de fora a semana antes dele, e o
passado muda.

Exemplo, conferido no pacote: com o registro atual, o lote mostra um episódio de
03/11/2025 21:32 a 04/11/2025 03:52. Com os trips que se conheciam naquela hora,
esse episódio não existe. Uma tela que redesenha o passado a cada execução
passaria a exibir um alarme que nunca foi mostrado.

A regra para a integração:
- guarde cada episódio num **registro que só acrescenta**, com `emitido_em`: a hora
  da execução que o viu pela primeira vez. É a integração que preenche esse campo;
- uma execução nova pode atualizar um episódio em curso, mas nunca apaga nem cria
  episódio no passado já mostrado.

Ao vivo, o alerta sai em média **~2 h depois** do início que o lote atribui ao
episódio (~1 h nos fortes): o lote preenche o episódio para trás. A antecedência
operacional é a do lote menos 1 a 2 h.

### O que fazer quando o job falha

Os três códigos de saída pedem donos diferentes. Nenhum é "tentar de novo e seguir":

| Código | Significa | O que fazer |
|---|---|---|
| `0` | resultado válido | grave o JSON e o CSV; atualize a tela |
| `2` | bundle vencido | o retreino mensal não rodou. Chame o time de modelo. A tela marca o detector como **indisponível**, não "normal". Há ~30 dias de folga: um mês perdido se recupera, dois não |
| `3` | entrada cega | falta tag obrigatória ou a máscara. Chame o time de dados. **Nunca** siga com o último resultado bom |

**Código 0 não quer dizer resultado validado:** leia o `estado_saida`. Se vier
`indisponivel` (por exemplo, a base do `vb` vazia depois de uma parada longa), a
tela mostra o detector como indisponível. Se vier `aquecendo` ou `degradada`, a
tela mostra o resultado com esse rótulo.

**Silêncio não é saúde.** Se o job não rodar, a tela tem de dizer isso. Um painel
que mostra o último resultado bom sem carimbo de hora é pior que um painel apagado
— ele afirma normalidade sobre dado velho. Mostre sempre a hora da última execução
bem-sucedida.

### Um alarme, não dois níveis

O contrato traz `atencao` e `alarme`. Só o `alarme` deve gerar notificação.
Testamos ordenar gravidade e **não funciona**: o episódio mais grave pela métrica
interna é um falso positivo. A banda de atenção serve como contexto na tela — a
curva subindo antes do alarme —, nunca como segundo canal de aviso.

### O retreino é outro job

Dia 1 de cada mês, `constroi_bundle.py --mes AAAA-MM`. Escreve um bundle novo em
`modelos/` e **não apaga os antigos** — cada trecho é pontuado pelo bundle que
vigia nele. São 8 KB por mês.

Não precisa do histórico inteiro. Lendo só os **77 dias** antes do mês servido, o
bundle sai idêntico (sha256) em 16 de 16 meses (J5). Com 60 dias, um mês recusa.

Se esse job falhar, o de inferência começa a devolver código 2 quando o bundle
passar de 62 dias. Trate a falha do retreino como incidente no dia em que
acontece, não quando a inferência parar.

### O que não construir

| Não faça | Por quê |
|---|---|
| Reimplementar o detector na tela | os limiares vêm no JSON justamente para a tela desenhar a linha sem recalcular |
| Limiar próprio sobre os canais | o ponto de operação foi calibrado em conjunto; mexer num canal desfaz a calibração dos quatro |
| Estado ou cache próprio | o único estado validado é o do `motor_estado.py`, conferido contra o lote pelo `teste_equivalencia.py`. Outro cache é divergência que ninguém mediu |
| Redesenhar o passado a cada execução | o lote usa o registro de trips de hoje e muda o que já foi mostrado; ver "O que já foi mostrado não se reescreve" |
| Converter o fuso nos dados | o contrato é UTC de ponta a ponta; converta só na renderização (BRT, UTC−3) |

### O fluxo, inteiro

```
a cada 15 min                          dia 1 de cada mes
-----------------------------------    -----------------------------------
historiador                            historico
   | 60 dias, export de 30 s              | >= 77 dias antes do mes servido
   | (motor: 3 dias + estado salvo)       v
   v                                   constroi_bundle.py --mes
tc33003a_exemplo.py --json                |
   |                                      +-- modelos/model_..._PCA4SINAIS/
   +-- codigo 0 -> estado.json            |   (8 KB; NAO apaga os antigos)
   |               + inferencia.csv       |
   |               (ler estado_saida)     +-- falhou? incidente HOJE
   +-- codigo 2 -> time de modelo
   +-- codigo 3 -> time de dados
   v
registro so-acrescimo, deduplica por id, grava emitido_em
   |
   +-- id novo      -> notifica plantao
   +-- id conhecido -> atualiza duracao/forca/canais
   v
tela: estado da saida + carimbo da ultima execucao boa
      + fracao vigiada + veredito da entrada + dias do bundle
```

## 5. O que falta

| # | Item | Por que trava | Quem |
|---|---|---|---|
| 1 | **`prepara_dados.py`** | converte o `.xlsx` do portal da integridade no CSV. Sem ele ninguém reproduz a entrada quando chegar dado novo | nós |
| 2 | **`README.md` na raiz do equipamento** | quem abre a pasta no Drive não tem por onde começar; hoje o README está em `scripts/` | nós |
| 3 | **Agendamento** | hoje é execução manual; o desenho está na seção 4 — falta implantar | engenharia |
| 4 | **Destino da saída** | o CSV e o JSON caem em disco; falta combinar onde ficam e quem lê | engenharia |
| 5 | **Atualização do `registro_trips.csv`** | a cada trip alguém tem de acrescentar a linha; sem isso a referência de vibração degrada | operação |
| 6 | **Fuso** | tudo em UTC no contrato. A tela mostra BRT (UTC−3) | engenharia |
| 7 | **Bundles do período corrente** | a base dos 16 vai até 29/03/2026; o último venceu em 30/05/2026, e até o retreino a inferência devolve código 2. Faltam os meses seguintes quando o dado chegar | nós |
| 8 | **Cobertura do teste do motor** | o `teste_equivalencia.py` cobre operação contínua e reinício. Buracos, sondas fora, trip registrado tarde, bundle atrasado e instalação em blocos foram medidos (J34, J6–J9, J17), mas ainda não estão nele. A sonda ausente do CSV derrubava o motor (J17); está corrigida | nós |
| 9 | **Registro só-acréscimo com `emitido_em`** | sem ele, a tela reescreve o passado com o registro de trips de hoje (§4) | engenharia |

### Sobre o item 1

É o elo mais arriscado e é onde já erramos uma vez: usar o export `*_recorded.xlsx`
em vez do `*_interpolated.xlsx` dá 7 valores por dia, e o MAD sai exatamente zero
sem nenhuma mensagem de erro. O script precisa validar taxa de variação, não só
cobertura.

### Sobre o item 4

O retreino é **sempre com corte no dia 1**, não "últimos 30 dias". Mudar o dia do
mês custa caro:

| dia do corte | h/mês de FP |
|---|---|
| **1** | **6,6** |
| 8 | 77,3 |
| 15 | 154,6 |
| 22 | 76,9 |

`--mes AAAA-MM` já garante o dia 1 venha o operador a rodar quando vier.

---

## 6. Como rodar

```bash
pip install -r requirements.txt      # numpy, pandas (sklearn só para retreinar; pyarrow para o motor)

# inferência
python3 tc33003a_exemplo.py --dias 7 --json estado.json

# retreino do mês (dia 1 de cada mês)
python3 constroi_bundle.py \
    --historico ../dados/2025_2026/data_2025-01-01_2026-04-30_raw.csv \
    --trips ../registro_trips.csv \
    --mes 2026-05
```

Códigos de saída: `0` ok (leia o `estado_saida`) · `2` bundle vencido · `3` entrada cega.

O motor com estado e o teste de equivalência contra o lote:

```bash
# 0 = igual ao lote de 60 d em todas as atualizações; 1 = diferente
python3 teste_equivalencia.py --pacote .. \
    --csv ../dados/2025_2026/data_2025-01-01_2026-04-30_raw.csv [--reinicio] [--procs 8]
```

```python
import cabiunas_inference as ci
from motor_estado import MotorEstado

m = MotorEstado(ci, modelos)
hist = grade.loc[c0 - 60 d : c0]
m.carga(hist, trips, c0)                                 # instalação: 60 d (em blocos de 30 d, ver J9)
inicio = hist.index[0]                                   # guardar junto do estado: o motor não guarda
linhas = m.passo(grade.loc[c - 3 d : c], c, trips)       # cada atualização
linhas = m.passo(grade.loc[x - 3 d : c], c, trips, desde=x)   # refazer desde x
m.salva(pasta); m = MotorEstado.le(ci, modelos, pasta)   # reinício
estado = ci.estado_saida(**ci.contagens_saida(m.buf.index, inicio, c), validade=..., diagnostico=...)
```

---

## 7. O que o número significa

Na composição publicada (retreino no dia 1, a mais favorável das oito), o detector
acha **8 de 8** eventos-alvo (trips de 2º estágio, janela a partir de 01/02/2024), com
lead médio de 29,0 h — média, não mediana: 4 dos 8 estão censurados em 48 h e o mínimo
é 2,8 h. **A mediana das oito composições é 6,5 de 8** (banda acionável 4,5 de 8).

O custo na composição publicada é **0,344 FP/mês e 6,6 h/mês**; a **mediana das oito é
0,86 FP/mês e ≈133 h/mês de carga**. O alarme é confirmado 120 min depois do início do
voto (60 min se forte); contando essa confirmação, o início mediano cai de 6 para 5 e a
banda de 4,5 para 4 (convenção a confirmar). Duas ressalvas que pertencem à
integração, não ao rodapé:

- **6,6 h/mês é o mínimo de uma distribuição, não a expectativa.** Variando o
  tamanho do baseline em ±10 %, a faixa vai de 6,6 a 68,1 h/mês.
- **A carga real sobre a operação é 48,9 h/mês na composição publicada** (≈133 h/mês na
  mediana das oito), somando alarme e os episódios que a régua de avaliação classifica
  como neutros.

Dimensione a tela e o plantão pela carga mediana, não pelo mínimo.

**A régua causal, que é a referência das respostas à engenharia.** Ela usa o
registro de trips como se conhecia em cada instante, no período de 01/02/2025 a
21/04/2026. O detector acha **7 de 8 trips, com 9 FP (0,807/mês)**, 1.457 h de
alarme e 407 h fora das janelas. Esse é o resultado que o lote de 60 dias e o
motor com estado reproduzem.

O 04/11/2025 chega a "atenção" 8,8 h antes do trip, mas nunca a "alarme". Ao vivo,
os outros trips são avisados ~2 h depois do início que o lote mostra.
