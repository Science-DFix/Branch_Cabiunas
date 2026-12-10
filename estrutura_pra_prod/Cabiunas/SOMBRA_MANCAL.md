# Modo sombra: alarmes dedicados do mancal (TI_0305) do TC-33003A, camada lenta e rápida

**Não é alarme operacional.** Roda ao lado da inferência oficial, só registra, e não muda o CSV nem o JSON do
dashboard. Script: `scripts/sombra_mancal.py`.

## Por que existe

- 7 dos 10 trips do registro (2024–2026) são do mancal radial LNA do compressor. São 6 por TAHH_6240305, mais o
  29/04/2025, que terminou em extinção de chama com o mancal a 124,8 °C.
- Os trips de mancal são de dois tipos: **lentos** (o mancal fica acima do normal por horas) e **súbitos** (sobe
  ~40 °C em ~20 min: 17/01/2024, 17/03 e 09/12/2025).
- Nos trips de subida lenta, o mancal fica acima do normal por horas. O detector v2 não os pega porque o TI_0305 entra
  diluído no canal `t`, e o voto exige `sp` ou `vb`.

| Teste (projeto TesteMLCab) | Resultado |
|---|---|
| N2 `6ba2e68ea8274905b3d1113ccbea2894`: v2 sozinho | fev/2025–abr/2026: 5/8, FP 15; mai–nov/2026: 0/1, FP 4 |
| N5 `c43a14a8e25347b6a37def2afe7568ae`: v2 OU mancal | fev/2025–abr/2026: **7/8**, FP 20; mai–nov/2026: 1/1, FP 4 |

**Antecedência real**, do episódio que vai até o trip:

| Trip | Antecedência |
|---|---|
| 08/04/2025 | 7,0 h |
| 11/04/2025 | 4,7 h |
| 29/04/2025 | 6,0 h |
| 01/09/2026 | 4,6 h |

**Camada rápida (desde a `sombra-mancal/2`, 10/12/2026).**

| Teste (projeto TesteMLCab) | Resultado |
|---|---|
| N7 `7e0c298e19df457e8f7b83f727d9dbcb`: rápida, R calibrado às cegas em 2024 | avisa os súbitos com 10–14,5 min (17/03 e 09/12/2025); sozinha, 0,70 FP/mês no desenvolvimento |
| N8 `af6e4f324583409ea365b6ea1c07d2ae`: **v2.2 do Thallys OU rápida**, na régua dele (16 composições) | **7/7 trips em todas** (v2.2: 6,75; perde o 09/12 em 4), com **+0,203 aviso falso/mês** |

O ganho da rápida é de minutos, não de horas. A regra dela foi explorada num período que já incluía o 09/12. Só
o limiar foi calibrado às cegas.

**Por que ainda não vai para produção:**
- os acertos do desenvolvimento são todos de abril de 2025, quase um episódio só de desgaste;
- o 01/09/2026 foi olhado antes do teste, então não vale como validação limpa;
- o 09/12/2025 só conta por um alarme de uma corrida anterior, que terminou 9,6 h antes do trip.

## Regra (congelada em `sombra-mancal/1`)

1. `mc` = (mediana de 10 min do TI_0305) − (mediana dos 7 d anteriores, atrasada 1 h), em °C.
   - Só com a máquina em regime e com a leitura entre 0 e 200 °C.
2. **Alarme:** `mc` > 8,5 °C por 30 min seguidos. Depois de aceso, segura 2 h.
   - Só conta onde o pacote vigia: máscara oficial, com o blackout de 6 h após religar.
3. **Origem do limiar:** calibrado sem olhar trips, pela taxa de ≤ 0,5 episódio/mês em 2024.

**Camada rápida** (`sombra-mancal/3`; roda com o CSV oficial de 38 tags; sem `RUNNING_A`, só a lenta roda e a saída avisa):
1. `ligado` = RUNNING_A > 0,5. `hs` = horas desde a última partida. Se a máquina já está ligada no começo da
   entrada, conta como partida no primeiro instante.
2. **Alarme:** o TI_0305 subiu mais de **4,0 °C em 10 min**, E está mais de 5 °C acima da mesma referência da lenta,
   E `hs` ≥ 2 h. Depois de aceso, segura 30 min.
3. **Origem:** R = 4,0 °C/10 min calibrado sem olhar trips (≤ 0,5 episódio/mês em 2024). Os outros números foram
   fixados na exploração da N7.
4. **De `NGP_A` para `RUNNING_A` (sombra-mancal/3, N11, 10/12/2026):** o `NGP_A` não está no CSV oficial de 38 tags, e
   pelo export oficial a camada rápida rodaria sempre indisponível. Na remessa, `RUNNING_A > 0,5` e `NGP_A > 60` dão o
   mesmo alarme rápido em todos os 760.045 instantes: 23 episódios, mesmos trips e mesma antecedência
   (teste pré-registrado no commit 9184579).

O alarme da sombra é **lenta OU rápida**. **Mudar qualquer número cria uma versão nova e zera a contagem.**

## Como rodar

Use o mesmo CSV do `tc33003a_exemplo.py`, com pelo menos 7 d + 1 h de histórico antes dos dias reportados. Os 60 d
padrão sobram.

```
python3 scripts/sombra_mancal.py --csv dados/.../data_..._raw.csv --dias 7
```

**Saídas:**
- `tc33003a_sombra_mancal.csv`: `mc`, `alarme_mancal` (lenta), `vigiado`, `sobe10`, `acima_ref`, `hs`,
  `alarme_rapido` e `alarme_sombra` dos últimos `--dias`.
- `sombra_mancal_log.csv`: os episódios, com a coluna `camada` (lenta ou rápida), acumulados entre execuções e sem
  duplicar. Um log da `/1` é aceito: os episódios dele viram camada lenta.

## Protocolo de acompanhamento (decidido em 07/12/2026, antes de qualquer dado novo)

O acompanhamento começa no primeiro dado depois de 21/11/2026 (o fim da remessa de dez/2026).

**1. A cada trip novo**, classificar pela tabela de alarmes (horário em UTC):
- **mancal** = TAHH_6240305, ou TI_0305 ≥ 110 °C no trip.
- **lento** = TI_0305 acima da referência + 5 °C por ≥ 1 h antes do trip. Essa medida é feita depois do trip e só
  serve para classificar.

Para cada trip, anotar:
- se a sombra estava em alarme até o trip, e por qual camada;
- a antecedência;
- se o detector oficial pegou (a v2.2 do Thallys, série de alta prioridade, é a referência desde 10/12/2026);
- se o trip é **súbito** (subida de > 20 °C em ≤ 30 min antes do trip), também medido depois, só para classificar.

**2. A cada episódio da sombra sem trip nas 48 h seguintes:**
- conta como falso alarme;
- perguntar à operação se houve achado: inspeção, troca de óleo ou carga anormal. Isso fica registrado à parte e não
  muda a contagem.

**3. Promoção.** Só se propõe incluir o alarme na saída oficial se as três condições valerem juntas:
- **(a)** ≥ 6 meses de sombra;
- **(b)** entre os trips de mancal lentos novos, ≥ 2 pegos com antecedência ≥ 1 h, e nenhum perdido além de 1;
- **(c)** falsos alarmes da sombra sozinha ≤ 1/mês no período.

Para a **camada rápida**, à parte, as três juntas:
- **(a')** ≥ 6 meses de sombra;
- **(b')** entre os trips de mancal súbitos novos que o detector oficial não pegar, ≥ 1 pego pela rápida com ≥ 5 min;
  e, entre todos os súbitos novos, nenhum perdido pela rápida além de 1;
- **(c')** custo da rápida somada ao detector oficial ≤ +0,6 aviso falso/mês (o teto da N8).

**4. Rebaixamento** (a sombra é encerrada e o resultado registrado), em qualquer destes casos:
- falsos alarmes > 2/mês por 3 meses seguidos;
- 2 trips de mancal lentos seguidos perdidos.
- Só a camada rápida: falsos alarmes dela > 1,5/mês por 3 meses seguidos, ou 2 súbitos seguidos perdidos.

**5. Registro.** Cada atualização vai para `testes_remessa_dez2026/IDS.md`, com data e hora.
