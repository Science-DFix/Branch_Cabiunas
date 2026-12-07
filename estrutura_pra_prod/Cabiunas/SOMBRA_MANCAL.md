# Modo sombra: alarme dedicado do mancal (TI_0305) do TC-33003A

**Não é alarme operacional.** Roda ao lado da inferência oficial, só registra, e não muda o CSV nem o JSON do
dashboard. Script: `scripts/sombra_mancal.py`.

## Por que existe

- 7 dos 10 trips do registro (2024–2026) são do mancal radial LNA do compressor. São 6 por TAHH_6240305, mais o
  29/04/2025, que terminou em extinção de chama com o mancal a 124,8 °C.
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

**Mudar qualquer número cria uma versão nova e zera a contagem.**

## Como rodar

Use o mesmo CSV do `tc33003a_exemplo.py`, com pelo menos 7 d + 1 h de histórico antes dos dias reportados. Os 60 d
padrão sobram.

```
python3 scripts/sombra_mancal.py --csv dados/.../data_..._raw.csv --dias 7
```

**Saídas:**
- `tc33003a_sombra_mancal.csv`: `mc`, `alarme_mancal` e `vigiado` dos últimos `--dias`.
- `sombra_mancal_log.csv`: os episódios, acumulados entre execuções e sem duplicar.

## Protocolo de acompanhamento (decidido em 07/12/2026, antes de qualquer dado novo)

O acompanhamento começa no primeiro dado depois de 21/11/2026 (o fim da remessa de dez/2026).

**1. A cada trip novo**, classificar pela tabela de alarmes (horário em UTC):
- **mancal** = TAHH_6240305, ou TI_0305 ≥ 110 °C no trip.
- **lento** = TI_0305 acima da referência + 5 °C por ≥ 1 h antes do trip. Essa medida é feita depois do trip e só
  serve para classificar.

Para cada trip, anotar:
- se a sombra estava em alarme até o trip;
- a antecedência;
- se o v2 pegou.

**2. A cada episódio da sombra sem trip nas 48 h seguintes:**
- conta como falso alarme;
- perguntar à operação se houve achado: inspeção, troca de óleo ou carga anormal. Isso fica registrado à parte e não
  muda a contagem.

**3. Promoção.** Só se propõe incluir o alarme na saída oficial se as três condições valerem juntas:
- **(a)** ≥ 6 meses de sombra;
- **(b)** entre os trips de mancal lentos novos, ≥ 2 pegos com antecedência ≥ 1 h, e nenhum perdido além de 1;
- **(c)** falsos alarmes da sombra sozinha ≤ 1/mês no período.

**4. Rebaixamento** (a sombra é encerrada e o resultado registrado), em qualquer destes casos:
- falsos alarmes > 2/mês por 3 meses seguidos;
- 2 trips de mancal lentos seguidos perdidos.

**5. Registro.** Cada atualização vai para `testes_remessa_dez2026/IDS.md`, com data e hora.
