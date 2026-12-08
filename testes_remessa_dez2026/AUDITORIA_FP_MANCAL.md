# Auditoria dos falsos alarmes do mancal (desenvolvimento, fev/2025–abr/2026)

Análise local de 07/12/2026, sem holdout. Script: `explora_auditoria_fp_mancal.py`. As séries vêm das tasks N5
(`c43a14a8e25347b6a37def2afe7568ae`, camada lenta) e N7 (`7e0c298e19df457e8f7b83f727d9dbcb`, camada rápida).

**Critério de "reação".** Para cada episódio de falso alarme pela régua (fora de [T−48 h, T] dos trips do registro),
verifiquei três coisas: se a máquina parou em 6 h (NGP < 60), se a carga caiu mais de 10 pontos de NPT, e se houve
TAH ou TAHH do mancal na tabela de alarmes. A linha de base são 400 instantes ao acaso com a máquina ligada e sem trip.

| | Parou em 6 h | Queda de carga > 10 | TAH do mancal |
|---|---|---|---|
| Linha de base (ao acaso) | 2,2 % | 3,0 % | 0,2 % |
| Falsos alarmes do mancal | **25 %** | **25 %** | **6 %** |

## Os eventos, um a um

São 16 episódios, agrupados em 8 eventos.

| Evento | Camada | O que foi | Leitura |
|---|---|---|---|
| 13/03/2025 | rápida | +7,5 °C, sem reação | ruído |
| **18/03/2025 13:46** | rápida | o mancal chega a 124 °C e a máquina sai em **TAHH_6240305 às 14:16** | **trip de mancal fora do registro**; avisado 30 min antes |
| 31/03/2025 10:36 | rápida | +7,5 °C em 10 min, e parada 14 min depois (religou em 40 min) | aquecimento seguido de parada |
| 02/04/2025 07:36 | rápida | sobe de 72 para 82 °C ainda em carga, e a máquina para às 08:10 | aquecimento seguido de parada |
| 03–05/04/2025 | ambas | +10 a +13 °C, com aumentos de carga | degradação de abr/2025 (3 trips no mês) |
| **27–31/10/2025** | ambas | **mancal a 112–120 °C por 4 dias** (o v2 também alarmou); parada em 31/10 | anomalia real; 4 dias depois de religar veio o trip de óleo de 04/11 |
| 22–26/11/2025 | ambas | +16 a +25 °C (até 95 °C), com paradas em 24 e 25/11 | aquecimento real depois do evento de óleo |
| 08/04/2026 | lenta | 6,6 h depois da partida, junto com o v2 | transiente de partida, ruído |

**Leitura: 6 de 8 eventos são anomalias reais do mancal e 2 são ruído.** O número de falsos alarmes da régua está
inflado por um registro de trips incompleto.

## Trips de mancal com a máquina rodando

Considerei TAHH_6240305 com NGP > 60 três minutos antes. São 7: 17/01/2024, 17/03/2025, **18/03/2025 (fora do
registro)**, 08/04/2025, 11/04/2025, 09/12/2025 e 01/09/2026.

- Os outros TAHH aparecem com a máquina parada: o mancal esquenta depois da parada, ou o sensor dá leituras sem
  sentido (−19, 400–871 °C).
- O 29/04/2025 sai primeiro em extinção de chama (06:04), e o TAHH vem às 06:16.

_(registrado em 07/12/2026)_
