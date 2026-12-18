#!/usr/bin/env python3
"""K3 -- níveis de alerta com a OCSVM: a OCSVM como camada de confirmação da pipeline (v2.2 + sombra do mancal), na
régua do Thallys, com a metodologia do N13. Local.

PRÉ-REGISTRO (13/12/2026, commitado antes de cruzar a OCSVM com qualquer outra camada)
Pergunta: o N13 mostrou que, quando duas camadas concordam em 24 h, o aviso acerta mais (corroborado 0,57 contra 0,28
  do atenção, 6 de 7 trips, 0,30 aviso falso/mês). Mas as três camadas (v2.2, lenta, rápida) leem o TI_0305: a
  concordância não é independente (comentário do Thallys, 11/12). A OCSVM lê outras coisas (TC382_03_A + T5, os 10 TV,
  PI_0308 + PDIT_0305 e 5 alarmes de processo). Como quarta camada, ela melhora o corroborado?
  Dependência que sobra, declarada: a v2.2 também usa o TC382_03_A (canal t) e a vibração (vb).
JÁ VISTO, DECLARADO: N13 inteiro; B3-R1 (prioridade "dois modelos" na OCSVM: reprovada na referência, 3/3 fora em
  ALTA a posteriori); o K1 é rodado antes do K3, mas só para a OC sozinha (o K3 não muda por causa dele).

CAMADAS (todas na grade da régua, alarme e vigiado; nenhuma reajustada)
  V2.2 (série da pesquisa, 16 composições), lenta (N5), rápida (N7): as do N13.
  OC: a decisão final da OCSVM com E5, a série do K1 (`dados/k1/oc_utc.parquet`).
  OC2: só os episódios da OC em que >= 2 canais OCSVM modelados (temperatura, vibração, óleo) ficam acesos juntos em
       algum instante (a B3-R1).
NÍVEIS (a mesma regra do N13: memória de 24 h; alguma camada acesa no instante)
  CORR4 = corroborado com 4 camadas: >= 2 de {v2.2, lenta, rápida, OC} com alarme nas últimas 24 h.
  CORR3 = o corroborado do N13 (sem a OC), recalculado aqui (controle).
  CORR_X = corroborado cruzado: v2.2 OU sombra com alarme nas últimas 24 h E OC com alarme nas últimas 24 h
           (a confirmação vem de outro conjunto de sensores).
  ATENCAO4 = alguma das 4 acesa sem a concordância de CORR4.
  OC e OC2 sozinhas, e PIPE_OC = pipeline (v2.2 OU rápida) OU OC, como descritivo.
MEDIDA (como no N13): det (de 7), avisos falsos por 730 h vigiadas nos trechos com OC (r e 24 a partir de 07/2024),
  precisão = det / (det + avisos falsos) na régua r; médias nas 16 composições; intervalo de Wilson 95 % da precisão.
CRITÉRIOS (fixados antes)
  C0 (bloqueante): CORR3 = o corroborado do N13 (det e avisos falsos médios a 0,001), restrito à mesma cobertura.
  H1 (a OC melhora o corroborado): MELHORA se det(CORR4) >= det(CORR3) e prec(CORR4) >= prec(CORR3) + 0,05, ou
     det(CORR4) >= det(CORR3) + 0,5 e fpm(CORR4) <= fpm(CORR3); PIORA se det(CORR4) < det(CORR3) e
     prec(CORR4) <= prec(CORR3); senão NEUTRO. (É o H2 do N14.)
  H2 (confirmação independente): CORR_X "serve" se det >= 5 e prec >= prec(CORR3); senão "não serve".
  H3 (prioridade interna, a S2 do F1 na régua do Thallys): OC2 "separa" se prec(OC2) >= 1,5 x prec(OC) e det(OC2) >= det(OC) - 1.
  DECISÃO: H1 = MELHORA ou H2 = serve -> a OC vira candidata a camada de confirmação na sombra (só registra; exige o
     K2 para o dado novo). Senão a OC não entra na pipeline.
EXPECTATIVAS: C0 ~90 %. H1: MELHORA ~25 %, NEUTRO ~45 %, PIORA ~30 % (a OC tem muitos avisos e entra em muitas
  concordâncias espúrias). H2 serve ~30 %. H3 separa ~30 %.
LIMITES: 7 trips; intervalos largos (N13: 0,29-0,81); a OC é dentro da amostra até 06/2025; a OC não cobre 2026 sem o K2.
IMPLEMENTAÇÃO: depois do K1 (usa a série dele), sem mudar este docstring; reusa `n13_niveis_de_alerta.py`.
RESULTADO (18/12/2026, local; implementação em pacote-respostas-engenharia/testes_remessa_dez2026/k3_niveis_ocsvm.py)
  C0 PASSA (CORR3 sem restrição = DUPLA do N13: 6,0 de 7, 0,402 aviso falso/mês). Régua r, médias nas 16 composições:
                det    avisos falsos  /730 h   precisão (Wilson 95 %)
    CORR3       6,0       4,5         0,404    0,573 (0,30-0,81)
    CORR4       7,0      18,25        1,596    0,279 (0,14-0,47)
    CORR_X      7,0      17,25        1,509    0,291 (0,15-0,49)
    OC          7,0      46           4,061    0,132
    OC2         2,0      26           2,295    0,071
  H1 NEUTRO (ganha o 04/11/2025, mas a precisão cai à metade e o custo quadruplica). H2 NÃO SERVE. H3 NÃO SEPARA
  (o OC2 perde os 5 trips de dentro da amostra, como no B3). DECISÃO: a OC NÃO ENTRA NA PIPELINE como confirmação.
  PLACAR: acertei C0, H2 (~70 % "não serve") e H3 (~70 %); H1 NEUTRO era o mais provável (~45 %).
  Ressalva: a série da OC tem 2024 3 h deslocado (K2d); só toca o trecho 24.
"""
