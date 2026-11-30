# Fase 15 — checagem do portão em Mascarenhas (sem rótulo)

- **Piloto:** Mascarenhas passou a ser o piloto por decisão do Lucas em 30/11 ("opção a"), porque Ibura depende do datum (pedido
  03) e das bombas e da comporta (pedido 06).
- **Rodagem:** `python -m mapi_ai.flood.checagem_fase15 MASCARENHAS_IMBIRIBEIRA` gera `checagem_mascarenhas.json` e `.log`.
  Mesmo motor e mesmas séries da checagem de Ibura (`checagem_ibura.md`).
- **Rótulos:** nenhum.

## Dados do ponto (lidos dos arquivos, sem escolha por ponto)

- **C_ef:** faixa do cano do cadastro, 0,1377 a 0,2648 m³/s (14,4 a 27,6 mm/h sobre 40.159 m²). Nenhuma boca de lobo está
  cadastrada, e o cano é também o teto (`capacidade_efetiva.json`).
- **Regras:** B entra, com a saída a 0,638 m no MDT (CG 88084). D não entra: o Canal da Malária fica a 497 m, e o limite é 50 m.

## Resultado (dias de ALERTA por ano, cenário central, chuva medida como projeção de 6 h)

| Série | Chuva forte por ano | Regras | C_ef 0,1377 | C_ef 0,2648 (teto) |
|---|---|---|---|---|
| máximo | 9,52 | A (sem maré) | 50,7 | 22,7 |
| máximo | 9,52 | A + B | 52,5 | 27,2 |
| **mais próxima** | **3,24** | A (sem maré) | 22,3 | **8,9** |
| **mais próxima** | **3,24** | **A + B** | 24,1 | **9,7** |
| IDW | 2,84 | A + B | 17,2 | 5,9 |

### Choques e Δ (mais próxima, A + B)

| | C_ef 0,1377 | C_ef 0,2648 |
|---|---|---|
| Entupimento −40% | 37,1 | 22,1 |
| Maré +0,3 m | 26,8 | 12,0 |
| Δ: maré 0,37 m mais alta que o terreno | 27,6 | 12,2 |
| Δ: maré 0,37 m mais baixa que o terreno | 22,7 | 8,9 |

## Leitura

1. **Mascarenhas não passa no portão 2.** O melhor caso, com o cano no máximo, dá 9,7 dias de ALERTA por ano, contra 3,24
   de chuva forte.
2. **Subir C_ef acima do cano não muda nada.**
   - A regra A da Fase 13 limita a vazão ao cano do cadastro, `min(C_ef, cano − captado)` (`criterio_fase13.ponto_step`).
   - Com C_ef de 0,30 a 1,20 m³/s, o resultado fica em 8,9 (A) e 9,7 (A + B) dias por ano.
   - Passar exigiria outra saída além do cano cadastrado. O cadastro do ESIG é incompleto, mas isso não tem fonte.
3. **A maré pesa pouco** (cerca de 1 dia por ano), e o Δ do datum muda menos de 1 dia no melhor caso. É o contrário de Ibura.
4. **O balde responde a picos de 10 min, e a régua é de 60 min.**
   - Até 15 cm acima da rua cabem 113 m³, ou 3,3 mm de chuva sobre os 40.159 m².
   - O cano no máximo escoa 4,6 mm em 10 min.
   - Na série da mais próxima, há 19,25 dias por ano com pelo menos 4,6 mm em 10 min, contra 3,24 dias de chuva forte. Conta:
     `checagem_fase15.le_serie("MASCARENHAS_IMBIRIBEIRA", "MAIS_PROXIMA")`, dias de Recife com `mm >= 4.6`, ÷ 4,93 anos com dado.
   - O critério "ALERTA ≤ chuva forte" supõe que alagar exige chuva de 60 min. Um ponto com depressão pequena alaga com rajada
     de 10 min.
5. **A etapa para aqui (seção 5 do pedido).** Nenhuma regra específica foi criada.

## Correções feitas no caminho

- A linha "A (sem maré)" caía na regra linear antiga de refluxo (Mascarenhas está em NIVEL na Fase 13). Agora, sem B, a maré
  fica fora (teste `test_sem_b_nao_cai_na_regra_linear_antiga`).
- No `run`, o laço do resumo dos 5 pontos sobrescrevia a variável do ponto. Agora ele é a função `resumo_pontos` (teste
  `test_resumo_dos_pontos_tem_o_aceite_de_ibura`). Os números de Ibura saem iguais aos de antes da correção.
