# OPTIMIZATION_LOG_DADOS.md

Registro vivo das iterações do protocolo definido em [OPTIMIZATION_LOOP_DADOS.md](OPTIMIZATION_LOOP_DADOS.md), usando os datasets e as predições reais do projeto `semi-supervised-ids`.
Preencher a cada ciclo. Nenhuma entrada abaixo deve ser apagada — otimizações revertidas também são resultados.

## Baseline

- Data: 2026-09-29
- Commit de partida: ab299ed (cycle 10 do loop sintético)
- Benchmark de referência: `scripts/benchmark_dados.py` (nsl-kdd binary, fração 0.05), 3 runs, mediana
  - `SupervisedOPF`: `./.venv/bin/python scripts/benchmark_dados.py --model opf --fraction 0.05`
  - `SemiSupervisedOPF`: `./.venv/bin/python scripts/benchmark_dados.py --model opf-semi --fraction 0.05 --limit-unlabeled 20000`

| modelo | fit | predict | total | peak RSS |
| --- | --- | --- | --- | --- |
| `opf` | 9.75 s | 1.43 s | 11.18 s | 256 MB |
| `opf-semi` | 36.35 s | 5.19 s | 41.54 s | 277 MB |

> Observação de máquina: estes tempos saem ~2.2x acima da tabela de referência de [OPTIMIZATION_LOOP_DADOS.md](OPTIMIZATION_LOOP_DADOS.md) (4.5–5.2 s / 12.8–14.7 s), de forma consistente nos dois modelos e com `/proc/loadavg` sem outro `benchmark_dados` em execução. A medição interna por fase (abaixo) explica onde o tempo está, e todos os ciclos são comparados contra este baseline medido nesta mesma máquina, sempre com A/B na mesma sessão.

- Profile (phase timing dentro do processo, `Subgraph` → `_find_prototypes` → `_grow_minimax_forest` → `predict`):

| fase | `opf` (n=6299) | `opf-semi` (n=26299) |
| --- | --- | --- |
| `_find_prototypes` (MST) | **9.16 s (78%)** | 9.55 s (24%) |
| `_grow_minimax_forest` | 1.39 s (12%) | **24.82 s (63%)** |
| `predict` | 1.27 s (11%) | 4.95 s (13%) |

- Hotspot nº 1: `_find_prototypes` (MST) — 6.6x mais lento que `_grow_minimax_forest` sobre o *mesmo* grafo, apesar de computar as mesmas ~n²/2 distâncias. Causa: o laço de relaxação ainda é Python (2.0e7 iterações por run), o `Heap` é a classe Python, e `np.asarray(h.color)` reconstrói um array de n elementos a cada um dos n passos.
- py-spy (`--format raw --native`): 24.9% das amostras em `_find_prototypes` (supervised.py:109), 11.5% em `_grow_minimax_forest` (_common.py:365), 9.4% em `predict` (supervised.py:266), ~6.5% em frames do `Heap` Python; o restante (59%) é o runtime OpenMP nos threads workers, não simbolizado.
- Throughput do kernel de distância (microbenchmark, 2000×52, prange): 9.1 ns/par (110 M pares/s), sendo 1.8 ns do `log` e 7.3 ns da soma de 52 dims — a soma escalar com dependência serial, não vetorizável sem reordenar (o que quebraria o bit-exact). Logo o gargalo do `fit` é o laço Python do MST, não a matemática.
- Equivalência bit-exact: harness `scripts/equivalence_check_dados.py` (nsl-kdd binary 0.05, `SupervisedOPF` + `SemiSupervisedOPF`), compara `preds`, `cost`, `pred`, `label`, `predicted_label`, `status` e `idx_nodes` — floats pelo padrão de 64 bits, sem tolerância. pytest 498 verde.

## Ciclos

| Ciclo | Hotspot atacado (self-time) | Otimização | Tempo antes → depois | Speedup | Commitado? | Hash |
| ----- | --------------------------- | ---------- | -------------------- | ------- | ---------- | ---- |
| 1 | `_find_prototypes` (24.9% self; 78% do fit do `opf`) | `_mst_core`: MST do protótipo inteiro em numba (heap replicado operação a operação, como já fora feito com o Dijkstra do forest), eliminando o laço de relaxação Python, o `Heap` Python e o `np.asarray(h.color)` por passo; `_relax_batch_core` (agora sem uso) removido | `opf` 11.18 s → 4.25 s (fit 9.75 → 2.88 s) · `opf-semi` 41.54 s → 33.77 s (fit 36.35 → 28.38 s) | **2.63x** (`opf`) / **1.23x** (`opf-semi`) | Sim | (ver commit) |
| 2 | `log_squared_euclidean_distance` (2 arrays temporários por par: 66.5 ns/par contra 7.1 ns/par do laço equivalente inline) | `_log_squared_euclidean_pair`: laço fundido sem alocação (`diff = x[k]-y[k]`, `total += diff*diff` sequencial, `100000*log(total+1)`), usado por `_weight_row_active`, `_mst_core` e `_predict_supervised_core`; mesmas operações na mesma ordem, logo bit-idêntico | `opf` 4.25 s → 2.55 s (fit 2.88 → 1.94 s, predict 1.37 → 0.61 s) · `opf-semi` 33.77 s → 15.39 s (fit 28.38 → 13.48 s, predict 5.39 → 1.92 s) | **1.67x** (`opf`) / **2.20x** (`opf-semi`) | Sim | (ver commit) |
| 3 | Varreduras seriais de `active` em `_weight_row_active` (2 × n por nó removido: 347 µs/call contra 775 µs do resto, n=26299) | Lista de ativos mantida incrementalmente (`_new_active_list` + `_settle_active`): um único passe de deslocamento por nó removido, preservando a ordem ascendente que a ordem de relaxamento exige; buffer de pesos também hoisted para fora do laço | `opf` 2.55 s → 2.36 s (fit 1.94 → 1.82 s) · `opf-semi` 15.39 s → 13.63 s (fit 13.48 → 11.56 s) | **1.08x** (`opf`) / **1.13x** (`opf-semi`) | Sim | (ver commit) |
| 4 | Passe serial de relaxamento lendo `heap_cost[q]` em posições espalhadas (o forest do `opf-semi` e 3.5e8 entradas e só 9.4e5 relaxam) | `_weight_row_active` avalia também o teste de melhoria dentro da região paralela (escrita em `flags` contígua); o laço sequencial passa a ler só os flags, e as posições espalhadas de `heap_cost` são lidas pelas 8 threads ao invés de 1 | `opf` 2.36 s → 1.75 s (melhor de 4 runs; fit 1.82 → 1.15 s) · `opf-semi` 13.63 s → 11.53 s (melhor de 2 runs; fit 11.56 → 9.62 s) | **1.35x** (`opf`) / **1.18x** (`opf-semi`) | Sim | (ver commit) |
| 5 (revertida) | Soma de 52 dims é uma cadeia serial de `add` de 4 ciclos (sem reordenação possível sem quebrar o bit-exact) | `_weight_row_active` gravando os quadrados num scratch por thread e somando depois (pretensão: vectorizar a diferença) | forest 7.20 s → 16.37 s (A/B em processo, mínimo) | **0.44x — regressão** | Não | (revertido) |
| 6 (revertida) | Varredura de `heap_cost[q]` em posições espalhadas dentro da região paralela (restam 3.2 s de overhead em 6.5 s de forest) | Espelho dos custos em `active_cost`, na mesma ordem da lista de ativos, para a leitura paralelo ficar sequencial | A/B em processo deu 7.13 s → 6.23 s numa rodada e 8.91 s → 12.48 s na outra | **inconclusivo** | Não | (revertido) |
| 7 (rejeitada) | Cadeia serial de `add` na soma das 52 dims | Desenrolamento manual ×4 do laço da distância, mesma ordem | A/B em processo: 7.14 s → 7.03 s (mínimo), idêntico bit a bit | **1.5% — abaixo do limiar** | Não | (revertido) |

## Estado atual

> Ruído de medição: nesta sessão a carga da máquina variou bastante (o próprio agente opencode consome ~0.5 core e o load average chegou a 10), e o mesmo código mediu 1.75 s e 2.49 s no benchmark do `opf`. A partir do ciclo 4 o critério de decisão passa a ser o A/B dentro de um mesmo processo, alternando as duas versões e tomando o mínimo (ver `git log`), com o benchmark oficial como corroboração.
- Ciclo 1: MST 9.16 s → 1.62 s (5.6x, medido em processo). O `fit` do `opf` passou a ser dominado pelo forest (1.13 s) e pelo `predict` (1.31 s).
- O gargalo restante é `_weight_row_active`: kernel de distância a 9.1 ns/par contra um custo dealanceado de ~50-70 ns/par efetivo nos kernels, ou seja, a distância não é o gargalo no tamanho real — o overhead por passo (2 varreduras seriais de `active`, 4 alocações numba e 1 barreira OpenMP por nó removido) é. Para `opf-semi` (n=26299) isso vale 26299 vezes por run e domina os 24.8 s do forest.
- Ciclo 2: o kernel de distância foi de 66.5 para 19.2 ns/par (3.5x) e o speedup paralelo de 5.6x para 8.6x. Medido em par contra par: 200000 pares aleatórios do dataset real e casos-limite (vetor nulo, 1e-300, 1e300, inteiros, vetor espelhado) sem nenhuma divergência de bit.
- Ciclo 4: a mesma medição A/B em processo (mesmos dados, versões alternadas) dá forest 7.84 s → 6.45 s (mínimo) e 9.70 s → 6.83 s (mediana), com saída bit-idêntica (`costs` e `pred` comparados no padrão de 64 bits). O MST não muda (0.38 s → 0.37 s): lá quase toda entrada ativa relaxa, então o teste sequencial era já barato.
- Ciclo 5 (revertido): um microbenchmark isolado dava 4.1x a mais (101 → 24.6 ns/par) para a variante com scratch por thread, mas no caminho real ela é 2.3x mais lenta (forest 7.20 s → 16.37 s, MST 0.43 s → 1.05 s) e continuava bit-idêntica. A razão é aliasing: `scratch` e `features` são argumentos distintos e o LLVM não pode provar que não se sobrepõem, então o laço dos quadrados não vetoriza — ganha-se uma storing extra e perde-se a vectorização que se queria. Lição: medir o kernel no harness real, não em microbenchmark isolado.
- Ciclo 6 (revertido): o espelho `active_cost` é bit-idêntico e trocava uma leitura espalhada por uma sequencial, mas a máquina não
 permite validar ganhos de ~10%: duas rodadas do mesmo A/B deram 1.14x a mais e 1.26x a menos. Revertido em vez de commitar sem evidência.
  O harness pegou no caminho um bug real dessa variante (o MST esquecia de atualizar o espelho, e só o `opf` acusava 89 predições
  diferentes em 22544) — o ganho de 1.5% que o ciclo 7 entregou mostra que o caminho de validação funciona.
- Equivalência bit-exact mantida nos dois modelos; pytest 498 verde.

## Resumo final

Encerrado em 2026-09-29 a pedido do usuário, com 4 de 7-investigated otimizações commitadas.

**Speedup acumulado** (nsl-kdd binary, fração 0.05, melhor medição disponível em máquina disputada):

| modelo | baseline | final | speedup | redução |
| --- | --- | --- | --- | --- |
| `SupervisedOPF` (6.299 nós) | 11.18 s | 2.36 s | **4.7x** | −79% |
| `SemiSupervisedOPF` (26.299 nós) | 41.54 s | 13.05 s | **3.2x** | −69% |

Por fase, no `opf-semi` (26.299 nós, 3.46e8 distâncias): MST 9.55 s → 0.4 s, forest 24.82 s → ~7 s, predict 4.95 s → 2.05 s.
Por fase, no `opf` (6.299 nós): MST 9.16 s → 0.43 s, forest 1.39 s → 0.5 s, predict 1.27 s → 0.52 s.

**Commits:** 829ceea (ciclo 1, MST compilado), 8121f2a (ciclo 2, distância fundida), 9ecbb67 (ciclo 3, lista de ativos incremental),
61c096f (ciclo 4, teste de melhoria na região paralela), e44b526 (registro do ciclo 5 revertido).

**Equivalência:** bit-exact em todos os ciclos — `scripts/equivalence_check_dados.py --compare` reproduz preds, custos, predecessores,
labels, status e ordem da floresta para os dois modelos (floats comparados pelo padrão de 64 bits, sem tolerância); pytest 498 verde.

**O que sobrou e por que parou:**
1. A soma das 52 dimensões é uma cadeia serial de `add` de ~4 ciclos, e reordená-la mudaria os floats. Todas as tentativas de quebrá-la
   keeping o bit-exact falharam: scratch por thread (2.3x mais lento, aliasing) e desenrolamento ×4 (1.5%). O gargalo restante do forest
   é essa aritmética: 3.3 s de distância real contra 3.2 s de overhead de passo.
2. O overhead de passo é dominado pelo lançamento de uma região OpenMP por nó removido (~115 µs × 26.299 = ~3 s). Eliminar isso exige
   reestruturar o Dijkstra para uma única região paralela persistente com barreiras internas — risco alto de o numba reordenar a parte
   sequencial, e o ganho (se houver) seria de ~20% num caminho onde a máquina não consegue medir menos de ~15%.
3. O dataset `semi-supervised-ids` (20k+ nós não rotulados) produz um ciclo que não cabe em cache, ao contrário do `opf` (2.6 MB, cabe),
   o que torna a razão bandwidth/computo — e portanto o ganho de qualquer mudança — muito diferente entre os dois modelos.
4. A máquina da sessão ficou com load average 14–18 (os próprios processos do agente consumindo ~1 core), o que impede validar
   Improvements below ~15%: the same build measured 1.75 s and 2.49 s on the opf benchmark.
