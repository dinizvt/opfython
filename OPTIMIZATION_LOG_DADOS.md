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

## Estado atual

> Ruído de medição: nesta sessão a carga da máquina variou bastante (o próprio agente opencode consome ~0.5 core e o load average chegou a 10), e o mesmo código mediu 1.75 s e 2.49 s no benchmark do `opf`. A partir do ciclo 4 o critério de decisão passa a ser o A/B dentro de um mesmo processo, alternando as duas versões e tomando o mínimo (ver `git log`), com o benchmark oficial como corroboração.
- Ciclo 1: MST 9.16 s → 1.62 s (5.6x, medido em processo). O `fit` do `opf` passou a ser dominado pelo forest (1.13 s) e pelo `predict` (1.31 s).
- O gargalo restante é `_weight_row_active`: kernel de distância a 9.1 ns/par contra um custo dealanceado de ~50-70 ns/par efetivo nos kernels, ou seja, a distância não é o gargalo no tamanho real — o overhead por passo (2 varreduras seriais de `active`, 4 alocações numba e 1 barreira OpenMP por nó removido) é. Para `opf-semi` (n=26299) isso vale 26299 vezes por run e domina os 24.8 s do forest.
- Ciclo 2: o kernel de distância foi de 66.5 para 19.2 ns/par (3.5x) e o speedup paralelo de 5.6x para 8.6x. Medido em par contra par: 200000 pares aleatórios do dataset real e casos-limite (vetor nulo, 1e-300, 1e300, inteiros, vetor espelhado) sem nenhuma divergência de bit.
- Ciclo 4: a mesma medição A/B em processo (mesmos dados, versões alternadas) dá forest 7.84 s → 6.45 s (mínimo) e 9.70 s → 6.83 s (mediana), com saída bit-idêntica (`costs` e `pred` comparados no padrão de 64 bits). O MST não muda (0.38 s → 0.37 s): lá quase toda entrada ativa relaxa, então o teste sequencial era já barato.
- Ciclo 5 (revertido): um microbenchmark isolado dava 4.1x a mais (101 → 24.6 ns/par) para a variante com scratch por thread, mas no caminho real ela é 2.3x mais lenta (forest 7.20 s → 16.37 s, MST 0.43 s → 1.05 s) e continuava bit-idêntica. A razão é aliasing: `scratch` e `features` são argumentos distintos e o LLVM não pode provar que não se sobrepõem, então o laço dos quadrados não vetoriza — ganha-se uma storing extra e perde-se a vectorização que se queria. Lição: medir o kernel no harness real, não em microbenchmark isolado.
- Equivalência bit-exact mantida nos dois modelos; pytest 498 verde.

## Resumo final

> Preencher ao encerrar o loop: speedup acumulado (baseline → final) e lista de commits.
