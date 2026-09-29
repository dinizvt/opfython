# OPTIMIZATION_LOG.md

Registro vivo das iterações do protocolo definido em [OPTIMIZATION_LOOP.md](OPTIMIZATION_LOOP.md).
Preencher a cada ciclo. Nenhuma entrada abaixo deve ser apagada — otimizações revertidas também são resultados.

## Baseline

> Preencher na Fase 0 (primeira iteração). Sem esta seção preenchida, nenhum ciclo pode iniciar.

- Data: 2026-09-22
- Commit de partida: 10c58ec (2.0.2 release)
> Revisado após o ciclo 1: o benchmark de referência passou a usar `--n-samples 5000` (re-mediado no estado pós-ciclo 1, antes do ciclo 2).

- Benchmark de referência: `scripts/semi_supervised_benchmark.py --n-samples 5000` (500 rotulados + 4500 não rotulados, 20 features, 3 classes, seed=42); 3 runs, mediana
- Tempo fit (mediana de 3 runs): 9.04 s
- Tempo predict (mediana de 3 runs): 11.35 s
- Tempo total fit+predict (mediana): 20.40 s — medido em dc48a7e (pós-ciclo 1, referência revisada a 5k)
- Referência original (2000 samples, pré-ciclo 1, baseline): fit 2.97 s | predict 3.00 s | total 6.00 s
- Profile (py-spy raw, top self-time):
  1. `ufunc_generic_fastcall` (numpy) — 6.33% (overhead de ufuncs escalares: `np.maximum`/`np.minimum` em loops quentes)
  2. `predict` (opfython/models/supervised.py:190) — 4.88%
  3. `PyArray_NewFromDescr_int` (numpy) — 3.62% (alocação de resultados escalares de ufunc)

## Ciclos

| Ciclo | Hotspot atacado (self-time) | Otimização | Tempo antes → depois | Speedup | Commitado? | Hash |
| ----- | --------------------------- | ---------- | -------------------- | ------- | ---------- | ---- |
| 1     | `ufunc_generic_fastcall` + `PyArray_NewFromDescr_int` (numpy, 6.33% + 3.62% self) | `np.maximum` escalar → builtin `max` em `_grow_minimax_forest` e `SupervisedOPF.predict` | 6.00 s → 3.00 s (2000 samples) | 2.0x | Sim | dc48a7e |
| 2     | `predict` (supervised.py:190, 7.87% self) e :197 (4.86%) | Hoisting de lookups no loop interno de `predict` (nodes, idx_nodes, costs pré-computados, bound methods) | 20.40 s → 14.19 s (5000 samples) | 1.44x (predict: 11.35 s → 5.88 s, ~1.9x) | Sim | 84f7458 |
| 3     | `_grow_minimax_forest` (_common.py:91, 10.22% self) | Hoisting de locals no loop O(n²) (heap.cost, heap.update, nodes, distance_fn; `cost_p` fora do loop) | 14.19 s → 12.70 s | 1.12x | Sim | 1270936 |
| 4     | `predict` (supervised.py:205/:207, ~9% self) — paralelismo | Loop de `predict` compilado com numba `njit(parallel=True, nogil=True)` + `prange` sobre as queries (GIL-free); fallback Python para `distance_fn` customizado | 12.70 s → 8.18 s | 1.55x (predict: 5.88 s → 0.25 s, ~23x) | Sim | 69edc0e |
| 5     | `_grow_minimax_forest` (fit, ~95% do tempo restante) | Batch `prange` dos pesos de cada nó removido (njit nogil); ordem de heap preservada | 8.18 s → 6.51 s | 1.26x | Sim | 4d6972f |
| 6     | `_find_prototypes` (MST, último trecho sequencial) | Batch `prange` reutilizando `_relax_batch_core`; ordem de heap e detecção de protótipos preservadas | 6.51 s → 5.44 s | 1.20x | Sim | 4431fb1 |
| 7     | libgomp barrier/spin-wait (~45% self após ciclo 6) | Seleção de ativos serial no numba + 1 região prange/passo + espelho NumPy dos custos + flags de update no numba | 5.44 s → 3.62 s | 1.50x | Sim | 38013c8 |
| 8     | libgomp barrier residual + heap Python (~34% self) | `_grow_minimax_forest` portado integralmente para numba: matriz de pesos em 1 região prange + Dijkstra sequencial compilado (heap replicado operação a operação). Trade-off de memória: matriz W (n² × 8 B ≈ 200 MB p/ n=5000), documentado antes do commit | 3.62 s → 1.43 s | 2.53x | Sim | 8916640 |
| 9     | Memória: matriz W n² × 8 B (~200 MB p/ n=5000, ~3.2 GB p/ n=20k) | Fusão (Opção A): linha de pesos computada on-the-fly por nó extraído (`_weight_row`, região prange O(n)) dentro do `_minimax_core`; matriz W eliminada, memória O(n) | 1.43 s → 1.46 s (mediana de 3, 1.02x ≤ limiar de 3%); peak RSS fit: 1214 MB → 275 MB (n=5000) e 302 MB (n=20k, antes ~3.5 GB) | ~1.0x tempo, memória O(n²) → O(n) | Sim | b555f86 |
| 10    | Distâncias desperdiçadas: linha completa computa pesos de nós já settados que nunca podem melhorar (`max(cost_p, w) ≥ cost_p ≥ custo final de q` → strict `<` impossível) | `_weight_row_active`: lista de ativos (color != 2, ordem ascendente preservada) + prange só sobre não-settados; total de distâncias cai de n² para Σ(n−k) ≈ n²/2 ou menos | fit n=5000: 1.50 s → 1.33 s (1.13x); fit n=20000: 7.71 s → 5.64 s (1.37x); peak RSS n=5000: 275 MB → 236 MB | 1.13x (5k) / 1.37x (20k) | Sim | 3a5942c |

## Estado atual

> Atualizar ao final de cada ciclo: top frames de self-time e observações relevantes (trade-offs, abordagens que não compensaram, próximos candidatos).

- Estado após ciclo 8: predict ~0.16 s e fit ~1.3 s (ambos compilados e paralelos via numba).
- Ciclo 4 (revertido): pré-construir listas de `features`/`idx` + hoisting de `features_p`/`predicted_label_p` em `_grow_minimax_forest` → 12.70 s → 12.34 s (mediana de 3 runs, 2.8% < limiar de 3%). Abordagem não compensou o suficiente; revertida.
- Ciclo 5 (revertido): memoização de pesos de distância em array `(n, n)` dentro de `_grow_minimax_forest` → 12.70 s → 15.95 s (regressão de ~25%). Indexação escalar de array NumPy custa mais do que a chamada numba que evita. Revertida.
- Próximos candidatos: `_find_prototypes` (protótipos, ainda sequencial com distance_fn); reutilização do batch prange para o MST.
- Estado após ciclo 8: fit ~1.3 s (matriz de pesos + Dijkstra compilados em numba); predict ~0.16 s. Frames restantes no profile são o runtime OpenMP executando o cálculo O(n²) paralelizado (spin-wait produtivo do libgomp) e a própria matemática das distâncias — não há mais overhead removível de Python/interpreter identificado.
- Ciclo 9: loop reaberto para atacar o trade-off de memória documentado no ciclo 8 (matriz W). Benchmark de memória adicionado (peak RSS via `ru_maxrss`). `_pairwise_weights` removida; `_minimax_core` recebe `features` e computa a linha de pesos do nó extraído em uma região prange por passo (`_weight_row`), preservando heap, custos, preds e labels bit a bit. Overhead de barreira por nó extraído ficou dentro do limiar (1.02x). Baseline de memória medido antes: 1214 MB peak RSS (n=5000).
- Investigação GPU (2026-09-23, pós-ciclo 9): Arc integrado no WSL2 é utilizável (`/dev/dxg` + runtime Level Zero/OpenCL sem root; dpctl/dpnp/numba-dpex em venv dedicado), mas **não compensa** neste hardware: padrão row-serial do Dijkstra (1 nó → 1 linha de n distâncias) amortece mal o overhead de lançamento SYCL — linha dpnp no iGPU ~5.5 ms vs 244 µs no njit CPU (22x pior); bit-exact quebra pela ordem de soma do dpnp (diff máx 5.8e-11). Caminho GPU real exigiria dGPU + reestruturação em blocos (batch de várias linhas por lançamento). Registrado como investigação; nenhum ciclo gasto.

## Resumo final

> Preencher ao encerrar o loop: speedup acumulado (baseline → final) e lista de commits.

- Encerrado em 2026-09-22 pelo critério de parada: os frames ≥ 5% remanescentes no profile (libgomp ~34% combinado) são o runtime OpenMP executando o próprio cálculo O(n²) paralelizado — overhead de interpreter/Python eliminado.
- Speedup acumulado (baseline 20.40 s em dc48a7e → 1.43 s final, 5000 samples, mediana de 3): **14.3x**
- predict isolado: 11.35 s → 0.16 s (~70x); fit isolado: 9.04 s → ~1.3 s (~7x)
- Equivalência bit-exact: 15/15 casos em todos os ciclos; pytest 498 sempre verde.
- Commits: dc48a7e (ciclo 1), 84f7458 (ciclo 2), 1270936 (ciclo 3), 69edc0e (ciclo 4), 4d6972f (ciclo 5), 4431fb1 (ciclo 6), 38013c8 (ciclo 7), 8916640 (ciclo 8).
- Trade-off documentado: matriz de pesos n² × 8 B (~200 MB p/ n=5000) no fit (ciclo 8).
- Trade-off resolvido no ciclo 9: matriz W eliminada (memória O(n)); fit 1.46 s (1.02x), peak RSS 275 MB @ n=5000 e 302 MB @ n=20k. Equivalência bit-exact 15/15; pytest 498 verde.
