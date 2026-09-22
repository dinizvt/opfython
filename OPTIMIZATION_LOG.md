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

## Estado atual

> Atualizar ao final de cada ciclo: top frames de self-time e observações relevantes (trade-offs, abordagens que não compensaram, próximos candidatos).

-

## Resumo final

> Preencher ao encerrar o loop: speedup acumulado (baseline → final) e lista de commits.
