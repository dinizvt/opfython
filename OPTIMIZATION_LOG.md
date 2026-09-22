# OPTIMIZATION_LOG.md

Registro vivo das iterações do protocolo definido em [OPTIMIZATION_LOOP.md](OPTIMIZATION_LOOP.md).
Preencher a cada ciclo. Nenhuma entrada abaixo deve ser apagada — otimizações revertidas também são resultados.

## Baseline

> Preencher na Fase 0 (primeira iteração). Sem esta seção preenchida, nenhum ciclo pode iniciar.

- Data: 2026-09-22
- Commit de partida: 10c58ec (2.0.2 release)
- Benchmark de referência: `scripts/semi_supervised_benchmark.py --n-samples 2000` (200 rotulados + 1800 não rotulados, 20 features, 3 classes, seed=42); 3 runs, mediana
- Tempo fit (mediana de 3 runs): 2.97 s
- Tempo predict (mediana de 3 runs): 3.00 s
- Tempo total fit+predict (mediana): 6.00 s
- Profile (py-spy raw, top self-time):
  1. `ufunc_generic_fastcall` (numpy) — 6.33% (overhead de ufuncs escalares: `np.maximum`/`np.minimum` em loops quentes)
  2. `predict` (opfython/models/supervised.py:190) — 4.88%
  3. `PyArray_NewFromDescr_int` (numpy) — 3.62% (alocação de resultados escalares de ufunc)

## Ciclos

| Ciclo | Hotspot atacado (self-time) | Otimização | Tempo antes → depois | Speedup | Commitado? | Hash |
| ----- | --------------------------- | ---------- | -------------------- | ------- | ---------- | ---- |
| 1     |                             |            |                      |         |            |      |

## Estado atual

> Atualizar ao final de cada ciclo: top frames de self-time e observações relevantes (trade-offs, abordagens que não compensaram, próximos candidatos).

-

## Resumo final

> Preencher ao encerrar o loop: speedup acumulado (baseline → final) e lista de commits.
