# OPTIMIZATION_LOOP_DADOS.md

Protocolo de otimização de performance para os modelos OPF deste repositório (`opfython`), usando **os datasets e as predições reais** do projeto `semi-supervised-ids` como critério, em vez dos dados sintéticos de [OPTIMIZATION_LOOP.md](OPTIMIZATION_LOOP.md).

**Papel do agente:** você é responsável por decidir e implementar as otimizações, uma por iteração, seguindo estritamente este protocolo. Nenhuma otimização está pré-prescrita aqui — a técnica de cada ciclo é escolhida por você com base no profile medido. **Não invente tarefas paralelas: o objetivo é acelerar `fit`/`predict` neste repositório, e nada além disso.**

**Objetivo:** acelerar `fit`/`predict` **sem alterar nenhuma predição**. A saída pós-fix deve ser idêntica bit a bit à pré-fix.

**Ambiente já pronto:**
- Virtualenv: `.venv/` (Python ≥ 3.11, numba, numpy, scikit-learn, scipy, pytest)
- Profiler: `~/.local/bin/py-spy` (sampling, use `--format raw` e `--native`)
- Benchmark: `scripts/benchmark_dados.py` (dados reais, mede `fit` e `predict` separadamente)
- Equivalência: `scripts/equivalence_check_dados.py` (compara com as predições reais gravadas em disco)

### Carga da máquina e tempo esperado

Esta máquina tem 8 cores e o numba usa todas elas (`numba.get_num_threads() == 8`). Portanto um único processo em background contamination as medições: um run órfão de benchmark já chegou a inflar `fit` de 4.5s para 90s (~20x) sem nenhuma mudança de código.

**Antes de medir, verifique a carga:**

```sh
cat /proc/loadavg          # o primeiro número é a média de 1 min
pgrep -af benchmark_dados  # não pode haver outro benchmark rodando
```

Se a média de 1 min estiver acima de ~1.5, ou houver outro `benchmark_dados` em execução, **espere ou mate o processo** antes de medir.

**Tempos esperados com a máquina ociosa** (medidos em 2026-09-29, nsl-kdd binary, fraction 0.05, mediana de 3 runs):

| modelo | fit | predict | total | peak RSS |
| --- | --- | --- | --- | --- |
| `opf` | ~4.5–5.2 s | ~0.9 s | ~5.4–6.0 s | ~255 MB |
| `opf-semi` (`--limit-unlabeled 20000`) | ~12.8–14.7 s | ~3.2 s | ~16.0–18.0 s | ~285 MB |

**Se a sua medição sair mais que ~2x acima disto, suspeite de contenção antes de concluir que regrideu ou que ganhou.** Repita a medição em máquina ociosa e nunca registre no log um número contaminado — nem como regressão, nem como ganho.

---

## Fase 0 — Preparação (executar uma única vez)

1. **Criar harness de equivalência** em `scripts/equivalence_check_dados.py`:
   - Usar o cache produzido por `scripts/benchmark_dados.py` (`scripts/.cache_dados/*.npz`) para obter as features reais do projeto `semi-supervised-ids`
   - Para cada dataset real e para `SupervisedOPF` e `SemiSupervisedOPF`, rodar `fit` + `predict` e comparar a saída com as predições reais gravadas em `/home/vitor/tcc/results/<dataset>/<task>/<model>/labeled_<frac>/y_pred.csv` (e também `classification_report.txt` e `results_summary.csv`)
   - Flag `--generate` (grava golden) e `--compare` (re-executa e compara com igualdade **exata**: ints com `==`, floats com `np.array_equal` — sem tolerância)
   - Qualquer divergência → reportar dataset, fração, modelo, campo e índice, e falhar com exit code ≠ 0
2. **Rodar a suíte de testes** (`pytest`) e confirmar que está verde. Ela é o porteiro de todo ciclo.
3. **Benchmark de referência** — usar estes comandos, sem variação:
   - `SupervisedOPF`: `./.venv/bin/python scripts/benchmark_dados.py --model opf --fraction 0.05`
   - `SemiSupervisedOPF`: `./.venv/bin/python scripts/benchmark_dados.py --model opf-semi --fraction 0.05 --limit-unlabeled 20000`
   - Mediana de 3 runs (default do script). Registrar `fit` e `predict` na Fase 1.
4. **Criar `OPTIMIZATION_LOG_DADOS.md`** a partir do template contido nele, preenchendo a seção "Baseline" com os tempos e o profile.

---

## Loop de otimização (uma otimização por iteração)

Repetir até nenhum frame atingir ≥ 5% de self-time no profile ou até esgotar o orçamento de ciclos:

1. **Profilear**: rodar o benchmark de referência sob `py-spy record --format raw --native` e computar self-time/total por função. Documentar o top de hotspots em `OPTIMIZATION_LOG_DADOS.md` (seção "Estado atual").
2. **Decidir**: identificar o hotspot nº 1 e escolher a otimização. Critérios:
   - Atacar **somente** o hotspot escolhido neste ciclo
   - Menor mudança possível que o ataque
   - Não alterar API pública, assinaturas, semântica de resultados, nem introduzir RNG
3. **Implementar** a mudança neste repositório (`opfython`).
4. **Validar equivalência** (obrigatório, nesta ordem):
   - `./.venv/bin/python scripts/equivalence_check_dados.py --compare` → coincide bit a bit com as predições reais em todos os casos
   - `pytest` verde
   - Qualquer divergência → `git checkout -- .` (reverter tudo) e voltar ao passo 2
5. **Medir ganho**: re-executar o benchmark de referência (mediana de 3). **Commitar somente se speedup ≥ 3%** no tempo total (fit+predict). Caso contrário, reverter e registrar no log que a abordagem não compensou (isso também é resultado).
6. **Commitar** (se aprovado): um commit por otimização, mensagem contendo:
   - Otimização implementada (o quê e onde)
   - Tempo antes → depois (mediana de 3 runs)
   - Evidência: hotspot atacado e novo self-time
7. **Documentar**: atualizar `OPTIMIZATION_LOG_DADOS.md` (tabela de ciclos + estado atual) — pode entrar no mesmo commit.
8. Voltar ao passo 1.

---

## Guardrails

- **Uma otimização por commit.** Não misture melhorias independentes.
- **Escopo: só a implementação interna do `opfython`.** Otimizar o pipeline, a carga de dados ou a orquestração do projeto `semi-supervised-ids` **não faz parte deste loop**. Não leia nem altere esse repositório além de consumir o cache `.npz` e os `y_pred.csv` de referência.
- **Predições idênticas bit a bit** pré→pós: mesma ordem de operações de ponto flutuante ou transformação que comprovadamente preserva os floats (verificado pelo harness).
- **Nunca registrar tempo medido com contenção.** Confira `/proc/loadavg` e `pgrep -af benchmark_dados` antes e depois de cada medição; compare com os tempos esperados da seção "Carga da máquina e tempo esperado". Um ganho ou regressão obtido com a máquina ocupada é inválido.
- **Sem mudanças de API**: assinaturas públicas, nomes e comportamento observável inalterados.
- **Sem RNG** além do já existente.
- **Nada está prescrito**: vetorização, numba, reestruturação de loops, estruturas de dados, memoização etc. — tudo é decidido por você, ciclo a ciclo, a partir do profile.
- Se uma otimização exigir trade-off (ex.: mais memória), documente no log antes de commitar.
- Reverter é sempre aceitável; commitar regressão ou mudança de resultado, nunca.

---

## Critério de parada

O loop termina quando:
- Nenhum frame individual ≥ 5% de self-time no profile (restante é ruído distribuído), **ou**
- O orçamento de ciclos definido com o usuário se esgota.

Ao terminar, registrar em `OPTIMIZATION_LOG_DADOS.md` o resumo final: speedup acumulado (baseline → estado final) e lista de commits.
