# OPTIMIZATION_LOOP.md

Protocolo de otimização de performance para os modelos OPF deste repositório (`opfython`).

**Papel do agente:** você é responsável por decidir e implementar as otimizações, uma por iteração, seguindo estritamente este protocolo. Nenhuma otimização está pré-prescrita aqui — a técnica de cada ciclo é escolhida por você com base no profile medido.

**Objetivo:** acelerar `fit`/`predict` dos modelos OPF **sem alterar nenhum resultado**: saída pós-fix deve ser idêntica bit a bit à pré-fix.

**Ambiente já pronto:**
- Virtualenv: `.venv/` (Python ≥ 3.11, numba, numpy, scikit-learn, scipy, pytest)
- Profiler: `~/.local/bin/py-spy` (sampling, use `--format raw` e `--native`)
- Benchmark existente: `scripts/semi_supervised_benchmark.py`

---

## Fase 0 — Preparação (executar uma única vez)

1. **Criar harness de equivalência** em `scripts/equivalence_check.py`:
   - Gerar casos fixos e determinísticos (seeds fixas via `sklearn.datasets.make_classification` ou dados sintéticos pequenos), cobrindo no mínimo:
     - 3 seeds distintas com múltiplas classes
     - Caso de borda: exatamente **1 amostra rotulada** (semi-supervisionado)
     - Caminho com `pre_computed_distance` (matriz de distâncias em arquivo)
     - Caminho com `I_train`/`I_val` customizado (índices da matriz de distâncias)
   - Para cada caso, rodar `fit` + `predict` em `SupervisedOPF`, `SemiSupervisedOPF` e, quando aplicável, `UnsupervisedOPF`/`KNNSupervisedOPF`
   - Salvar estado completo **bit-exact** em `golden/<caso>.npz`: `label`, `predicted_label`, `pred`, `cost`, `cluster_label`, `status`, `idx_nodes` de todos os nós do subgraph + `preds` retornados pelo predict
   - Flag `--generate` (grava golden) e `--compare` (re-executa e compara com igualdade **exata**: ints com `==`, floats com `np.array_equal` — sem tolerância)
   - Qualquer divergência → reportar caso, campo e índice, e falhar com exit code ≠ 0
2. **Rodar a suíte de testes** (`pytest`) e confirmar que está verde. Ela é o porteiro de todo ciclo.
3. **Definir o benchmark de referência**: dataset fixo pequeno (suficiente para `fit` levar ~2–5s) e protocolo de medição: ≥ 3 runs, reportar mediana. Registrar os tempos na Fase 1.
4. **Criar `OPTIMIZATION_LOG.md`** a partir do template contido nele, já preenchendo a seção "Baseline" com os resultados da primeira medição/profile.

---

## Loop de otimização (uma otimização por iteração)

Repetir até nenhum frame atingir ≥ 5% de self-time no profile ou até esgotar o orçamento de ciclos:

1. **Profilear**: rodar o benchmark sob `py-spy record --format raw --native` e computar self-time/total por função (ex.: parsing do `profile.raw`). Documentar o top de hotspots em `OPTIMIZATION_LOG.md` (seção "Estado atual").
2. **Decidir**: identificar o hotspot nº 1 e escolher a otimização. Critérios:
   - Atacar **somente** o hotspot escolhido neste ciclo
   - Menor mudança possível que o ataque
   - Não alterar API pública, assinaturas, semântica de resultados, nem introduzir RNG
3. **Implementar** a mudança.
4. **Validar equivalência** (obrigatório, nesta ordem):
   - `.venv/bin/python scripts/equivalence_check.py --compare` → bit-exact em todos os casos
   - `pytest` verde
   - Qualquer divergência → `git checkout -- .` (reverter tudo) e voltar ao passo 2
5. **Medir ganho**: re-executar o benchmark de referência (≥ 3 runs, mediana). **Commitar somente se speedup ≥ 3%** no tempo total (fit+predict). Caso contrário, reverter e registrar no log que a abordagem não compensou (isso também é resultado).
6. **Commitar** (se aprovado): um commit por otimização, mensagem contendo:
   - Otimização implementada (o quê e onde)
   - Tempo antes → depois (mediana de 3 runs)
   - Evidência: hotspot atacado e novo self-time
7. **Documentar**: atualizar `OPTIMIZATION_LOG.md` (tabela de ciclos + estado atual) — pode entrar no mesmo commit.
8. Voltar ao passo 1.

---

## Guardrails

- **Uma otimização por commit.** Não misture melhorias independentes.
- **Resultados idênticos bit a bit** pré→pós: mesma ordem de operações de ponto flutuante ou transformação que comprovadamente preserva os floats (verificado pelo harness).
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

Ao terminar, registrar em `OPTIMIZATION_LOG.md` o resumo final: speedup acumulado (baseline → estado final) e lista de commits.
