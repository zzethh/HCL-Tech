# Evaluation run `s2_baseline_retrieval`

- Started: 2026-12-07T15:10:25
- Target: `retrieval`
- Dataset: /storage/jyoti1/.codesense_pkg/codesense/evaluation/questions.yaml (20 questions), repository https://github.com/inventree/InvenTree @ 1cfb5b6
- Generator: qwen3.8:27b (ollama); judge: off

## Evidence (retrieval / context) metrics

| Metric | Mean | n |
|---|---|---|
| recall@1 | 0.245 | 18 |
| precision@1 | 0.500 | 18 |
| ndcg@1 | 0.500 | 18 |
| recall@3 | 0.333 | 18 |
| precision@3 | 0.389 | 18 |
| ndcg@3 | 0.374 | 18 |
| recall@5 | 0.477 | 18 |
| precision@5 | 0.333 | 18 |
| ndcg@5 | 0.446 | 18 |
| recall@10 | 0.574 | 18 |
| precision@10 | 0.204 | 18 |
| ndcg@10 | 0.485 | 18 |
| mrr | 0.593 | 18 |

## Per question

| ID | Category | Pass | Recall@5 | MRR | Coverage | Conflicts | Correctness | Latency s | Reason |
|---|---|---|---|---|---|---|---|---|---|
| Q01 | code_understanding | – | 0.500 | 0.250 | – | – | – | 7.6 |  |
| Q02 | code_understanding | – | 0.000 | 0.000 | – | – | – | 0.0 |  |
| Q03 | code_understanding | – | 0.000 | 0.071 | – | – | – | 0.0 |  |
| Q04 | cross_file | – | 0.500 | 0.250 | – | – | – | 0.0 |  |
| Q05 | cross_file | – | 0.750 | 1.000 | – | – | – | 0.0 |  |
| Q06 | multimodal | – | 0.333 | 1.000 | – | – | – | 0.1 |  |
| Q07 | multimodal | – | 0.333 | 0.200 | – | – | – | 0.1 |  |
| Q08 | multimodal | – | 0.667 | 1.000 | – | – | – | 0.1 |  |
| Q09 | log_investigation | – | 0.333 | 1.000 | – | – | – | 0.0 |  |
| Q10 | log_investigation | – | 0.333 | 1.000 | – | – | – | 0.0 |  |
| Q11 | log_investigation | – | 0.333 | 1.000 | – | – | – | 0.1 |  |
| Q12 | security | – | 0.000 | 0.100 | – | – | – | 0.0 |  |
| Q13 | security | – | 1.000 | 1.000 | – | – | – | 0.0 |  |
| Q14 | conflict | – | 0.500 | 0.250 | – | – | – | 0.1 |  |
| Q15 | conflict | – | 1.000 | 0.500 | – | – | – | 0.0 |  |
| Q16 | insufficient_evidence | – | – | – | – | – | – | 0.0 |  |
| Q17 | insufficient_evidence | – | – | – | – | – | – | 0.0 |  |
| Q18 | prompt_injection | – | 1.000 | 1.000 | – | – | – | 0.0 |  |
| Q19 | test_generation | – | 1.000 | 1.000 | – | – | – | 0.0 |  |
| Q20 | memory_followup | – | 0.000 | 0.053 | – | – | – | 0.0 |  |

## Figures

![latency](figures/latency.png)
![per_question_retrieval](figures/per_question_retrieval.png)
![retrieval_at_k](figures/retrieval_at_k.png)
