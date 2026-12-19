# Raw results

One folder per experiment, named like its config in `configs/experiments/`. Each JSON holds one run (drafter × dataset × k for acceptance runs; one drafter for vLLM speed runs, with the generated texts). `summary.csv` has one line per acceptance run.

| Report section | Folders |
|---|---|
| §3.1 Public drafters, FR/EN gap | `e0_baselines_qwen3_4b` |
| §3.2 Draft-vocabulary coverage | `e1_coverage` |
| §3.3–3.4 Data size, FR/EN mix | `e2_*`, `e3_*` |
| §3.5 Vocabulary graft and ablation | `e4_*`, `e4b_*`, `abl_vocab03_*`, `abl_vocab07_*` |
| §3.7 Speed with vLLM 0.34 | `phase5_speed`, `phase5_speed_de` |
| §3.8 Unseen French tasks | `e5_tasks_qwen3_4b` |
| §3.9 German | `de1_*` |
| §3.10 Recent public drafters, vLLM 0.35 | `compare_qwen3_4b` |
| §3.11 Ministral-3-8B | `m1_eval`, `speed_m1`, `q0_ministral` |
| Tool test (French RAG) | `byod_rag` |
| Checks (evaluator, lossless, auxiliary layers) | `b1_*`, `diag_*`, `vllm_check`, `feasibility` |
| Prompt sets | `data` |
