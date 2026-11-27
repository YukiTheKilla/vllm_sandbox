##### При запуске используется корневая папка vllm_sandbox
- Для запуска бенчмарков HLE, GPQA Diamond, Aime, IFBench используйте _benchmark/bench_test.py_
- Графики хранятся тут _benchmark/figures/results/_, получить их можно через вызов __bench.bench_summary()__

Все логи запусков хранятся в _log/model_answers/_ в таком формате:
    _\{Название бенчмарка/\}\_\{название модели\}.jsonl_\

