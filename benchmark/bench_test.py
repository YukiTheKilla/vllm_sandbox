"""Запуск моделей на бенчмарках: HLE, GPQA Diamond, Aime, IFBench. (Squad запускается тут jupyter/stage3_squad_bench.ipynb)"""

from functools import partial

import bench

#NOTE: Cписок моделей
#Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS

#NOTE: Соответствующие функции запуска
# $strata launch --family qwen --model IQ2_XS --port 8081 --parallel 8 --context 5k

# Пример вычисления параметров
# reasoning_budget_tokens = 3072 (in llama.cpp or include the function opeanai_model_generate_single_answer)
# max_new_tokens = reasoning_budget_tokens + 1024 = 4096
# prompt_tokens = 1024
# max_context_window = max_new_tokens + prompt_tokens = 4096 + 1024 = 5120
# -c for llama.cpp = workers * max_context_window = 1 * 5120 = 5120
# strata context is for each worker only => 5120 = 5k

#NOTE: Тут важно поменять модель
model_name = "Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS"

generate = partial(
    bench.opeanai_model_generate_single_answer,
    model_name=model_name,
    max_new_tokens=4096,
    reasoning_budget_tokens=3072,
    do_sample=True,
    temperature=1,
    top_p=0.95,
)

if __name__ == "__main__":
    runs = (
        (bench.run_ifbench, f"log/model_answers/ifbench/{model_name}.jsonl"),
        (bench.run_gpqa_diamond, f"log/model_answers/gpqa_diamond/{model_name}.jsonl"),
        (bench.run_aime, f"log/model_answers/aime/{model_name}.jsonl"),
    )
    for run, path in runs:
        score, elapsed = run(generate, responses_path=path, workers=1, limit=5)
        bench.append_time_spend(path, elapsed)
        print(f"[INFO] | {model_name} | {score:.1f} | {elapsed:.0f} sec")
    
    bench.bench_summary(log_dir="log/model_answers", save_plot="benchmark/figures/results") # Для создания графиков GPQA Diamond, Aime, IFBench.