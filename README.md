# vLLM Sandbox

Я использую эту песочницу для изучения vLLM и Docker. [Графики](archive/figures/) и [Логи бенчмарков](archive/log/) доступны в архиве.

Хотел протестировать пять конфигураций для запуска модели с помощью vLLM в Docker-контейнерах:

1. Инференс на одном GPU.
2. Tensor параллелизм с использованием двух GPU.
3. Tensor параллелизм с использованием четырех GPU.
4. Pipeline параллелизм с использованием четырех GPU.
5. Data параллелизм с использованием четырех GPU.

## Настройки benchmark-а
Конфигурации 1 и 2 были тестовыми, результаты их запуска лежат в [архиве](archive/).

Для тестирования конфигураций 3, 4 и 5 я арендовал виртуальную машину с четырьмя GPU NVIDIA GeForce RTX 3080 (по 10 ГБ каждый) на платформе [immers.cloud](https://immers.cloud).

Во всех запусках использовались следующие настройки модели:

- `--max-model-len=5120`
- `max_new_tokens=4096`
- `reasoning_budget_tokens=3072`
- `do_sample=True`
- `temperature=1`
- `top_p=0.95`

В ходе тестирования benchmark отправлял до 4 запросов одновременно при использовании tensor и pipeline параллелизма, и до 16 запросов — при использовании data параллелизма.

Оценивал модели с помощью трех бенчмарков:

- **[AIME 2026](https://huggingface.co/datasets/MathArena/aime_2026)** проверяет навыки математического мышления на олимпиадных задачах, ответами к которым служат целые числа от 0 до 999. Было отправлено 30 запросов (без повторов).
- **[IFBench](https://github.com/allenai/IFBench)** оценивает, насколько точно модель следует явным инструкциям — например, требованиям к оформлению или ограничениям по количеству слов. Было отправлено 50 запросов.
- **[GPQA Diamond](https://huggingface.co/datasets/Idavidrein/gpqa)** проверяет способность к научному мышлению на уровне выпускников вузов с помощью вопросов с выбором ответа, составленных экспертами в области биологии, химии и физики. Было отправлено 50 запросов.


### Часть 3. Tensor параллелизм

**[Tensor parallelism](https://docs.vllm.ai/en/v0.34.0/configuration/optimization/#tensor-parallelism-tp)** распределяет веса и вычисления внутри слоя модели между несколькими GPU. Каждый GPU вычисляет часть выходных данных слоя, а в процессе обработки одного и того же запроса GPU обмениваются результатами. Количество поддерживаемых GPU зависит от возможности распределения голов механизма внимания (attention heads) модели. По количеству GPU кол-во голов нужно разбивать без остатка на кол-во GPU, т.е 2, 4, 8 GPU.

Результаты в тестах AIME и GPQA Diamond оказались низкими. В основном на это повлияло ограничение в 3072 токена на модели — в особенности сильно на Qwen3.5-9B. Дальнейшее тестирование с увеличенным лимитом токенов, сильно бы повлияло на результаты этих бенчмарков. 

Кроме того, на вариативность результатов при разных запусках влияет процесс выборки (sampling). При параметре `top_p=0.95` модель выбирает токены из числа наиболее вероятных, чья совокупная вероятность достигает 95% и более, что и дает небольшое расхождение в результатах.

![Tensor-parallel benchmark scores](<archive/figures/benchmark/3080 x4/tensor-parallel/Figure_1.png>)

В этих запусках общее время выполнения увеличивалось с ростом количества GPU. Одной из возможных причин этого является взаимодействие между GPU. Поскольку у одной видеокарты RTX 3080 (10 ГБ видеопамяти) было недостаточно VRAM для работы модели Qwen3.5-9B в формате BF16, запустил эту модель на четырех GPU, используя tensor параллелизм или pipeline параллелизм.

![Tensor-parallel benchmark times](<archive/figures/benchmark/3080 x4/tensor-parallel/Figure_2.png>)

### Part 4. Pipeline параллелизм

**[Pipeline parallelism](https://docs.vllm.ai/en/v0.34.0/configuration/optimization/#pipeline-parallelism-pp)** Модель разделяется на последовательные этапы, каждый из которых закрепляется за отдельным GPU. По мере прохождения запроса через модель каждый GPU обрабатывает «свои» слои и передает промежуточные результаты следующему GPU. При наличии нескольких параллельных запросов разные этапы могут одновременно обрабатывать разные запросы. Поскольку разделение происходит на уровне слоев, можно использовать любое количество GPU.

Результаты, полученные при использовании pipeline параллелизма, демонстрируют общую закономерность, схожую с результатами при использовании tensor параллелизма.

![Pipeline-parallel benchmark scores](<archive/figures/benchmark/3080 x4/pipeline-parallel/Figure_1.png>)

![Pipeline-parallel benchmark times](<archive/figures/benchmark/3080 x4/pipeline-parallel/Figure_2.png>)

### Сравнение времени выполнения tensor и pipeline параллелизма

![Tensor-vs-Pipeline-parallel benchmark scores](<archive/figures/benchmark/3080 x4/tensor-vs-pipeline/Figure_1.png>)

Графики показывают, что в моей конфигурации pipeline параллелизм работает быстрее tensor параллелизма.

![Tensor-vs-Pipeline-parallel benchmark times](<archive/figures/benchmark/3080 x4/tensor-vs-pipeline/Figure_2.png>)

### Part 5. Data parallelism

**[Data parallelism](https://docs.vllm.ai/en/v0.34.0/configuration/optimization/#data-parallelism-dp)** размещает полную копию модели на каждом GPU.  vLLM распределяет входящие запросы между репликами, и каждая реплика обрабатывает свой пакет данных независимо от других.  Это позволяет увеличить общую пропускную способность при одновременном поступлении нескольких запросов. 

При наличии одной реплики на каждый GPU каждая копия должна умещаться в 10 ГБ видеопамяти, что исключает тестирование Qwen3.5-9B в BF16. 

Как и в случае с tensor параллельными вычислениями, различия в результатах тестов могут быть связаны с выборкой токенов.

![Data-parallel benchmark scores](<archive/figures/benchmark/3080 x4/data-parallel/Figure_1.png>)

В этом прогоне четыре реплики Qwen3.5-2B дали почти линейное ускорение на AIME (4,02x) и ускорение в 3,53x на GPQA Diamond. На IFBench переход с одной реплики на две практически не изменил время (47 и 48 с), а четыре реплики сократили его до 32 с.

![Data-parallel benchmark times](<archive/figures/benchmark/3080 x4/data-parallel/Figure_2.png>)

### P.S. Running the benchmark on immers.cloud

I rented a VMs with RTX 2080 Ti x2, and RTX 3080 x4 GPUs from immers.cloud and connected from my local machine:

```bash
ssh -i ~/.ssh/test-123413-YukiTheKilla.pem \
  -o IdentitiesOnly=yes \
  ubuntu@195.208.95.146
```

On the VM, I ran the commands in `immers.cloud setup.txt`. I only needed the `transformers` library from `requirements.txt`. I downloaded the model with:

```bash
hf download Qwen/Qwen3.5-2B --local-dir models/Qwen/Qwen3.5-2B
```

From a separate terminal on my local machine, I opened an SSH tunnel to forward port `8000`. I kept this terminal open while running the benchmark:

```bash
ssh -i ~/.ssh/test-123413-YukiTheKilla.pem \
  -o IdentitiesOnly=yes \
  -o ExitOnForwardFailure=yes \
  -N \
  -L 127.0.0.1:8000:127.0.0.1:8000 \
  ubuntu@195.208.95.146
```

Back on the VM, I pulled the vLLM image:

```bash
sudo docker pull --platform=linux/amd64 vllm/vllm-openai:v0.34.0
```

I started vLLM with `sudo docker compose` using the YAML files in `docker/compose/`. Then I ran the benchmark on my pc:

```bash
venv/bin/python benchmark/bench_test.py
```

###### Container launch
sudo docker compose -f compose.___name___.yaml up -d --remove-orphans
###### API logs
sudo docker compose -f compose.___name___.yaml logs -f api #логи запуска api
###### Containers stop
sudo docker compose -f compose.___name___.yaml stop
##### Reconnect the API container to the Compose network
sudo docker network connect --alias api pipeline-parallel_default pipeline-parallel-api-1
