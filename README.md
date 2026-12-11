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

### P.S. Запуск бенчмарка на immers.cloud

Я арендовал виртуальные машины с графическими процессорами RTX 2080 Ti x2 и RTX 3080 x4 на immers.cloud и подключился к ним со своего локального компьютера:

```bash
ssh -i ~/.ssh/test-123413-YukiTheKilla.pem \
  -o IdentitiesOnly=yes \
  ubuntu@195.208.95.146
```

На виртуальной машине выполнил команды из файла `immers.cloud setup.txt`. Мне понадобилась только библиотека `huggingface-hub` из файла `requirements.txt` для загрузки открытой модели. Модель я загрузил с помощью команды:

```bash
hf download Qwen/Qwen3.5-2B --local-dir models/Qwen/Qwen3.5-2B
```

С помощью отдельного терминала на локальном компьютере я открыл SSH-туннель для перенаправления порта `8000` с виртуальной машины на свой персональный компьютер. Этот терминал оставался открытым во время выполнения теста.

```bash
ssh -i ~/.ssh/test-123413-YukiTheKilla.pem \
  -o IdentitiesOnly=yes \
  -o ExitOnForwardFailure=yes \
  -N \
  -L 127.0.0.1:8000:127.0.0.1:8000 \
  ubuntu@195.208.95.146
```

На виртуальной машине я загрузил образ vLLM:

```bash
sudo docker pull --platform=linux/amd64 vllm/vllm-openai:v0.34.0
```

Запустил vLLM с помощью команды sudo docker compose, используя YAML-файлы из папки docker/compose/. 

###### Запуск контейнера
```bash
sudo docker compose -f docker/compose/___parallel type___/___name___.yaml up -d --remove-orphans
```
###### Вывод API логов 
```bash
sudo docker compose -f docker/compose/___parallel type___/___name___.yaml logs -f api #логи запуска api
```
###### Остановка контейнера
```bash
sudo docker compose -f docker/compose/___parallel type___/___name___.yaml stop
```

###### Переподключение API контейнера к Compose сети
```bash
sudo docker network connect --alias api __parallel type__default __parallel type__-api-1
```

Затем запустил bench_test на своем компьютере через docker контейнер, перед этим сохранив токен huggingface и собрав его образ через dockerfile.

```bash
export HF_TOKEN_PATH="$PWD/.hf_token"
hf auth login # Появится файл .hf_token и файл stored_tokens

sudo docker build --network=host -f docker/Dockerfile.bench -t vllm-bench .  

sudo docker run --rm \
            --network host \
            --user "$(id -u):$(id -g)" \
            -v "$PWD/log:/app/log" \
            -v "$PWD/figures:/app/figures" \
            -v "$PWD/.hf_token:/app/.hf_token:ro" \
            -e HF_TOKEN_PATH=/app/.hf_token \
            -e HF_HOME=/tmp/huggingface \
            vllm-bench
```
