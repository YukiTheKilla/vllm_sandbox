# vLLM Sandbox

Small personal sandbox to learn everything related to vLLM and Docker.

It is 4 possible configurations of vllm model launch that I want to test with Docker and vLLM: 
1. No container solo model vllm launch.
2. Container solo model vllm launch.
3. Container sharded model vllm launch with 2 gpu.
4. Container sharded model vllm launch with 2 gpu when gpu is on the diff PC. (optional)

#### No container solo model vllm launch command:
```fish
vllm serve ./models/Qwen/Qwen3.5-2B \
  --served-model-name=Qwen/Qwen3.5-2B \
  --max-model-len=5120 \
  --max-num-seqs=4 \
  --tensor-parallel-size=1 \
  --gpu-memory-utilization=0.90 \
  --language-model-only \
  --port 8081
```

###### Container launch
sudo docker compose -f compose.___name___.yaml up -d --remove-orphans
###### API logs
sudo docker compose -f compose.___name___.yaml logs -f api #логи запуска api
###### Containers stop
sudo docker compose -f compose.___name___.yaml stop

### P.S. Running the benchmark on immers.cloud

I rented a VM with two RTX 2080 Ti GPUs from immers.cloud and connected from my local machine:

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

I started vLLM with `sudo docker compose` using the YAML files in `docker/compose/`. Then I ran the benchmark:

```bash
venv/bin/python benchmark/bench_test.py
```