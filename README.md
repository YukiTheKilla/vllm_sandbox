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