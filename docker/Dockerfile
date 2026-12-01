FROM vllm/vllm-openai:v0.34.0

ENTRYPOINT ["vllm", "serve"]

CMD ["/model", "--served-model-name", "Qwen/Qwen3.5-0.8B", "--max-model-len", "5120"]
