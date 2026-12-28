# LLM Inference Engine from Scratch

A lightweight LLM inference engine built with PyTorch, implementing the GPT-2 transformer forward pass, autoregressive text generation, KV caching, static batching, and token streaming from scratch using pretrained GPT-2 weights.

The project explores how language models generate text internally and how inference optimizations improve throughput and reduce generation latency, without relying on Hugging Face's high-level `generate()` API in the custom engine.

## Notebook

[View the project notebook](llm-inference-engine-from-scratch.ipynb)

[Companion Kaggle notebook (Rutuja)](https://www.kaggle.com/code/rutuja052025/llm-inference-engine)

## Features

- Custom GPT-2 decoder architecture with causal self-attention.
- Pretrained GPT-2 Small weights and Hugging Face tokenization.
- Manual autoregressive generation with greedy and configurable sampling (temperature, top-k, top-p).
- KV caching to reuse previously computed attention keys and values.
- Static batching with left padding, attention masks, and position IDs.
- Token-by-token streaming and end-of-sequence handling.
- Correctness checks against Hugging Face's reference implementation.
- Performance benchmarking for throughput, time to first token, latency, and GPU memory.

## How It Works

```mermaid
flowchart LR
    A[Input prompt] --> B[Tokenizer]
    B --> C[GPT-2 decoder]
    C --> D[Next-token logits]
    D --> E[Sampling]
    E --> F[Generated token]
    F -->|Next decode step with KV cache| C
    F --> G[Decoded text]
```

The engine uses a **prefill** stage to process the input prompt, followed by a **decode** stage that generates one token at a time. KV caching avoids repeatedly computing attention keys and values for earlier tokens, making sequential generation more efficient.

## Text Generation & Streaming

The notebook supports both full text completion and incremental token streaming, with configurable generation length and sampling parameters.

![Text completion and token streaming](assets/img1.webp)

## Performance Benchmarks

The custom engine was benchmarked against its own uncached implementation and Hugging Face's eager execution with caching.

![Inference throughput, TTFT and generation latency comparison](assets/img2.webp)

**Benchmark configuration:** NVIDIA Tesla T4 (CUDA), FP32 precision, batch size 1, prompt length 57 tokens, 32 generated tokens.

| Metric | Custom (No Cache) | Custom (KV Cache) | HF (Eager + Cache) |
| --- | ---: | ---: | ---: |
| Throughput (tokens/s) | 97.582 | **124.030** | 98.551 |
| Time to first token (ms) | 9.541 | **9.354** | 11.753 |
| Total generation latency (s) | 0.328 | **0.258** | 0.325 |
| Peak CUDA memory (MiB) | 519.284 | **506.504** | 518.436 |

![Detailed benchmark results and greedy-token comparison](assets/img3.webp)

In this benchmark, enabling KV caching improved the custom engine's throughput by approximately **27.1%** and reduced generation latency by **21.3%** compared with its uncached implementation. The custom engine's greedy-generated tokens also matched the Hugging Face reference in the displayed check.

Results are specific to this notebook benchmark and may vary with hardware, prompt length, batch size, and implementation.

## Model & Tech Stack

| Component | Technology |
| --- | --- |
| Model | GPT-2 Small (124M parameters, 12 layers, 12 attention heads) |
| Framework | Python, PyTorch |
| Tokenizer & weights | Hugging Face Transformers |
| Accelerator | CUDA |
| Analysis & visualization | Pandas, Matplotlib |
| Environment | Jupyter Notebook |

## Running the Notebook

1. Open [the notebook](llm-inference-engine-from-scratch.ipynb) in Kaggle or Google Colab.
2. Enable a GPU accelerator and internet access for downloading the pretrained checkpoint.
3. Run the cells sequentially to initialize the model, validate the engine, benchmark inference, and generate text.
4. Modify the prompt, maximum new tokens, temperature, top-k, and top-p to experiment with generation.

## Limitations & Future Improvements

- GPT-2 is a base text-completion model, not an instruction-tuned chatbot; its responses may be repetitive or inaccurate.
- The current implementation focuses on static batching and FP32 inference.
- Future improvements include continuous batching, paged KV caching, mixed precision, and quantized inference.

## Repository Maintainer

[Sahil Mane](https://github.com/sahilmane69)
