# LLM Inference Engine from Scratch

A lightweight GPT-2 inference engine implemented from scratch using PyTorch, designed to explore how language models generate text and how inference can be optimized through KV caching and batched decoding.

The project is implemented entirely in a Kaggle notebook, using pretrained GPT-2 weights without relying on Hugging Face's built-in generation pipeline.

## Kaggle Notebook

[![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/code/rutuja052025/llm-inference-engine)

## Features

- Custom GPT-2 transformer architecture with causal multi-head self-attention.
- Pretrained weight loading and numerical comparison against Hugging Face GPT-2.
- Autoregressive token generation with greedy, temperature, top-k and top-p sampling.
- KV cache for efficient incremental decoding.
- Static batch inference with variable-length prompts and attention masking.
- Inference benchmarking for latency, throughput and cache memory.
- Interactive text completion and token-by-token streaming.

## Architecture

```mermaid
flowchart TD
    A[Input Prompt] --> B[GPT-2 Tokenizer]
    B --> C[Token and Position Embeddings]
    C --> D[Transformer Decoder Blocks]
    D --> E[Language Model Head]
    E --> F[Token Sampling]
    F --> G[Generated Token]
    G --> H{Stop?}
    H -->|No| I[KV Cache and Incremental Decoding]
    I --> D
    H -->|Yes| J[Text Output]
```

<!-- Add your text-generation screenshot here: ![Text Generation](assets/img1.png) -->

## Inference Optimization

The engine supports two decoding modes:

- **Without KV cache:** Recomputes the transformer representations for the entire sequence at each generation step.
- **With KV cache:** Reuses previously computed keys and values, processing only the newest token during incremental decoding.

The notebook compares time to first token, total generation latency, tokens per second and KV cache memory under controlled inference settings.

<!-- Add your benchmark screenshot here: ![Benchmark Results](assets/img2.png) -->

## Correctness Testing

The notebook includes checks for pretrained logit parity, causal masking, cached versus uncached decoding, left-padded batch generation and EOS handling.

<!-- Add your test results here: ![Correctness Tests](assets/img3.png) -->

## Tech Stack

- Python
- PyTorch
- Hugging Face Transformers (tokenizer, pretrained checkpoint and reference testing)
- Pandas and Matplotlib
- Kaggle Notebooks

## Run on Kaggle

1. Open the Kaggle notebook using the link above.
2. Enable a GPU accelerator if available.
3. Run the notebook cells sequentially to load the pretrained GPT-2 weights, execute inference and run the benchmarks.
4. Modify the prompt and sampling parameters to experiment with text generation.

## Limitations

The implementation targets GPT-2 Small (124M parameters) and uses static batching and a concatenated KV cache. It is an educational inference runtime, not a production-grade serving engine or an instruction-tuned chatbot.

---

Developed by **Rutuja**.
