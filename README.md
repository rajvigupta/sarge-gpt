# sarge-gpt a small GPT built from scratch

A ~1.6M-parameter GPT-style language model written in PyTorch and trained on the
[SciQ](https://huggingface.co/datasets/allenai/sciq) science question dataset.

- Causal multi-head self-attention and transformer blocks, written from scratch
- Byte-level BPE tokenizer (3,000 tokens) trained on the SciQ training split
- Loss computed on answer tokens only
- 4 layers, 4 heads, 128-dim embeddings, context length 256

## Run
```bash
pip install -r requirements.txt
python train.py
python chat.py
```

## Results (original notebook run, Tesla T4)
| Step | Train loss | Validation loss |
|---|---|---|
| 0 | 8.02 | 8.02 |
| 3750 (best validation) | 2.62 | 3.66 |
| 4999 (final) | 2.13 | 3.85 |
