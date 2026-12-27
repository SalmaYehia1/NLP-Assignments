# Assignment 3 — Neural Machine Translation (French → English)

[Notebook](assignment_3.ipynb)

Two sequence-to-sequence models built in **PyTorch** and trained on French–English sentence pairs with subword tokenizers.

## Part 1: Transformer
- Full encoder–decoder Transformer: multi-head self-attention, cross-attention, positional encoding, masking and
  teacher forcing.
- Checkpointing on the best validation loss (2.26 after 10 epochs), loss curves, and attention visualisation.

## Part 2: LSTM encoder–decoder with attention
- **LSTM cell implemented by hand** (with dropout), an encoder that builds contextual representations of the
  French sentence, **additive (Bahdanau) attention** and a decoder that predicts the next English word.
- Training with checkpoints (best validation loss 1.155), attention heat-maps and side-by-side translations.

## Decoding and evaluation
Greedy decoding vs **beam search (k = 4)**, scored with **sacreBLEU**:

| Model | BLEU (greedy) | BLEU (beam 4) |
|---|---|---|
| Transformer | 24.25 | 25.69 |
| **LSTM + additive attention** | **57.77** | **58.74** |

Beam search adds about 1–1.4 BLEU to both models. On this dataset and training budget the attention LSTM
learned much faster than the Transformer.
