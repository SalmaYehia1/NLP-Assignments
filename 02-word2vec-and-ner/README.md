# Assignment 2 — Word2Vec and Named-Entity Recognition

[Notebook](assignment_2.ipynb) · [Experiment trials (PDF)](trials.pdf)

## Part 1: Word2Vec from scratch
- Cleaning, vocabulary building, **subsampling** of frequent words and encoding.
- **Skip-gram with negative sampling**: training pairs from a context window and a unigram^0.75 negative distribution.
- Trained for 40 epochs (loss 4.16 → 1.72); embeddings saved and tested with a **word-analogy** function (a − b + c).

## Part 2: NER on CoNLL-2003
Two approaches compared on the same test set:

1. **Feed-forward neural network** over a window of word embeddings.
2. **Hidden Markov Model** with transition and emission probabilities (Laplace smoothing, log space) and
   **Viterbi decoding**.

| Model | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---|---|---|---|
| Feed-forward NN | 57.7% | 0.294 | 0.606 | 0.352 |
| **HMM + Viterbi** | **90.2%** | **0.656** | **0.615** | **0.626** |

The HMM wins because it models the dependency between neighbouring tags (for example `B-PER` → `I-PER`),
which a per-token classifier cannot do.
