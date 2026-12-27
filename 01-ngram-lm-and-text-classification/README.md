# Assignment 1 — N-gram Language Model and Text Classification

[Notebook](assignment_1.ipynb) · [Report (PDF)](report.pdf)

## Part 1: N-gram language model (WikiText-2)
- Preprocessing: tokenization, lowercasing, punctuation removal, vocabulary with `<UNK>` (best size 8,000, chosen on the validation set).
- Unigram, bigram and trigram models with **Laplace smoothing**, plus **linear interpolation** with λ tuned on validation data.
- Evaluation with perplexity, model saving and a text-generation function to compare the models.

| Model | Test perplexity |
|---|---|
| Unigram | 481.0 |
| Bigram | 309.3 |
| Trigram | 1,411.5 |
| **Interpolated** (λ = 0.3, 0.5, 0.2) | **325.5** |

The trigram alone is worst because most trigrams are unseen (data sparsity); interpolation fixes this by backing
off to the bigram and unigram estimates.

## Part 2: Text classification (AG News, 4 classes)
- **Naive Bayes** and **Logistic Regression** (softmax, mini-batch gradient descent) implemented **from scratch** in NumPy.
- Compared with scikit-learn, with a confusion matrix and per-class precision, recall and F1.

| Model | Accuracy |
|---|---|
| Naive Bayes (ours) | **90.14%** |
| Naive Bayes (scikit-learn) | 90.20% |
| Logistic Regression (ours) | **89.68%** (macro F1 0.897) |
| Logistic Regression (scikit-learn) | 89.64% |

Both from-scratch models match the library versions.
