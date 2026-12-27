# Natural Language Processing — Course Assignments

Four team assignments from the **Natural Language Processing** course (Spring 2026), Faculty of Engineering,
Alexandria University (Prof. Dr. Ayman Khalafallah). They go from classic statistical NLP to modern LLM alignment:
N-gram language models and classifiers built from scratch, word embeddings and sequence labelling,
attention-based neural machine translation, and post-training of LLMs with LoRA and DPO.

| # | Assignment | Main topics | Key result |
|---|---|---|---|
| 1 | [N-gram LM and text classification](01-ngram-lm-and-text-classification) | N-gram LM, Laplace smoothing, interpolation, Naive Bayes and Logistic Regression from scratch | Test perplexity **325.5** (interpolated); AG News accuracy **90.1%** (NB), **89.7%** (LR) |
| 2 | [Word2Vec and named-entity recognition](02-word2vec-and-ner) | Skip-gram with negative sampling, word analogies, NER with a feed-forward network and an HMM + Viterbi | HMM NER accuracy **90.2%** vs **57.7%** for the feed-forward network |
| 3 | [Neural machine translation](03-neural-machine-translation) | French → English with a Transformer and an LSTM encoder-decoder with additive attention; greedy vs beam search | BLEU **58.7** (LSTM + attention, beam 4); **25.7** (Transformer) |
| 4 | [LLM post-training](04-llm-post-training) | Full fine-tuning, Q-LoRA supervised fine-tuning, Direct Preference Optimization | Qwen2-1.5B-Instruct tuned for Python code (SFT) and aligned with DPO |

## Tech stack
Python · NumPy · scikit-learn · TensorFlow/Keras · PyTorch · Hugging Face Transformers, Datasets, PEFT and TRL ·
bitsandbytes (4-bit NF4) · sacreBLEU · Matplotlib · Google Colab (GPU)

## Running the notebooks
Each folder has one notebook that runs top to bottom in Google Colab (assignments 3 and 4 need a GPU).
Datasets are downloaded from the Hugging Face Hub inside the notebooks.

## Team
Salma Yehia · Rawan Ibrahim · Jana Ghoneim · Nourhan Ramadan
