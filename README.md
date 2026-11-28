# data-processing

Data processing pipeline for our lecture wiki. Raw lecture material is processed into three databases.

## Pipeline

| # | Database | Contents | Format |
|---|----------|----------|--------|
| 1 | **Raw DB** | Original lecture PDFs, stored unchanged | `.pdf` |
| 2 | **Summary DB** | Detailed lecture summaries generated with LangChain. Technical details and scientific accuracy come first; the summaries condense the material but don't simplify it. | `.md` |
| 3 | **Graph DB** | Concept graph built with LangChain from the summaries, mapping lecture contents onto broader computer science topics as a tree/graph | graph database |

```
Lecture PDFs ──► (1) Raw DB (.pdf) ──LangChain──► (2) Summary DB (.md) ──LangChain──► (3) Graph DB (concept graph)
                                    summarize                           conceptualize
```

## Example

A machine learning lecture PDF is stored in the Raw DB (1), summarized with LangChain into `.md` files in the Summary DB (2), and then conceptualized with LangChain into the Graph DB (3). The graph follows the wiki's structure (`ML-resources/content/tree.txt`):

```
Machine Learning
├── Classical Methods
│   ├── k-Nearest Neighbors
│   ├── Decision Tree
│   │   └── Ensemble Methods ── Random Forest, Boosting
│   ├── Linear Regression ── Basis Function Regression, Ridge & Lasso, Bayesian Linear Regression
│   ├── Linear Classifiers
│   │   ├── Perceptron
│   │   ├── Logistic Regression ── Softmax Regression
│   │   ├── Linear Discriminant Analysis
│   │   ├── Naive Bayes
│   │   └── Support Vector Machine ── Kernel SVM
│   ├── Probabilistic Sequence Models ── n-gram Language Model, Hidden Markov Model
│   ├── Clustering ── k-Means, Gaussian Mixture Model
│   └── Dimensionality Reduction ── PCA, Matrix Factorization, t-SNE & UMAP
├── Neural Networks
│   ├── Multi-Layer Perceptron
│   ├── Word Embeddings
│   ├── Convolutional Neural Network
│   │   ├── Classic CNN Architectures
│   │   ├── ResNet & DenseNet
│   │   └── Fully Convolutional Network ── U-Net
│   ├── Recurrent Neural Network ── LSTM & GRU, Seq2Seq
│   ├── State Space Model ── Mamba
│   ├── Graph Neural Network ── GCN, Graph Attention Network
│   ├── Transformer
│   │   ├── Encoder-only ── BERT, ESM & ProtBERT
│   │   ├── Decoder-only (LLMs) ── GPT, Llama, Claude
│   │   ├── Encoder–Decoder ── T5 ── ProtT5
│   │   └── Vision Transformer
│   ├── Contrastive Learning
│   └── Generative Models
│       ├── Autoencoder ── Variational Autoencoder, Masked Autoencoder
│       ├── Generative Adversarial Network
│       └── Diffusion Model
└── Reinforcement Learning
    ├── Q-Learning
    ├── Policy Gradient
    └── Deep Reinforcement Learning ── DQN, PPO

Concepts (shared across models)
├── Learning Paradigms ── Supervised, Unsupervised, Self-supervised, Semi-supervised
├── Math & Inference ── Math Foundations, Probability Distributions, Probabilistic Inference,
│                       Decision Boundaries, Glossary & Notation
├── Optimization ── Convex Optimization, Gradient Descent & Optimizers, Backpropagation
├── Loss Functions ── Squared & Absolute Error, Cross-Entropy, Hinge Loss, KL Divergence & ELBO,
│                     Adversarial Loss, Contrastive Loss
├── Building Blocks ── Activation Functions, Normalization, Residual Connections, Attention,
│                      Tokenization & Embeddings
├── Training & Generalization ── Weight Initialization, Regularization, Bias–Variance & Overfitting,
│                                Data Splits & Evaluation, Training in Practice, Transfer Learning & Fine-Tuning
├── Working with LLMs ── Decoding & Sampling, Parameter-Efficient Fine-Tuning,
│                        Instruction & Preference Tuning, Retrieval-Augmented Generation, LLM Agents
├── Trustworthy ML ── Explainability, Uncertainty, Adversarial Examples, Fairness & Bias,
│                     Privacy & Federated Learning
└── Other ── Case Studies
```

Models are also tagged by task (classification, regression, segmentation, ...) and by data type (tabular, images, text, ...), and related models are linked across branches (e.g. PCA → Autoencoder).

## Local data

`mock-data/` holds local sample lecture material for development. It is gitignored and not committed.
