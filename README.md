# Personalized Topic Modeling Using User-Aware Latent Dirichlet Allocation

A machine learning and natural language processing project that extends traditional Latent Dirichlet Allocation (LDA) by incorporating user-aware personalization into topic modeling.

This project demonstrates how user preferences and document-topic distributions can be combined to create personalized topic representations for different user groups.

---

## Features

- Topic modeling using Latent Dirichlet Allocation (LDA)
- Personalized topic distributions using user-aware profiles
- Text preprocessing with tokenization, stopword removal, and lemmatization
- Topic coherence evaluation
- Dataset visualization using:
  - Word Clouds
  - t-SNE embeddings
  - Heatmaps
  - Distribution plots
- Personalized discriminative topic word extraction

---

## Dataset

The project uses the **20 Newsgroups Dataset** loaded from Hugging Face:

- Dataset: `SetFit/20_newsgroups`
- Categories: 20 different discussion topics

---

## Methodology

### 1. Data Preprocessing

The text data undergoes:

- Lowercasing
- Tokenization
- Stopword removal
- Lemmatization
- TF-IDF vectorization

### 2. Topic Modeling

Latent Dirichlet Allocation (LDA) is used to discover latent semantic topics from documents.

### 3. User-Aware Personalization

Each category is treated as a user profile.

The personalized topic distribution is computed as:

```math
P_{personalized} = \alpha \times P_{document} + (1 - \alpha) \times P_{user}
