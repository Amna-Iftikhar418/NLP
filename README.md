# NLP Fundamentals to Advanced — Complete Notebook

A comprehensive, hands-on Jupyter notebook covering **Natural Language Processing** from core concepts to production-ready pipelines, built and run on Google Colab.

---

## What's Inside

| # | Topic | Libraries Used |
|---|-------|---------------|
| 1 | Tokenization | NLTK |
| 2 | Part-of-Speech (POS) Tagging | spaCy |
| 3 | Named Entity Recognition (NER) | spaCy |
| 4 | Sentiment Analysis | TextBlob, VADER, Hugging Face |
| 5 | Text Classification | Hugging Face Transformers |
| 6 | Text Preprocessing (stopwords, lemmatization) | spaCy, NLTK |
| 7 | Bag of Words + Spam Detection | scikit-learn, Naive Bayes |
| 8 | TF-IDF Vectorization + Cosine Similarity | scikit-learn |
| 9 | N-grams & Collocations | NLTK |
| 10 | BERT Embeddings | Hugging Face Transformers |
| 11 | Bigram vs Neural Language Model | NLTK, Hugging Face |
| 12 | Extractive Summarization (TF-IDF & TextRank) | scikit-learn, NetworkX |
| 13 | Semantic Similarity Search | SentenceTransformers |
| 14 | Classification Metrics (Precision, Recall, F1) | scikit-learn |
| 15 | Fake News Detection | scikit-learn, Logistic Regression |
| 16 | Audio Transcription | OpenAI Whisper |
| 17 | Keyword Extraction (KeyBERT, YAKE, RAKE) | KeyBERT, YAKE, RAKE-NLTK |
| 18 | Full Audio NLP Pipeline | Whisper + spaCy + Transformers + KeyBERT |

---

## Highlights

### Core NLP Techniques
- **Tokenization** — split text into sentences and words using NLTK `punkt`
- **POS Tagging** — label each token with its grammatical role using spaCy
- **NER** — extract entities like people, organizations, and locations
- **Lemmatization** — reduce words to their base form; compare against stemming
- **Dependency Parsing** — map grammatical structure of sentences

### Text Representation
- **Bag of Words** — count-based vectorization with `CountVectorizer`
- **TF-IDF** — weighted term importance across a document corpus
- **BERT Embeddings** — contextual dense vectors from `bert-base-uncased`
- **Sentence Embeddings** — semantic-level vectors via `all-MiniLM-L6-v2`

### Language Models
- **Bigram Model** — statistical N-gram probability from training counts
- **Neural LM (BERT fill-mask)** — context-aware word prediction
- Side-by-side comparison of classical vs. neural approaches

### Summarization
- **TF-IDF Summarization** — rank sentences by cumulative TF-IDF score
- **TextRank** — graph-based PageRank applied to sentence similarity

### Speech & Audio
- **OpenAI Whisper** — speech-to-text transcription from `.wav` files
- **SpeechRecognition + Google API** — alternative transcription backend
- **Full pipeline** — audio → transcription → sentiment → NER → keyword extraction → export to Google Drive

### Classification Tasks
- **Spam Detection** — TF-IDF + Multinomial Naive Bayes with precision/recall/F1 evaluation
- **Fake News Detection** — TF-IDF + Logistic Regression
- **Binary Classification Metrics** — confusion matrix, classification report on synthetic data

### Keyword Extraction
| Method | Approach |
|--------|----------|
| **KeyBERT** | Embedding-based, finds semantically relevant phrases |
| **YAKE** | Statistical, language-agnostic, no model needed |
| **RAKE** | Rule-based, scores by word co-occurrence and frequency |

---

## Setup

### Run on Google Colab (recommended)

1. Upload `nlp.ipynb` to [Google Colab](https://colab.research.google.com)
2. Mount your Google Drive when prompted
3. Run cells top to bottom — each section installs its own dependencies inline

### Dependencies

All installs are handled within the notebook. Key packages:

```
nltk
spacy
textblob
vaderSentiment
transformers
torch
scikit-learn
sentence-transformers
openai-whisper
keybert
yake
rake-nltk
networkx
moviepy
ffmpeg
```

> **Note:** `ffmpeg` is installed via `apt-get` and only works in Linux-based environments (Colab, WSL). For Windows, install it manually and add to PATH.

---

## Project Structure

```
NLP/
└── nlp.ipynb     # Main notebook — all topics in a single file
```

---

## Key Concepts Explained

**Why TextRank over TF-IDF for summarization?**
TF-IDF scores sentences independently. TextRank treats sentences as graph nodes and uses PageRank to propagate importance through similarity edges — capturing inter-sentence relationships TF-IDF misses.

**Why BERT over Bigrams for language modeling?**
Bigrams assign zero probability to unseen word pairs. BERT understands long-range context and generalizes to novel inputs through learned embeddings, producing meaningful alternatives instead of just exact training matches.

**Why use chunking in sentiment analysis?**
Transformer models like `distilbert-base` accept a maximum of 512 tokens. Long audio transcriptions exceed this limit, so the pipeline splits text into sentence-boundary-aligned chunks and aggregates results.

---

## Sample Outputs

```
# Sentiment (TextBlob)
Polarity: -0.8  |  Subjectivity: 0.9

# NER (spaCy)
Google → ORG
September 1998 → DATE
Larry Page → PERSON

# Keyword Extraction (YAKE)
natural language (score: 0.0312)
language processing (score: 0.0418)

# Spam Detection
"Win a free laptop" → SPAM
"How are you today?" → HAM
```

---

## Technologies

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter)
![Colab](https://img.shields.io/badge/Google-Colab-yellow?logo=google-colab)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-red?logo=huggingface)
![spaCy](https://img.shields.io/badge/spaCy-NLP-09A3D5?logo=spacy)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikit-learn)

---

## Author

**Amna Iftikhar**
For questions or collaboration: amnaiftikhar413@gmail.com
