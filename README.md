# Tokenizer Engineering Lab

A Python-based Tokenizer Engineering project focused on understanding, implementing, testing, benchmarking, and profiling different tokenization algorithms used in NLP and Large Language Models (LLMs).

## Project Overview

Tokenization is the process of converting text into smaller units called tokens. These tokens are mapped to numerical IDs that machine learning models can process.

This project implements six different tokenization approaches from scratch to understand their internal working, performance characteristics, and engineering trade-offs.

## Implemented Tokenizers

| Tokenizer | Description |
|---|---|
| Character Tokenizer | Splits text into individual characters |
| Word Tokenizer | Splits text into words |
| Subword Tokenizer | Splits words into smaller character-based units |
| BPE Tokenizer | Uses iterative pair merging |
| WordPiece Tokenizer | Uses subword vocabulary and scoring-based merging |
| Unigram Tokenizer | Uses token probabilities and segmentation scores |

## Project Architecture

```text
lab_tokenizer/
│
├── benchmarking/
│   ├── benchmark_tokenizers.py
│   └── profile_tokenizers.py
│
├── src/
│   ├── vocabulary/
│   │   └── vocabulary_manager.py
│   │
│   └── tokenizers/
│       ├── character_tokenizer.py
│       ├── word_tokenizer.py
│       ├── subword_tokenizer.py
│       ├── bpe_tokenizer.py
│       ├── wordpiece_tokenizer.py
│       ├── unigram_tokenizer.py
│       └── tokenizer_utils.py
│
├── tests/
│   ├── unit_testing/
│   └── integration_testing/
│
├── .gitignore
├── requirements.txt
└── README.md
```

## Core Components

### 1. Vocabulary Manager

Manages the token vocabulary and token-to-ID mappings.

Responsibilities:
- Add tokens to vocabulary.
- Retrieve token IDs.
- Retrieve tokens using IDs.
- Manage special tokens.
- Maintain vocabulary consistency.

Special tokens:
- PAD
- UNK
- BOS
- EOS

### 2. Tokenizer Implementations

Each tokenizer provides text encoding and decoding functionality.

Core operations:
- Train vocabulary.
- Encode text into token IDs.
- Decode token IDs into text.
- Handle unknown tokens.

### 3. Tokenizer Utilities

Common functionality shared across tokenizers:

- Padding
- Truncation
- Attention mask generation
- Sequence preparation
- Batch encoding
- Batch attention masks

## Testing

The project includes unit tests and integration tests.

### Unit Testing

Tests individual tokenizer components and their functionality.

Run:

```bash
python -m pytest tests/unit_testing -v
```

### Integration Testing

Tests the complete tokenizer pipeline and verifies that different components work together.

Run:

```bash
python -m pytest tests/integration_testing -v
```

### Run All Tests

```bash
python -m pytest -v
```

## Benchmarking

Performance benchmarking evaluates tokenizer execution speed and memory usage.

Metrics:
- Total execution time
- Average latency
- Minimum latency
- Maximum latency
- Throughput
- Current traced memory
- Peak traced memory

Run:

```bash
python -m benchmarking.benchmark_tokenizers
```

## CPU Profiling

The project uses Python's `cProfile` and `pstats` modules to identify performance bottlenecks.

Profiling helps analyze:
- Function call counts
- Execution time
- Cumulative execution time
- Expensive function calls
- Repeated computations

Run:

```bash
python -m benchmarking.profile_tokenizers
```

## Performance Optimization

The Unigram Tokenizer was analyzed using CPU profiling.

An exhaustive recursive segmentation approach caused repeated calculations.

Memoization was introduced to:
- Cache segmentation results.
- Reduce repeated recursive calls.
- Reuse previously calculated results.

The optimization also demonstrated an important engineering trade-off: reduced computation can require additional memory.

## Installation

### Prerequisites

- Python 3.10+
- Git
- pip

### Clone Repository

```bash
git clone YOUR_REPOSITORY_URL
cd lab_tokenizer
```

### Create Virtual Environment

Windows:

```bash
python -m venv .venv
```

### Activate Virtual Environment

```bash
.venv\Scripts\activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

## Technologies Used

- Python
- Pytest
- cProfile
- pstats
- tracemalloc

## Learning Objectives

- Understand different tokenization algorithms.
- Implement tokenizer architectures.
- Understand vocabulary management.
- Build reusable tokenizer utilities.
- Write unit and integration tests.
- Benchmark execution performance.
- Profile CPU-intensive functions.
- Identify and optimize performance bottlenecks.
- Understand time and memory trade-offs.

## Project Status

**Active Development**

This project is being developed incrementally, with emphasis on understanding internal algorithms, software engineering practices, testing, and performance optimization.