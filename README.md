# Green_Align_LLM

This repository contains the official implementation for the research on aligning Large Language Models (LLMs) with human green values through a novel retrieval-augmented social influence intervention paradigm. The codebase is organized into three main components: retrieval model training, green text embedding generation, and LLM alignment experiments.

## Project Structure

```
├── Retrieval_models/         # Training and evaluation of various retrieval models
│   ├── BiGRU/                # Bidirectional GRU implementation
│   ├── BiLSTM-attention/     # BiLSTM with attention mechanism
│   ├── ABCNN/                # Attention-Based CNN
│   ├── RE2/                  # RE2: Simple and Effective Text Matching
│   ├── ESIM/                 # Enhanced Sequential Inference Model
│   ├── BiMPM/                # Bilateral Multi-Perspective Matching
│   ├── Sentence-BERT/        # Sentence-BERT implementation
│   ├── RoBERTa/              # RoBERTa-based retrieval
│   ├── SIMCSE/               # SIMCSE for unsupervised sentence embeddings
│   ├── BGE/                  # BGE (BAAI General Embedding) implementation
│   ├── data/                 # Datasets for retrieval model training
├── Green_Embedding/          # Vectorization of green knowledge and behavior texts
└── Green_Align_Experiments/  # RAG pipeline and LLM alignment experiments
    └── MultiLLM.py           # API interfaces for multiple LLMs (requires API keys)
```

## Component Details

### 1. Retrieval Models (`Retrieval_models/`)
This directory contains training and testing code for multiple retrieval models, each in its own subfolder. The models implemented include:**BiGRU, BiLSTM-attention, ABCNN, RE2, ESIM, BiMPM,Sentence-BERT(SBERT), RoBERTa, SIMCSE, BGE**

**Datasets**: All training and evaluation data are located in the `Retrieval_models/data/` folder.

**Performance Comparison**: The trained retrieval models are evaluated and compared as shown below:
![Retrieval Model Performance Comparison](image/figure-1.png)

### 2. Green Embedding (`Green_Embedding/`)
This module converts domain-specific green texts into vector embeddings for efficient retrieval:
- Processes 112,103 green knowledge chunks and 10,809 green behavior texts
- Generates pickle files containing vector representations
- Utilizes the best-performing retrieval model (BGE after fine-tuning) for encoding

### 3. Green Alignment Experiments (`Green_Align_Experiments/`)
Implements the Retrieval-Augmented Generation (RAG) pipeline for LLM value alignment:
- **MultiLLM**: Contains API reference implementations for various LLMs (**Qwen, GLM, Moonshot, Doubao, GPT, Gemini**)
- **Note**: Users need to input their own API keys in the respective configuration files
- **Main script**: `LLM_infer_top5.py` executes the complete RAG pipeline

## Execution Pipeline

To reproduce the experiments, follow these steps in order:

### Step 1: Train Retrieval Models
Navigate to the `Retrieval_models/` directory and train each retrieval model:
```bash
cd Retrieval_models
# Follow the specific instructions in each model's subfolder
# Example for RoBERTa:
cd RoBERTa
run jupyter
```

### Step 2: Generate Green Embeddings
Using the best-performing BGE model, generate embeddings for green texts:
```bash
cd ../Green_Embedding
run jupyter
```
This will create pickle files containing vectorized representations of the green knowledge and behavior texts.

### Step 3: Run LLM Alignment Experiments
Execute the RAG pipeline with multiple LLMs:
```bash
cd ../Green_Align_Experiments
# First, configure your API keys in the MultiLLM.py 
python LLM_infer_top5.py
```

## Key Features

1. **Comprehensive Retrieval Model Zoo**: Implementation of 10+ state-of-the-art retrieval models
2. **Domain-Specific Embeddings**: Fine-tuned BGE model optimized for green value terminology
3. **Multi-LLM Support**: API interfaces for 6+ major LLM providers
4. **Reproducible Pipeline**: Clear execution sequence for end-to-end experimentation

