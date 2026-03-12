# IndicNMT – Transformer-based Neural Machine Translation

## Overview
A Transformer-based Neural Machine Translation (NMT) system, specifically aimed at English → Hindi translation.

## Features
- Transformer architecture built from scratch.
- Optimized PyTorch training loop.
- Efficient SentencePiece tokenization.
- Clean and modular project layout.

## Dataset
We utilize the OPUS100 dataset for robust multilingual training.

## Model Architecture
Based on the original "Attention Is All You Need" paper, using a pure Transformer architecture (Multi-Head Attention, Position-wise Feed Forward Networks, Positional Encodings).

## Training
Our model leverages PyTorch training pipelines for scalability and efficiency, with GPU acceleration to speed up convergence.

To start training, run:
```bash
python training/train.py
```

## Example Translation
Check out example testing outputs in our [results](results/example_translations.md).

## Project Structure
```text
indic-nmt-transformer/
├── data/
├── models/
├── training/
├── inference/
├── tokenizer/
├── utils/
├── results/
└── notebooks/
```

## Installation
1. Clone the repository:
   ```bash
   git clone https://github.com/<USERNAME>/indic-nmt-transformer.git
   cd indic-nmt-transformer
   ```
2. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Inference
For translating custom interactively:
```bash
python inference/translate.py
```

## Future Improvements
- Add deployment wrappers via FastAPI.
- Extend vocabulary to more Indic languages.
- Mixed-precision training integration.
