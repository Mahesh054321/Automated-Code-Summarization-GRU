# Automated Code Summarization using GRU with Bahdanau Attention

## Project Overview

This project implements an **Automated Code Summarization** system using an **Encoder–Decoder GRU (Gated Recurrent Unit)** architecture with **Bahdanau Attention**. The model takes a Python code snippet as input and generates a concise natural language summary describing its functionality.

The project is developed as part of the AIML coursework at **GLA University**.

---

## Features

* Automated code summarization
* Encoder–Decoder architecture
* GRU (Gated Recurrent Unit)
* Bahdanau Attention Mechanism
* Teacher Forcing during training
* BLEU Score evaluation
* Inference script for testing new code snippets
* Uses the CodeSearchNet dataset

---

## Dataset

**Dataset:** CodeSearchNet (Python)

The dataset contains Python functions paired with human-written summaries.

For this project the following subset was used:

* Training Samples: **5000**
* Validation Samples: **500**
* Test Samples: **500**

---

## Project Structure

```text
code-summarization-gru/
│
├── checkpoints/
│   └── best_model.pt
│
├── data/
│   ├── train.jsonl
│   ├── val.jsonl
│   └── test.jsonl
│
├── src/
│   ├── dataset.py
│   ├── download_codesearchnet.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   └── inference.py
│
├── requirements.txt
├── README.md
└── LICENSE
```

---

## Model Architecture

```text
Python Code
      │
      ▼
Embedding Layer
      │
      ▼
GRU Encoder
      │
      ▼
Context Vector
      │
      ▼
Bahdanau Attention
      │
      ▼
GRU Decoder
      │
      ▼
Dense Layer
      │
      ▼
Generated Summary
```

---

## Technologies Used

* Python 3.10
* PyTorch
* Hugging Face Datasets
* NLTK
* NumPy
* tqdm

---

## Installation

Clone the repository:

```bash
git clone https://github.com/<your-username>/code-summarization-gru.git

cd code-summarization-gru
```

Install the required packages:

```bash
pip install -r requirements.txt
```

---

## Download Dataset

```bash
python src/download_codesearchnet.py --language python --out_dir data --train_size 5000 --val_size 500 --test_size 500
```

---

## Train the Model

```bash
python src/train.py --train_file data/train.jsonl --val_file data/val.jsonl
```

During training, the best-performing model is automatically saved as:

```text
checkpoints/best_model.pt
```

---

## Evaluate the Model

```bash
python src/evaluate.py --test_file data/test.jsonl
```

Example output:

```text
Corpus BLEU Score: 0.12
```

---

## Run Inference

```bash
python src/inference.py
```

Example:

**Input Code**

```python
def add(a, b):
    return a + b
```

**Generated Summary**

```text
Return the sum of two numbers.
```

---

## Training Results

| Metric               | Value  |
| -------------------- | ------ |
| Training Samples     | 5000   |
| Validation Samples   | 500    |
| Test Samples         | 500    |
| Best Validation Loss | 6.7397 |
| Corpus BLEU Score    | 0.12   |

---

## Sample Predictions

**Reference**

```text
extracts video id from url.
```

**Prediction**

```text
get the of url the of
```

---

**Reference**

```text
downloads videos by url.
```

**Prediction**

```text
get a for
```

---

**Reference**

```text
wrapper
```

**Prediction**

```text
get an node
```

---

## Future Improvements

* Train on the complete CodeSearchNet dataset
* Increase the number of training epochs with early stopping
* Improve BLEU score using beam search
* Replace GRU with Transformer-based architectures
* Develop a web interface using Flask or Streamlit
* Deploy the model as an API

---

## Learning Outcomes

This project demonstrates:

* Natural Language Processing (NLP)
* Sequence-to-Sequence Learning
* Encoder–Decoder Architecture
* GRU Networks
* Bahdanau Attention
* Teacher Forcing
* Model Evaluation using BLEU Score
* Deep Learning using PyTorch

---

## License

This project is released under the MIT License.

---

## Author

**Mahesh Sorout**

B.Tech Computer Science (AI & ML)

GLA University

---

## Acknowledgements

* CodeSearchNet Dataset
* Hugging Face Datasets
* PyTorch
* NLTK
* GLA University AIML Department
# Automated Code Summarization using GRU with Bahdanau Attention

## Project Overview

This project implements an **Automated Code Summarization** system using an **Encoder–Decoder GRU (Gated Recurrent Unit)** architecture with **Bahdanau Attention**. The model takes a Python code snippet as input and generates a concise natural language summary describing its functionality.

The project is developed as part of the AIML coursework at **GLA University**.

---

## Features

* Automated code summarization
* Encoder–Decoder architecture
* GRU (Gated Recurrent Unit)
* Bahdanau Attention Mechanism
* Teacher Forcing during training
* BLEU Score evaluation
* Inference script for testing new code snippets
* Uses the CodeSearchNet dataset

---

## Dataset

**Dataset:** CodeSearchNet (Python)

The dataset contains Python functions paired with human-written summaries.

For this project the following subset was used:

* Training Samples: **5000**
* Validation Samples: **500**
* Test Samples: **500**

---

## Project Structure

```text
code-summarization-gru/
│
├── checkpoints/
│   └── best_model.pt
│
├── data/
│   ├── train.jsonl
│   ├── val.jsonl
│   └── test.jsonl
│
├── src/
│   ├── dataset.py
│   ├── download_codesearchnet.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   └── inference.py
│
├── requirements.txt
├── README.md
└── LICENSE
```

---

## Model Architecture

```text
Python Code
      │
      ▼
Embedding Layer
      │
      ▼
GRU Encoder
      │
      ▼
Context Vector
      │
      ▼
Bahdanau Attention
      │
      ▼
GRU Decoder
      │
      ▼
Dense Layer
      │
      ▼
Generated Summary
```

---

## Technologies Used

* Python 3.10
* PyTorch
* Hugging Face Datasets
* NLTK
* NumPy
* tqdm

---

## Installation

Clone the repository:

```bash
git clone https://github.com/<your-username>/code-summarization-gru.git

cd code-summarization-gru
```

Install the required packages:

```bash
pip install -r requirements.txt
```

---

## Download Dataset

```bash
python src/download_codesearchnet.py --language python --out_dir data --train_size 5000 --val_size 500 --test_size 500
```

---

## Train the Model

```bash
python src/train.py --train_file data/train.jsonl --val_file data/val.jsonl
```

During training, the best-performing model is automatically saved as:

```text
checkpoints/best_model.pt
```

---

## Evaluate the Model

```bash
python src/evaluate.py --test_file data/test.jsonl
```

Example output:

```text
Corpus BLEU Score: 0.12
```

---

## Run Inference

```bash
python src/inference.py
```

Example:

**Input Code**

```python
def add(a, b):
    return a + b
```

**Generated Summary**

```text
Return the sum of two numbers.
```

---

## Training Results

| Metric               | Value  |
| -------------------- | ------ |
| Training Samples     | 5000   |
| Validation Samples   | 500    |
| Test Samples         | 500    |
| Best Validation Loss | 6.7397 |
| Corpus BLEU Score    | 0.12   |

---

## Sample Predictions

**Reference**

```text
extracts video id from url.
```

**Prediction**

```text
get the of url the of
```

---

**Reference**

```text
downloads videos by url.
```

**Prediction**

```text
get a for
```

---

**Reference**

```text
wrapper
```

**Prediction**

```text
get an node
```

---

## Future Improvements

* Train on the complete CodeSearchNet dataset
* Increase the number of training epochs with early stopping
* Improve BLEU score using beam search
* Replace GRU with Transformer-based architectures
* Develop a web interface using Flask or Streamlit
* Deploy the model as an API

---

## Learning Outcomes

This project demonstrates:

* Natural Language Processing (NLP)
* Sequence-to-Sequence Learning
* Encoder–Decoder Architecture
* GRU Networks
* Bahdanau Attention
* Teacher Forcing
* Model Evaluation using BLEU Score
* Deep Learning using PyTorch

---

## License

This project is released under the MIT License.

---

## Author

**Mahesh Sorout**

B.Tech Computer Science (AI & ML)

GLA University

---

## Acknowledgements

* CodeSearchNet Dataset
* Hugging Face Datasets
* PyTorch
* NLTK
* GLA University AIML Department
