# 📝 Part 3: NLP and Sequence Modeling

## 📌 Overview

This project focuses on building an NLP pipeline to classify customer support messages based on sentiment. It compares traditional text vectorization methods with sequence-based deep learning approaches to understand how each handles text data differently.

---

## 🎯 Problem Statement

The task is to classify customer messages into one of three sentiment categories:

* Positive
* Neutral
* Negative

This is a **multi-class text classification problem**.

---

## 📂 Dataset

### 📂 Setup Instructions

The dataset is not included in this repository as per submission guidelines.

Please download the dataset from the following link:

👉 https://drive.google.com/drive/folders/1akV6po4Nrgkc3yQrJkzA6cJlV-wBvUYs?usp=sharing

---

### 📁 Setup Steps:

1. Download the dataset
2. Extract the files
3. Place the file `customer_support_text_classification.csv` inside the `dataset/` folder

---

### 📁 Final Structure

    part-3-nlp-sequence-modeling/  
    ├── notebook.ipynb
    ├── README.md
    ├── dataset/
    │   └── customer_support_text_classification.csv

---

### 📊 Dataset Description

The dataset contains customer support messages used for sentiment classification.

* Input column: `customer_message`
* Target column: `sentiment_label`

  * positive
  * neutral
  * negative

Additional fields:

* `channel`
* `word_count`
* `urgent_flag`

---

### ⚠️ Note

If the dataset file is not present in the `dataset/` folder, the notebook will not run and will prompt the user to download it.

---

## 🔍 Dataset Understanding

* Total records: **1500**
* Target classes: positive, neutral, negative

### 📊 Observations:

* Messages include a mix of customer queries, complaints, and feedback
* Text length varies across records — shorter messages tend to be more direct in sentiment
* The dataset is slightly imbalanced across the three sentiment classes

---

## 🧹 Text Preprocessing

The following preprocessing steps were applied:

* Lowercasing all text
* Removing special characters and punctuation
* Tokenization (splitting text into individual words)
* Stopword removal using NLTK
* Converting text to integer sequences using a tokenizer
* Padding sequences to a fixed length of 50

---

## 🔢 Text Vectorization

### 🔹 TF-IDF Representation

* Converts raw text into numerical feature vectors
* Assigns higher weights to words that are frequent in a document but rare across the dataset
* Works well for capturing word importance without considering word order

### 🔹 Why Vectorization?

Machine learning models cannot process raw text directly.
Text must first be converted into numerical form before it can be used as model input.

---

## 🤖 Baseline Model

A baseline model was built using:

* **Logistic Regression + TF-IDF**

### 📊 Performance:

* Accuracy: ~85% (TF-IDF baseline)

### 🔍 Evaluation:

* Classification report with precision, recall, and F1-score per class
* Confusion matrix to identify misclassification patterns

---

## 🔁 Sequence Model (LSTM)

A sequence-based deep learning model was built using LSTM to capture the order and context of words in a message.

### 🧱 Architecture:

* Input sequences (padded to fixed length)
* Embedding layer (learns dense word representations)
* LSTM layer (captures sequential dependencies between words)
* Dense layer (ReLU activation)
* Output layer (Softmax for 3 classes)

### ⚙️ Configuration:

* Loss: Sparse Categorical Crossentropy
* Optimizer: Adam
* Metric: Accuracy

---

## ⚖️ Model Comparison

| Approach                     | Strength                                      |
| ---------------------------- | --------------------------------------------- |
| TF-IDF + Logistic Regression | Fast, simple, strong baseline for short text  |
| LSTM                         | Captures word order and long-range context    |

### 🔍 Key Takeaway:

* TF-IDF treats text as a bag of words — word order is ignored
* LSTM processes words sequentially — meaning and context are preserved
* For short customer messages, TF-IDF performs competitively; LSTM shows more advantage on longer or more complex text

---

## 🧠 Attention and Transformers

### 🔹 RNN Limitation

Standard RNNs struggle with long sequences because gradients vanish during backpropagation, making it hard to retain information from early in the sequence.

### 🔹 LSTM Advantage

LSTMs solve this using gating mechanisms — the forget, input, and output gates control what information is kept or discarded at each step.

### 🔹 Attention Mechanism

Attention allows the model to focus on the most relevant words in a sequence when making a prediction, rather than relying only on the last hidden state.

### 🔹 Transformers

Transformers use self-attention across the entire sequence in parallel, making them faster to train and more effective at capturing context than RNNs or LSTMs.

---

## 🚀 Conclusion

* TF-IDF with Logistic Regression provides a fast and reliable baseline
* LSTM improves performance by understanding the order and context of words
* For production-level NLP, transformer-based models (like BERT) are the current standard
* This project demonstrates how text classification has evolved from simple vectorization to deep sequence modeling

---

## 🛠️ Technologies Used

* Python
* Pandas, NumPy
* Scikit-learn
* NLTK
* TensorFlow / Keras
* Matplotlib, Seaborn

---

## 📎 Note

Dataset is referenced from the provided project folder and is not included in this repository as per submission guidelines.
