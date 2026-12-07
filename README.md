# A Lightweight Ensemble Framework for Polarity Classification of Noisy Text Using TF–IDF and Classical Learners

This repository implements a lightweight ensemble-based framework for binary text polarity classification across three diverse textual domains: news articles, forum-style discussions, and user-generated reviews. The suggested method utilizes a TF–IDF feature space and combines traditional machine learning models—Logistic Regression and Multinomial Naive Bayes—using hybrid voting-based ensemble strategies.

---

## 🚀 Key Features

* **Linguistic Preprocessing & Normalization**: Tokenization, HTML/URL stripping, stopword removal, lemmatization, and Porter stemming.
* **TF–IDF Feature Space**: Unigram and bigram feature extraction limited to $6,000$ dimensions with sublinear term-frequency scaling.
* **Structurally Diverse Estimators**: Baseline evaluation of Multinomial Naive Bayes (MNB) and Logistic Regression (LR).
* **Hybrid Voting Ensembles**: Calculates and compares predictions under both **Soft** and **Hard** voting configurations.
* **Cross-Domain Evaluation**: Independent testing on three benchmark datasets spanning news articles, informal forums, and movie reviews.
* **Interactive Prediction Console**: Real-time CLI to test custom text inputs.

---

## 📊 Experimental Results (80:20 Train-Test Split)

### 1. BBC News Dataset
* **Total Samples**: $2,225$ (Positive: $1,191$, Negative: $1,034$)
* **Results**:

| Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| Multinomial Naive Bayes | $97.30\%$ | $95.20\%$ | $100.00\%$ | $97.54\%$ |
| Logistic Regression | $97.30\%$ | $95.56\%$ | $99.58\%$ | $97.53\%$ |
| **Proposed Ensemble (Soft)** | **$97.30\%$** | **$95.20\%$** | **$100.00\%$** | **$97.54\%$** |
| **Proposed Ensemble (Hard)** | **$97.53\%$** | **$95.95\%$** | **$99.58\%$** | **$97.73\%$** |

### 2. 20 Newsgroups Dataset
* **Total Samples**: $18,846$ (Positive: $9,510$, Negative: $9,336$)
* **Results**:

| Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| Multinomial Naive Bayes | $82.68\%$ | $82.71\%$ | $83.02\%$ | $82.87\%$ |
| Logistic Regression | $84.48\%$ | $85.20\%$ | $83.81\%$ | $84.50\%$ |
| **Proposed Ensemble (Soft)** | **$84.51\%$** | **$85.82\%$** | **$83.02\%$** | **$84.39\%$** |
| **Proposed Ensemble (Hard)** | **$83.42\%$** | **$87.98\%$** | **$77.76\%$** | **$82.56\%$** |

### 3. IMDb Movie Reviews Dataset
* **Total Samples**: $50,000$ (Positive: $25,000$, Negative: $25,000$)
* **Results**:

| Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| Multinomial Naive Bayes | $86.31\%$ | $85.06\%$ | $88.10\%$ | $86.55\%$ |
| Logistic Regression | $89.45\%$ | $88.78\%$ | $90.32\%$ | $89.54\%$ |
| **Proposed Ensemble (Soft)** | **$89.22\%$** | **$88.14\%$** | **$90.64\%$** | **$89.37\%$** |
| **Proposed Ensemble (Hard)** | **$88.29\%$** | **$91.06\%$** | **$84.92\%$** | **$87.88\%$** |

---

## ⚙️ Project Structure

```text
├── data/
│   ├── IMDB-Dataset.csv       # Raw IMDb movie reviews dataset (50,000 reviews)
│   ├── bbc_full.csv           # Raw BBC News dataset (2,225 documents)
│   └── bbc_news.csv           # Preprocessed BBC News dataset
├── run_experiments.py         # Main script to run binary polarity experiments & generate figures
├── run_advanced_benchmarks.py # Script for multi-dataset CV benchmarks and ablation studies
├── generate_figures.py        # Script to generate 5-fold CV plots and confusion matrix heatmap
├── train.py                   # Script to train and serialize the multi-class ensemble model
├── predict.py                 # Interactive command-line prediction console
├── requirements.txt           # Python package dependencies
├── .gitignore                 # Exclusion configuration for Git
└── README.md                  # Project documentation (this file)
```

---

## 🛠️ How to Run

### 1. Installation
Install the necessary Python libraries:
```bash
pip install -r requirements.txt
```

### 2. Recreate Binary Polarity Experiments & Figures
To run the full experiments pipeline, print LaTeX table code, and generate all performance comparison plots:
```bash
python run_experiments.py
```
This will run the classifiers and save the following figures:
* `bbc_news_comparison.png`
* `20_newsgroups_comparison.png`
* `imdb_reviews_comparison.png`
* `cross_dataset_accuracy.png`
* `cross_dataset_comparison.png`

### 3. Run Interactive Prediction App
To use the interactive prediction console for classifying custom news text:
1. **Train and serialize the model**:
   ```bash
   python train.py
   ```
2. **Launch the prediction console**:
   ```bash
   python predict.py
   ```
   Or classify a single text directly via `--text`:
   ```bash
   python predict.py --text "Your news article text here"
   ```
3. Type or paste your article and press **Enter** to classify. Type `exit` to quit.
