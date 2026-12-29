# NLP-Legal-Case-Categorization

Classifying Indian legal judgements as **civil** or **criminal**, comparing TF-IDF classifiers with fine-tuned BERT models.

## Headline results (mean ± sample SD over seeds 42, 123, 2024)

| Model | Accuracy | Macro-F1 |
|---|---|---|
| **TF-IDF + Random Forest** | **0.9292 ± 0.0051** | **0.8937 ± 0.0079** |
| InLegalBERT (2 epochs) | 0.9187 ± 0.0046 | 0.8870 ± 0.0056 |
| TF-IDF + Random Forest (balanced) | 0.9256 ± 0.0052 | 0.8859 ± 0.0092 |
| BERT-base (2 epochs) | 0.9174 ± 0.0040 | 0.8845 ± 0.0054 |
| TF-IDF + Logistic Regression (balanced) | 0.9175 ± 0.0039 | 0.8834 ± 0.0052 |
| TF-IDF + Decision Tree (balanced) | 0.8901 ± 0.0066 | 0.8300 ± 0.0095 |

Random Forest has the highest average, but the margin is small: InLegalBERT scored slightly higher macro-F1 on seed 2024.

## Results per seed

| Model | Acc. 42 | Acc. 123 | Acc. 2024 | F1 42 | F1 123 | F1 2024 |
|---|---|---|---|---|---|---|
| Random Forest | 0.9286 | 0.9346 | 0.9244 | 0.8931 | 0.9019 | 0.8861 |
| Random Forest (balanced) | 0.9268 | 0.9301 | 0.9200 | 0.8885 | 0.8935 | 0.8757 |
| InLegalBERT | 0.9140 | 0.9233 | 0.9188 | 0.8814 | 0.8926 | 0.8869 |
| BERT-base | 0.9134 | 0.9215 | 0.9173 | 0.8795 | 0.8902 | 0.8839 |
| Logistic Regression (balanced) | 0.9137 | 0.9215 | 0.9173 | 0.8790 | 0.8891 | 0.8821 |
| Decision Tree (balanced) | 0.8825 | 0.8941 | 0.8938 | 0.8194 | 0.8377 | 0.8328 |

## Seed-42 split in detail

| Model | Accuracy | Macro-F1 | 95% CI (macro-F1) | Train time (s) |
|---|---|---|---|---|
| Random Forest | 0.9286 | 0.8931 | 0.880–0.905 | 51 |
| InLegalBERT (10 epochs) | 0.9209 | 0.8861 | not computed | 4460 |
| InLegalBERT (2 epochs) | 0.9140 | 0.8814 | 0.868–0.895 | 913 |
| BERT-base (2 epochs) | 0.9134 | 0.8795 | 0.867–0.892 | 921 |
| Logistic Regression | 0.9137 | 0.8790 | 0.866–0.892 | 1 |
| Decision Tree (unweighted) | 0.8911 | 0.8347 | 0.819–0.851 | 255 |

TF-IDF models ran on CPU and transformers on GPU, so training times are indicative only.

### Per-class precision, recall and F1

| Model | Civil P | Civil R | Civil F1 | Criminal P | Criminal R | Criminal F1 |
|---|---|---|---|---|---|---|
| Random Forest | 0.9656 | 0.9440 | 0.9547 | 0.7978 | 0.8680 | 0.8315 |
| InLegalBERT (10 epochs) | 0.9752 | 0.9243 | 0.9490 | 0.7530 | 0.9076 | 0.8231 |
| InLegalBERT (2 epochs) | 0.9890 | 0.9022 | 0.9436 | 0.7143 | 0.9604 | 0.8193 |
| BERT-base | 0.9842 | 0.9060 | 0.9435 | 0.7184 | 0.9428 | 0.8155 |
| Logistic Regression | 0.9811 | 0.9093 | 0.9438 | 0.7232 | 0.9311 | 0.8141 |
| Decision Tree (unweighted) | 0.9373 | 0.9254 | 0.9313 | 0.7207 | 0.7566 | 0.7382 |

### McNemar test against Random Forest

| Model | p-value |
|---|---|
| InLegalBERT (10 epochs) | 0.062 |
| InLegalBERT (2 epochs) | 4.8e-4 |
| BERT-base | 1.2e-4 |
| Logistic Regression | 1.7e-4 |
| Decision Tree | 1.3e-13 |

McNemar compares accuracy on one split only.

### InLegalBERT validation macro-F1 (10-epoch run)

| Epoch | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| F1 | 0.8623 | 0.8729 | 0.8718 | 0.8737 | 0.8767 | 0.8756 | 0.8782 | 0.8787 | 0.8772 | 0.8764 |

## Data and method

* **Dataset:** `case_files_total.csv` (53,446 rows), an Indian law corpus. Not included in this repository.
* **Cleaning:** rows with a missing label (9,834) or judgement (3,302) are dropped. The words "civil" and "criminal" (and -ly/-ity forms) are masked, since the class name appeared in 74.8% of unique judgements. Conflicting labels, duplicates and texts under 50 words are removed, leaving **33,613 cases** (20.3% criminal).
* **Split:** stratified 80/10/10 (26,890 / 3,361 / 3,362).
* **TF-IDF models:** lowercasing, stopword removal and lemmatisation; unigrams and bigrams, 5,000 features, fitted on the training set only.
* **Transformers:** `bert-base-uncased` and `law-ai/InLegalBERT` on the masked raw text, first 128 + last 382 tokens, learning rate 2e-5, class-weighted loss.

## Limitations

* Only three seeds, and their test sets overlap.
* Transformers read at most 512 tokens of each judgement.
* Only the class names are masked; other clues to the category may remain.
* The findings are for a two-class task.

## Code status

`nlp_legal_case.py` is the **original baseline script**. It does not yet include the masking, de-duplication, BERT or multi-seed experiments, so it will not reproduce the numbers above.

## Tech stack

Python, scikit-learn, NLTK, pandas, NumPy, PyTorch, Hugging Face Transformers
