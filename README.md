# Mental Health Bonus Prediction with Sentence Embeddings

> Predict whether a mental health support answer receives a bonus by combining Sentence-BERT embeddings with a convolutional neural network classifier.

---

## Problem Statement

Teams that curate support responses need a way to rank answer quality without reviewing every message manually. A reliable classifier can help prioritize stronger responses and identify patterns associated with perceived usefulness.

This project uses sentence-level embeddings from a pretrained transformer model and a CNN classifier to predict a binary bonus label from answer text.

---

## Dataset

| Property | Detail |
|----------|--------|
| Source | Mental health question-answer dataset with LIWC-derived language features. |
| Size | First 10,000 rows were used in the notebook. |
| Key Features | `Answer_English`, `Received_Bonus_Yes_No`, sentence embeddings generated from the answer text. |
| Target Variable | `Bonus`, a binary label indicating whether the answer received at least one bonus. |

---

## Methodology

The workflow creates a binary target, performs an 80/10/10 stratified split, and computes Sentence-BERT embeddings for each answer using the `all-MiniLM-L6-v2` model. Each answer is represented as a padded sequence of sentence embeddings and passed into a CNN that learns local patterns over the sentence sequence.

Class weights are included in the loss function to account for class imbalance, and the best checkpoint is selected using validation F1 before final test evaluation.

---

## Results

The final CNN reached 80.8% test accuracy, which means the sentence-embedding approach generalized better than the word-level CNN baseline in the other notebook. It still performed better on the majority class than on the minority class, so the model is useful for ranking support quality but not yet ideal for balanced detection of bonus-positive answers.

<!-- Metrics source: notebook cell outputs -->

| Metric | Score | What It Means |
|--------|-------|---------------|
| Test Accuracy | 80.8% | Roughly four out of five held-out answers were classified correctly. |
| Minority-Class F1 | 0.55 | The model captured some bonus-positive answers, but that class remained harder to predict reliably. |
| Majority-Class F1 | 0.87 | The classifier was much stronger at recognizing answers that did not receive a bonus. |
| Best Validation F1 | 0.7480 | The strongest checkpoint achieved its best balance on validation data before final testing. |

---

## Key Findings

- Sentence-level transformer embeddings improved overall accuracy relative to the earlier word-level CNN notebook.
- Performance remained asymmetric across classes, with the minority bonus class still harder to predict.
- Weighted training and checkpoint selection by validation F1 helped stabilize model selection under imbalance.

---

## Tech Stack

| Tool | Purpose |
|------|---------|
| Python 3.x | Core analysis language |
| pandas | Data loading and preprocessing |
| sentence-transformers | Sentence-BERT embedding generation |
| PyTorch | CNN model definition and training |
| scikit-learn | Data splitting, class weights, and evaluation |
| NLTK | Sentence tokenization support |

---

## How to Run

```bash
git clone https://github.com/Adarsh1313/mental-health-bonus-prediction-sbert-cnn
cd mental-health-bonus-prediction-sbert-cnn
pip install -r requirements.txt
jupyter notebook bonus_prediction_sbert_cnn.ipynb
```

---

## Future Scope

- Calibrate prediction thresholds specifically for the minority bonus class.
- Compare the CNN against lighter linear baselines on the same sentence embeddings.
- Convert the notebook workflow into a scripted training pipeline with saved artifacts and reproducible runs.
