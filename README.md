# Mental Health Bonus Prediction

*Can a model tell, from the words alone, which answers on a mental health Q&A platform people will reward?*

> Thousands of people ask for help online and get a pile of replies. Someone has to decide which replies were actually good, and nobody can read them all.

Some answers on a mental health Q&A platform earn a bonus from the asker. I trained a small neural network on the text of 10,000 answers to predict which ones do.

![Per-class results on the held-out test set, and training curves showing the best checkpoint at epoch 8](docs/assets/results.png)

## Why I built it

I wanted to know whether "a good support answer" leaves a fingerprint in the writing. A bonus is a rare, deliberate thank-you, so it is a cleaner signal than a vote.

An answer is not one idea. It is a run of sentences: acknowledge the problem, share something, suggest a step. That is why I embedded each sentence on its own and let a CNN look for patterns across neighbouring sentences, instead of squashing the whole answer into one vector.

## What I found

- **It gets about four in five answers right.** 80.8% accuracy on 1,000 answers the model never saw.
- **Bonus answers are findable, not easy.** About 1 in 4 answers earns a bonus. The model catches 66% of them (recall), and 62% of the answers it flags really did earn one (precision). F1 is 0.64.
- **No-bonus answers are the easy side.** F1 0.87, with 86% recall.
- **It overfits quickly.** Training loss keeps falling while validation loss rises, so the best checkpoint (validation macro F1 0.748) comes at epoch 8 of 10.

Read this as a way to put likely-good answers near the top of a review queue, not as a verdict on any single answer.

## How it's built

Python, `sentence-transformers`, PyTorch, scikit-learn, NLTK. One notebook.

- **Each answer is split into sentences, embedded with `all-MiniLM-L6-v2`, and padded to 20 sentences.** The embeddings stay frozen.
- **A 1D CNN** (filter widths 2, 3, 4, 50 filters each, max-pool, dropout 0.5) slides over the sentence sequence.
- **A class-weighted loss and a stratified 80/10/10 split** handle the 74/26 imbalance. The checkpoint with the best validation macro F1 is the one that gets tested.

The reasoning behind each choice is in [DECISIONS.md](DECISIONS.md).

## Run it yourself

```bash
git clone https://github.com/Adarsh1313/mental-health-bonus-prediction-sbert-cnn
cd mental-health-bonus-prediction-sbert-cnn
pip install -r requirements.txt
jupyter notebook bonus_prediction_sbert_cnn.ipynb
```

The 10,000-row dataset is not in the repo. The 1,000-row `mental_health_qa_liwc_sample_1000.csv` is, so to try the notebook, skip the Google Drive cell and set `DATA_PATH = "mental_health_qa_liwc_sample_1000.csv"`. Numbers will differ from the ones above, since the sample is a tenth of the data. It runs on CPU, and a GPU is used if there is one.

<details>
<summary>Data and notebook details</summary>

- **Target:** `Bonus = 1` when `Received_Bonus_Yes_No >= 1`, else 0. Train split is 5,914 no-bonus and 2,086 bonus answers.
- **Input:** `Answer_English` only. The CSV also has LIWC language features and vote counts, which the model does not use.
- **Split:** 8,000 train, 1,000 validation, 1,000 test, `random_state=42`.
- **Training:** Adam, learning rate 1e-3, batch size 32, 10 epochs, about a second per epoch on a GPU.
- **Output:** the best weights are saved to `best-model.pt` (git-ignored).
- The notebook was run on Google Colab, so the first cells install packages and mount Drive.

</details>

## Where it's going

- Tune the decision threshold for the bonus class, to trade precision against recall.
- Compare against a plain logistic regression on the same embeddings, to see what the CNN adds.
- Turn the notebook into a script that saves its model and metrics.

---

Built to find out whether kindness and usefulness show up in the way people write.
