# Decisions

The modelling choices behind this project, one line each. Everything here is visible in [the notebook](bonus_prediction_sbert_cnn.ipynb).

## The question

- **"Bonus" means at least one bonus, not a count**, because only 9 of the 1,000 sample answers got more than one, and a yes/no label is what a curator would act on.
- **Predict from the answer text alone**, because the point is ranking answers a curator hasn't read yet. Votes and comment counts only exist after people have read them.

## Representation

- **One embedding per sentence, not per word or per answer**, because answers are long (about 2,000 characters on average) and a single vector blurs them, while word-level models lose what each sentence says.
- **Sentence-BERT `all-MiniLM-L6-v2` over a larger model**, because it is small (384 dimensions), fast on a free GPU, and good enough to test the idea.
- **Cap at 20 sentences, zero-pad shorter answers**, because the CNN needs a fixed shape. Longer answers lose their tail.
- **Embeddings are frozen**, not fine-tuned, because 10,000 answers is little data and it keeps training to about a second per epoch.

## Model

- **A 1D CNN with filter widths 2, 3 and 4 over the sentence sequence**, because it picks up short runs of sentences (like a problem followed by advice) without needing a long sequence model.
- **Max-pool over time, then dropout 0.5**, because it keeps the strongest signal anywhere in the answer and the model overfits fast (train loss keeps falling while validation loss rises).

## Training and evaluation

- **Class-weighted loss over resampling**, because about 26% of answers got a bonus and weighting leaves the data untouched.
- **Stratified 80/10/10 split with a fixed seed**, so each split keeps the same bonus rate and reruns match.
- **Keep the checkpoint with the best validation macro F1, not the last epoch**, because accuracy flatters the majority class and the last epochs overfit.
- **Report per-class precision and recall, not only accuracy**, because 74% of answers have no bonus, so 74% accuracy is free.
- **First 10,000 rows only**, to keep experiments quick. The repo ships a 1,000-row sample so the notebook can run without the full file.
