# SMILES 2026 Hallucination Detection — Solution

## Reproducibility

The solution uses the original project structure. I modified only the student files:

- `aggregation.py`
- `probe.py`
- `splitting.py`

To reproduce the result, run:

```bash
pip install -r requirements.txt
python solution.py
```

The script should generate:

- `results.json`
- `predictions.csv`

The solution was designed to run with the provided `solution.py` infrastructure and does not require editing `model.py` or `evaluate.py`.

## Final approach

The task is to predict whether a language model response is truthful or hallucinated using the model's hidden states. I treated this as a binary classification problem over hidden-state features.

### Feature aggregation

In `aggregation.py`, I used the last transformer layers of the model. The final layers are usually more task-specific and contain higher-level information about the full prompt and generated response. For each sample, I used:

1. mean pooling over real non-padding tokens from the last 6 transformer layers;
2. the last real token representation from the final layer;
3. a compact representation-drift feature computed as the difference between the final selected layer and earlier selected layers.

This produces a fixed-size vector for each example while preserving information from several high-level layers.

### Probe classifier

In `probe.py`, I used a simple and stable classifier:

- `StandardScaler` for feature normalization;
- `PCA` for dimensionality reduction and noise control;
- `LogisticRegression` with L2 regularization and balanced class weights.

I chose this approach because the labelled dataset is small, so a large neural classifier could easily overfit. Logistic regression is also easier to validate and interpret as a linear probe over hidden states.

The decision threshold is tuned on the validation split by maximizing F1 score. This is useful because the best threshold is not always exactly 0.5, especially if the classes are imbalanced.

### Data splitting

In `splitting.py`, I used stratified 5-fold splitting. Inside each fold, I also created a stratified validation split for threshold tuning. Stratification preserves the ratio of truthful and hallucinated examples in train, validation, and test parts.

## Experiments and failed attempts

I considered using a neural MLP probe, but this can overfit on a small dataset. A simpler linear probe with PCA was chosen as the final approach because it is more stable and requires fewer hyperparameters.

I also considered using only the final token of the final layer. This is simple, but it may lose useful information from the whole answer. Mean pooling over several final layers gave a richer representation while still keeping the feature extraction straightforward.

## Notes

The final solution focuses on robustness and reproducibility rather than using a very complex model. The main idea is that hallucination signals can be captured from the geometry of the model's internal representations, and a lightweight probe is enough to classify these representations.
