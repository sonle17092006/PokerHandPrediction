# Poker Hand Prediction

A complete, reproducible machine learning pipeline for classifying poker hands from 5 cards (suit + rank). The project compares **raw features** vs **strong poker-specific feature engineering**, classical models vs custom PyTorch transformers, and provides a practical CLI for different hardware/time budgets.

## Dataset

- **Source**: Classic UCI Poker Hand dataset
- **Train**: ~25,010 hands (10 classes, heavily imbalanced)
- **Test**: 1,000,000 hands (no labels — for prediction)
- **Classes** (0 = worst, 9 = best):
  - 0: Nothing
  - 1: One Pair
  - 2: Two Pairs
  - 3: Three of a Kind
  - 4: Straight
  - 5: Flush
  - 6: Full House
  - 7: Four of a Kind
  - 8: Straight Flush
  - 9: Royal Flush

The dataset is **not** included in the repo (too large). Place `train.csv` and `test.csv` in the `data/` folder.

## Key Results (Fast Mode, ~8k stratified rows, 3-fold CV)

Feature engineering is extremely powerful on this problem:

| Model            | Raw (B1) Acc | FE (B2) Acc | Improvement |
|------------------|--------------|-------------|-------------|
| RandomForest     | ~0.52        | **0.998**   | +0.48       |
| LightGBM         | ~0.53        | 0.997       | +0.47       |
| DecisionTree     | ~0.46        | 0.997       | +0.54       |
| XGBoost          | ~0.56        | 0.996       | +0.44       |

Transformers also benefit significantly from the engineered features.

## How to Run

### Quick Smoke Test (recommended first run)
```bash
python main.py --mode smoke --no-eda --skip-heavy
```
- Uses only 3,000 rows + 2-fold CV + 8 epochs
- Skips expensive models and EDA
- Finishes in a few minutes even on CPU

### Practical "Fast" Run
```bash
python main.py --mode fast --no-eda --cv 3 --epochs 15
```
- ~8k rows, 3-fold, 15 epochs, skips the heaviest SVMs
- Good balance of speed vs quality

### Balanced "Lite" Run (recommended for real work)
```bash
python main.py --mode lite --cv 3 --epochs 25
```

### Full Heavy Experiment
```bash
python main.py --mode full
```

### Useful Flags
- `--subset 5000` — use only the first N rows (for quick debugging)
- `--skip-transformers` — skip all PyTorch transformers
- `--no-eda` — skip plotting
- `--skip-heavy` — skip SVM_rbf / SVM_poly
- `--device cpu` — force CPU even if CUDA is available
- `--cv 2 --epochs 10` — override defaults

## Project Structure

```
main.py                 # Main orchestration (CLI + full pipeline)
src/
  data_preprocessing.py
  feature_engineering.py   # Very strong poker domain features
  models.py                # Classical + 3 sizes of custom PokerTransformer
  utils.py
data/                      # train.csv + test.csv (NOT in repo)
results/                   # JSONs, CSVs, plots (gitignored)
models/                    # Saved .pkl and .pt files (gitignored)
```

## Reproducibility Notes

- All random states are fixed (42).
- Stratified sampling is used for subsets so rare classes (Four of a Kind, Straight Flush, Royal Flush) are still represented.
- The evaluation code is defensive: if a CV fold in a tiny subset misses an ultra-rare class, the run continues instead of crashing.
- Transformers use a unified `PokerTransformer` that handles both raw 10-column input (card embeddings) and feature-engineered input (patch embeddings) + CLS token.

## Hardware & Expected Runtimes (approximate)

- **Smoke**: 2–8 minutes (CPU or GPU)
- **Fast**: 15–40 minutes
- **Lite** (recommended): 1–3 hours on a decent GPU, longer on CPU
- **Full**: Many hours (not recommended unless you have strong hardware)

## What Gets Committed

Only source code + small generated artifacts. Large data files, model weights, and full result images are gitignored.

## Contributing / Extending

Feel free to:
- Improve the feature engineering (it's already very strong)
- Experiment with better transformer architectures or training tricks
- Add proper test coverage (`tests/` directory is welcome)
- Add a small Streamlit/Gradio demo for hand classification

Pull requests are welcome.

## License

MIT (or whatever you prefer — update this file if needed).

---

**Built with a lot of iterative "fix + test + revise" cycles** to make the pipeline actually runnable and useful instead of a one-shot 6-hour script.
