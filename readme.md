# Accelerometer HAR Classification

This project predicts human activity labels from 5-minute accelerometer sequences.

## Method

Each CSV file is treated as one 5-minute sequence. The code extracts statistical, magnitude, difference, correlation, and segment-level features from each file.

The final model is a multi-seed ensemble of:

- XGBoost
- CatBoost
- LightGBM

Final ensemble weights:

- 55% XGBoost
- 30% CatBoost
- 15% LightGBM

## Validation

Validation was done using StratifiedGroupKFold with the user folder as the group. This prevents files from the same user from appearing in both training and validation.


## How to Run

Install dependencies:

```bash
pip install -U numpy pandas scipy scikit-learn xgboost catboost lightgbm tqdm
```
```bash
dataset/
├── train/
│   └── train/
│       ├── User_001/
│       └── ...
├── test/
│   └── test/
│       ├── User_xxx/
│       └── ...
└── sample_submission.csv
```

---

### 4. Create `.gitignore`

Create a file named `.gitignore` with:

```text
dataset/
train/
test/
*.csv
*.pkl
*.joblib
*.model
*.bin
__pycache__/
.ipynb_checkpoints/
.DS_Store