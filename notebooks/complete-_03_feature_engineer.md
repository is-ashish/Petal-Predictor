## 📓 Notebook 03 — Feature Engineering

### What is this step about?

> *"Give the model the best possible version of the data to learn from."*

Feature Engineering has two jobs:
1. **Split** the data into inputs (X) and target (y), then into train/test sets
2. **Scale** the features so no single measurement dominates

---

### Two concepts to understand first

**Train/Test Split**
- You can't test your model on data it already learned from — that's like giving students the answer key before the exam
- So you split: **80% for training**, **20% for testing**

**Feature Scaling**
- Sepal length ranges ~4–8 cm, but if you had a feature in kilometers, it would unfairly dominate
- Scaling brings all features to the **same range** (mean=0, std=1)
- The algorithm `StandardScaler` does this for you

---

### Code for `03_feature_engineering.ipynb`

```python
# Cell 1 — Imports
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pickle

# Cell 2 — Load data
df = pd.read_csv('../data/processed/iris_cleaned.csv')

# Cell 3 — Split into X (features) and y (target)
X = df.drop('species', axis=1)   # inputs — 4 columns
y = df['species']                 # target — 1 column

print("X shape:", X.shape)  # (150, 4)
print("y shape:", y.shape)  # (150,)

# Cell 4 — Train/Test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,       # 20% for testing
    random_state=42,     # ensures same split every run
    stratify=y           # keeps species ratio balanced in both sets
)

print("Train size:", X_train.shape)  # (120, 4)
print("Test size:", X_test.shape)    # (30, 4)

# Cell 5 — Scale the features
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)  # learn scale FROM train
X_test_scaled = scaler.transform(X_test)         # apply same scale to test

# Cell 6 — Save everything for next notebook
np.save('../data/processed/X_train.npy', X_train_scaled)
np.save('../data/processed/X_test.npy', X_test_scaled)
np.save('../data/processed/y_train.npy', y_train)
np.save('../data/processed/y_test.npy', y_test)

# Save scaler for later use
with open('../data/processed/scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

print("All saved!")
```

---

### One important rule about scaling

Notice this pattern:
```python
scaler.fit_transform(X_train)  # ✅ learns from train data
scaler.transform(X_test)       # ✅ applies same scale — does NOT relearn
```

**Never do this:**
```python
scaler.fit_transform(X_test)   # ❌ wrong — leaks test info into your process
```

If you scale test data independently, you're "peeking" at test data during preparation — your evaluation becomes unreliable.

---

### What you have after this notebook

| File | Contents |
|---|---|
| `X_train.npy` | 120 scaled flower measurements |
| `X_test.npy` | 30 scaled flower measurements |
| `y_train.npy` | 120 species labels |
| `y_test.npy` | 30 species labels |
| `scaler.pkl` | The scaler object to reuse later |

---

Run it and say **"next"** when ready — Notebook 04 is where the actual learning happens. 🤖