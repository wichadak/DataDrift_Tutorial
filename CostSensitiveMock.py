import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix

# --- 1. Define Business Costs ---
# Define the real-world cost of each type of error.
# This is the most critical step for cost-sensitive learning.

# Cost of a False Negative (e.g., a missed fraud, a missed disease)
# This is typically the high-cost error.
COST_FN = 500

# Cost of a False Positive (e.g., a legitimate transaction blocked, a false alarm)
# This is typically the lower-cost error.
COST_FP = 25

print(f"Defined Costs:\n  - Cost of False Negative: ${COST_FN}\n  - Cost of False Positive: ${COST_FP}\n")


# --- 2. Simulate Data ---
# We will create two datasets to simulate a label shift scenario.

# Training Data: A highly imbalanced set where the positive class is rare (e.g., 2%).
X_train, y_train = make_classification(
    n_samples=10000,
    n_features=20,
    n_informative=10,
    n_redundant=5,
    weights=[0.98, 0.02], # 98% Negative (Class 0), 2% Positive (Class 1)
    flip_y=0,
    random_state=42
)
train_positive_rate = np.mean(y_train)
print(f"Training Data: {len(X_train)} samples with {train_positive_rate:.1%} positive class rate.")

# Live Data: A new dataset where the positive class is now more common (e.g., 15%).
# This simulates the label shift.
X_live, y_live = make_classification(
    n_samples=2000,
    n_features=20,
    n_informative=10,
    n_redundant=5,
    weights=[0.85, 0.15], # 85% Negative (Class 0), 15% Positive (Class 1)
    flip_y=0,
    random_state=42
)
live_positive_rate = np.mean(y_live)
print(f"Live Data:     {len(X_live)} samples with {live_positive_rate:.1%} positive class rate.\n")


# --- 3. Train a Standard Model ---
# We train a simple logistic regression model ONLY on the training data.
# The model has no knowledge of the label shift in the live data.
print("Training a logistic regression model on the original training data...")
model = LogisticRegression()
model.fit(X_train, y_train)
print("Model training complete.\n")


# --- 4. Get Model Scores on Live Data ---
# Use the trained model to get probability scores for the live dataset.
live_scores = model.predict_proba(X_live)[:, 1] # Get probabilities for the positive class


# --- 5. Analysis with Default Threshold (0.5) ---
print("--- Evaluating with Standard 0.5 Threshold ---")
y_pred_default = (live_scores > 0.5).astype(int)

# Calculate False Positives and False Negatives
tn, fp, fn, tp = confusion_matrix(y_live, y_pred_default).ravel()
total_cost_default = (fn * COST_FN) + (fp * COST_FP)

print(f"False Negatives: {fn} (at ${COST_FN} each)")
print(f"False Positives: {fp} (at ${COST_FP} each)")
print(f"TOTAL COST with 0.5 Threshold: ${total_cost_default:,.2f}\n")


# --- 6. Cost-Sensitive Tuning: Calculate the Optimal Threshold ---
print("--- Calculating Optimal Threshold based on Costs and New Label Proportions ---")
# This is the core of the technique.

# Estimate the new class proportions from the live data
p_new_positive = live_positive_rate
p_new_negative = 1 - live_positive_rate

# The formula for the optimal threshold T is:
# T = 1 / (1 + (CostRatio) * (PriorOdds))
# where CostRatio = C(FN)/C(FP) and PriorOdds = P_new(positive)/P_new(negative)

optimal_threshold = 1 / (1 + (COST_FN / COST_FP) * (p_new_positive / p_new_negative))

print(f"New Optimal Threshold: {optimal_threshold:.4f}\n")


# --- 7. Analysis with a Tuned Threshold ---
print(f"--- Evaluating with Tuned {optimal_threshold:.4f} Threshold ---")
y_pred_tuned = (live_scores > optimal_threshold).astype(int)

# Calculate False Positives and False Negatives with the new threshold
tn, fp, fn, tp = confusion_matrix(y_live, y_pred_tuned).ravel()
total_cost_tuned = (fn * COST_FN) + (fp * COST_FP)

print(f"False Negatives: {fn} (at ${COST_FN} each)")
print(f"False Positives: {fp} (at ${COST_FP} each)")
print(f"TOTAL COST with Tuned Threshold: ${total_cost_tuned:,.2f}\n")


# --- 8. Final Comparison ---
print("--- SUMMARY ---")
print(f"Total Cost using standard 0.5 threshold: ${total_cost_default:,.2f}")
print(f"Total Cost using cost-sensitive tuned threshold: ${total_cost_tuned:,.2f}")
cost_reduction = total_cost_default - total_cost_tuned
print(f"Total Cost Reduction: ${cost_reduction:,.2f}")
