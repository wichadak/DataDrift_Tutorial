import numpy as np
from sklearn.datasets import load_iris
from alibi_detect.cd import MMDDrift

# --- 1. Load and Prepare the Iris Dataset ---

print("Loading the Iris dataset...")

# Load the dataset
iris = load_iris()
X = iris.data
y = iris.target  # 0: Setosa, 1: Versicolor, 2: Virginica

# Create the reference set using only the 'Setosa' species (label 0)
X_ref = X[y == 0]

# Create a test set that HAS drifted, using the 'Versicolor' species (label 1)
X_test_drift = X[y == 1]

# Create a test set with NO drift, using a different 40 samples from the 'Setosa' species
# We use the first 40 for reference and the last 10 for a no-drift test
X_ref = X[y == 0][:40]
X_test_no_drift = X[y == 0][40:]


print("\nData successfully loaded and split by species:")
print(f"Reference data shape ('Setosa' samples): {X_ref.shape}")
print(f"Test data with drift shape ('Versicolor' samples): {X_test_drift.shape}")
print(f"Test data with no drift shape ('Setosa' samples): {X_test_no_drift.shape}")
print("-" * 20)


# --- 2. Initialize and Run the MMDDrift Detector ---

# Initialize the MMDDrift detector with the reference data.
# By default, it will use the TensorFlow or PyTorch backend you installed.
print("Initializing MMD drift detector...")
drift_detector = MMDDrift(
    x_ref=X_ref,
    backend='pytorch',
    p_val=0.05  # Significance level
)
print("Detector initialized.")
print("-" * 20)

# 3. Test for drift on the dataset that SHOULD have drifted (Setosa vs. Versicolor)
print("Making prediction on the drifted dataset (Setosa vs. Versicolor)...")
prediction_drift = drift_detector.predict(X_test_drift)

is_drift = prediction_drift['data']['is_drift']
p_value = prediction_drift['data']['p_val']

print(f"\nOverall drift detected: {is_drift == 1}")
print(f"P-value: {p_value:.4f}")
if is_drift == 1:
    print("The result confirms that the 'Versicolor' data has drifted from the 'Setosa' data.")
else:
    print("The result indicates no significant drift was detected.")
print("-" * 20)


# 4. Test for drift on the dataset that SHOULD NOT have drifted (Setosa vs. Setosa)
print("Making prediction on the non-drifted dataset (Setosa vs. Setosa)...")
prediction_no_drift = drift_detector.predict(X_test_no_drift)

is_drift_no = prediction_no_drift['data']['is_drift']
p_value_no = prediction_no_drift['data']['p_val']

print(f"\nOverall drift detected: {is_drift_no == 1}")
print(f"P-value: {p_value_no:.4f}")
if is_drift_no == 1:
    print("The result indicates that drift has occurred.")
else:
    print("The result indicates no significant drift was detected, as expected.")

