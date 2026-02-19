import numpy as np
from alibi_detect.cd import KSDrift

# 1. Mock Data Generation for Concept Drift
def create_drift_data(n_samples=1000, n_features=8, drift_magnitude=1.5):
    """
    Generates three datasets:
    1. Reference data from a standard normal distribution.
    2. Test data with no drift (from the same distribution).
    3. Test data with drift (mean is shifted).
    """
    X_ref = np.random.randn(n_samples, n_features)
    X_test_no_drift = np.random.randn(n_samples, n_features)
    X_test_drift = np.random.randn(n_samples, n_features) + drift_magnitude
    return X_ref, X_test_no_drift, X_test_drift

print("Generating mock data for concept drift detection...")
X_ref, X_test_no_drift, X_test_drift = create_drift_data(n_samples=1000)

print(f"Reference data shape: {X_ref.shape}")
print(f"Test data (with drift) shape: {X_test_drift.shape}")
print(f"Test data (no drift) shape: {X_test_no_drift.shape}")
print("-" * 20)

# 2. Initialize the KSDrift detector
print("Initializing KS drift detector...")
drift_detector = KSDrift(
    x_ref=X_ref,
    p_val=0.05
)
print("Detector initialized.")
print("-" * 20)

# 3. Test for drift on the dataset that SHOULD have drifted
print("Making prediction on the drifted dataset...")
prediction_drift = drift_detector.predict(X_test_drift)

is_drift = prediction_drift['data']['is_drift']
# p_values is an array, one p-value per feature
p_values = prediction_drift['data']['p_val']

print(f"Overall drift detected: {is_drift == 1}")
print("P-values per feature:", np.round(p_values, 4))
print(f"Lowest p-value across features: {np.min(p_values):.4f}")

if is_drift == 1:
    print("The result indicates that concept drift has occurred in at least one feature.")
else:
    print("The result indicates no significant concept drift.")
print("-" * 20)

# 4. Test for drift on the dataset that SHOULD NOT have drifted
print("Making prediction on the non-drifted dataset...")
prediction_no_drift = drift_detector.predict(X_test_no_drift)

is_drift_no = prediction_no_drift['data']['is_drift']
p_values_no = prediction_no_drift['data']['p_val']

print(f"Overall drift detected: {is_drift_no == 1}")
print("P-values per feature:", np.round(p_values_no, 4))
print(f"Lowest p-value across features: {np.min(p_values_no):.4f}")

if is_drift_no == 1:
    print("The result indicates that concept drift has occurred in at least one feature.")
else:
    print("The result indicates no significant concept drift.")
