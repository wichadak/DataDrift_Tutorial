import numpy as np
from scipy.special import kl_div

def calculate_kl_divergence(expected, actual, bins=10):
    """
    Calculates the KL Divergence for two distributions.

    Args:
        expected: A NumPy array of the reference (e.g., training) data.
        actual: A NumPy array of the current (e.g., production) data.
        bins: The number of bins to use.

    Returns:
        The KL Divergence value.
    """
    # 1. Bin data to create probability distributions
    # Use the range of the expected data to define the bins
    min_val = np.min(expected)
    max_val = np.max(expected)
    bin_edges = np.linspace(min_val, max_val, bins + 1)
    
    expected_counts, _ = np.histogram(expected, bins=bin_edges)
    actual_counts, _ = np.histogram(actual, bins=bin_edges)

    # 2. Convert counts to probabilities, adding an epsilon to avoid zero probabilities
    epsilon = 1e-10
    P = actual_counts / len(actual) + epsilon
    Q = expected_counts / len(expected) + epsilon
    
    # 3. Use scipy's kl_div and sum the results to get a single value
    return np.sum(kl_div(P, Q))

# --- Create Mock Data ---
# This section was missing in the previous example
np.random.seed(0)
reference_data = np.random.randn(10000)
live_data_no_drift = np.random.randn(10000)
live_data_drifted = np.random.randn(10000) + 0.8

# --- Calculate KL Divergence ---
kl_no_drift = calculate_kl_divergence(reference_data, live_data_no_drift)
kl_drifted = calculate_kl_divergence(reference_data, live_data_drifted)

print(f"KL Divergence for non-drifted data: {kl_no_drift:.4f}")
print(f"KL Divergence for drifted data:     {kl_drifted:.4f}\n")

print("KL Divergence Interpretation:")
print("KL = 0:    Distributions are identical")
print("KL > 0:    Distributions are different (higher value means more different)")
