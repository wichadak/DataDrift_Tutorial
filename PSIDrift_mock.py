import numpy as np

def calculate_psi(expected, actual, bins=10):
    """
    Calculates the Population Stability Index (PSI) for two distributions.

    Args:
        expected: A NumPy array of the reference (e.g., training) data.
        actual: A NumPy array of the current (e.g., production) data.
        bins: The number of bins to use.

    Returns:
        The PSI value.
    """
    # 1. Determine the binning strategy from the reference distribution
    # np.histogram returns the counts and the bin edges
    expected_counts, bin_edges = np.histogram(expected, bins=bins)

    # 2. Apply the same bins to the actual distribution
    actual_counts, _ = np.histogram(actual, bins=bin_edges)

    # 3. Calculate the percentage of observations in each bin
    # Add a small epsilon to avoid division by zero
    epsilon = 1e-10
    
    expected_perc = expected_counts / len(expected) + epsilon
    actual_perc = actual_counts / len(actual) + epsilon

    # 4. Calculate the PSI for each bin and sum them up
    psi_value = np.sum((actual_perc - expected_perc) * np.log(actual_perc / expected_perc))
    
    return psi_value

# --- Create Mock Data ---
# Reference data (e.g., from training)
np.random.seed(0)
reference_data = np.random.randn(10000)

# Live data with no drift
live_data_no_drift = np.random.randn(10000)

# Live data with significant drift (mean has shifted)
live_data_drifted = np.random.randn(10000) + 0.8

# --- Calculate PSI ---
psi_no_drift = calculate_psi(reference_data, live_data_no_drift)
psi_drifted = calculate_psi(reference_data, live_data_drifted)

print(f"PSI for non-drifted data: {psi_no_drift:.4f}")
print(f"PSI for drifted data:     {psi_drifted:.4f}\n")

# --- Interpret Results ---
print("PSI Rules of Thumb:")
print("PSI < 0.1:        No significant shift")
print("0.1 <= PSI < 0.25: Minor shift (monitor)")
print("PSI >= 0.25:      Major shift (investigate)")
