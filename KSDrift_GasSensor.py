import numpy as np
import pandas as pd
import requests
import zipfile
import io
from alibi_detect.cd import KSDrift

# --- 1. Download and Prepare the Real-World Dataset ---

print("Downloading the Gas Sensor Array Drift Dataset...")

# URL for the dataset from the UCI Machine Learning Repository
url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/00224/Dataset.zip'

try:
    # Download the ZIP file into memory
    r = requests.get(url)
    r.raise_for_status()
    
    # Create a file-like object from the downloaded content
    z = zipfile.ZipFile(io.BytesIO(r.content))
    
    # The files are inside a 'Dataset' directory. Let's find all .dat files.
    all_files = z.namelist()
    dat_files = sorted([f for f in all_files if f.endswith('.dat') and 'Dataset/' in f])
    print('dat_files = ', dat_files)
    
    if len(dat_files) < 7:
        raise ValueError("Could not find enough .dat files in the expected directory structure.")

    # Select the correct paths for an early and a later batch
    ref_path = dat_files[0]   # This should be 'Dataset/batch1.dat'
    test_path = dat_files[1]  # This should be 'Dataset/batch2.dat'
    
    print(f"Dataset downloaded. Processing '{ref_path}' and '{test_path}'...")

    # Load Batch 1 (our reference data) using the correct path
    df_ref = pd.read_csv(z.open(ref_path), sep=' ', header=None)
    X_ref = df_ref.iloc[:, 1:].values
    
    # Load Batch 7 (our test data) using the correct path
    df_test_drift = pd.read_csv(z.open(test_path), sep=' ', header=None)
    X_test_drift = df_test_drift.iloc[:, 1:].values
    
    print("\nData successfully loaded:")
    print(f"Reference data shape ({ref_path}): {X_ref.shape}")
    print(f"Test data shape ({test_path}): {X_test_drift.shape}")
    print("-" * 20)

except requests.exceptions.RequestException as e:
    print(f"Error downloading the dataset: {e}")
    exit()
except Exception as e:
    print(f"An error occurred during data processing: {e}")
    exit()


# --- 2. Initialize and Run the Drift Detector ---

# Initialize the KSDrift detector with the reference data from Batch 1
print("Initializing KS drift detector...")
drift_detector = KSDrift(
    x_ref=X_ref,
    p_val=0.05
)
print("Detector initialized.")
print("-" * 20)


# Test for drift by comparing Batch 1 with Batch 7
print(f"Making prediction on the drifted dataset ({test_path})...")
prediction_drift = drift_detector.predict(X_test_drift)

is_drift = prediction_drift['data']['is_drift']
p_values = prediction_drift['data']['p_val']

print(f"\nOverall drift detected: {is_drift == 1}")
print(f"Lowest p-value across all sensor features: {np.min(p_values):.4f}")

drifted_features = np.sum(p_values < drift_detector.p_val)
print(f"Number of sensor features that have drifted: {drifted_features} out of {X_ref.shape[1]}")

if is_drift == 1:
    print(f"\nThe result confirms that significant concept drift has occurred between the two batches.")
else:
    print("\nThe result indicates no significant concept drift was detected.")
