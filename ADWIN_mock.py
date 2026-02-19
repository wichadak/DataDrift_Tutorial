import numpy as np
from river import drift 

# Initialize the ADWIN drift detector.
# The 'delta' parameter controls the confidence level of the test.
# A smaller delta means the detector is stricter and requires stronger evidence to signal a drift.
# The default of 0.002 is a good starting point.
adwin = drift.ADWIN(delta=0.002)

# We will generate a stream of 2000 data points.
n_samples = 2000
# The drift will occur exactly halfway through the stream.
drift_point = 1000

# Define the probabilities for the two concepts
p_before_drift = 0.1  # Low "error rate" before the drift
p_after_drift = 0.7   # High "error rate" after the drift

# Store the data stream and a flag for when drift is found
data_stream = []
drift_detected_at = -1

print("--- Starting ADWIN Simulation ---")
print(f"Data stream will have {n_samples} points.")
print(f"Drift will be introduced at index {drift_point}.")
print(f"Probability of '1' before drift: {p_before_drift}")
print(f"Probability of '1' after drift:  {p_after_drift}\n")


# --- 2. Run the Stream and Detect Drift ---
for i in range(n_samples):
    # Determine which distribution to draw from
    if i < drift_point:
        # Generate a data point from the "before drift" distribution
        data_point = np.random.choice([0, 1], p=[1 - p_before_drift, p_before_drift])
    else:
        # After the drift point, use the new distribution
        data_point = np.random.choice([0, 1], p=[1 - p_after_drift, p_after_drift])

    # Let's print a message when the actual drift is introduced
    if i == drift_point:
        print(f"--- Index {i}: Concept drift is introduced into the data stream ---")

    # Add the new data point to our stream history
    data_stream.append(data_point)

    # Update ADWIN with the new data point.
    # This is the core step. ADWIN processes the data here.
    adwin.update(data_point)

    # Check if a drift was detected.
    # The 'adwin.drift_detected' flag is True for exactly one time step after a change is found.
    if adwin.drift_detected:
        # This is the "Aha!" moment. ADWIN has found the change.
        print(f"\n[!!!] Drift detected at index {i} with input value {data_point}!")
        print(f"      ADWIN's window has been reset.\n")
        # Store the index for our summary later
        if drift_detected_at == -1: # Store only the first detection
            drift_detected_at = i


# --- 3. Final Summary and Analysis ---
print("\n--- Simulation Complete: Summary ---")

if drift_detected_at != -1:
    detection_delay = drift_detected_at - drift_point
    print(f"Drift was introduced at index: {drift_point}")
    print(f"ADWIN detected the drift at index: {drift_detected_at}")
    print(f"Detection Delay: {detection_delay} data points")
else:
    print("No drift was detected in the stream.")

# ADWIN's 'width' attribute shows the current size of its adaptive window.
# After detecting drift, the window becomes very small as it "forgets" the old data.
print(f"Final size of ADWIN's window: {adwin.width} elements")

# ADWIN also provides an estimate of the mean for the data currently in its window.
# This should be close to our "after drift" probability.
print(f"ADWIN's estimated mean for the current window: {adwin.estimation:.4f}")

