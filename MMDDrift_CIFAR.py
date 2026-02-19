import numpy as np
import torch
import torchvision
from torchvision import transforms
from alibi_detect.cd import MMDDrift

# --- 1. Setup: Device and Pre-trained Model ---

print("Setting up device and loading pre-trained model...")
# Set device to GPU if available, otherwise CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load a pre-trained ResNet18 model
model = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT)
# We remove the final classification layer to use it as a feature extractor
model.fc = torch.nn.Identity()
model.to(device)
model.eval() # Set model to evaluation mode
print("ResNet18 feature extractor ready.")
print("-" * 20)


# --- 2. Data Loading and Preprocessing ---

print("Loading and preparing CIFAR-10 dataset...")
# Standard transformations for CIFAR-10
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

# Load dataset
cifar_train = torchvision.datasets.CIFAR10(root="./data", train=True, download=True, transform=transform)

# We'll use a subset of the data for speed
n_samples = 2000
data_loader = torch.utils.data.DataLoader(cifar_train, batch_size=n_samples, shuffle=True)
images, _ = next(iter(data_loader)) # Get a batch of 2000 images

# Split the data
X_ref_imgs = images[:1000]
X_test_imgs_orig = images[1000:1500]  # No drift
X_test_imgs_drift = images[1500:]     # Will be drifted

# Create the drifted data by increasing brightness
print("Simulating drift by increasing image brightness...")
# The brightness_factor > 1 makes images brighter.
X_test_imgs_drift = transforms.functional.adjust_brightness(X_test_imgs_drift, brightness_factor=1.5)

print(f"Reference images shape: {X_ref_imgs.shape}")
print(f"Drifted test images shape: {X_test_imgs_drift.shape}")
print("-" * 20)


# --- 3. Feature Extraction ---

@torch.no_grad() # Disable gradient calculations for efficiency
def get_embeddings(model, images, device):
    """Helper function to get embeddings from the model."""
    images = images.to(device)
    return model(images).cpu().numpy()

print("Extracting feature embeddings from images...")
# Get embeddings for the reference set
X_ref_emb = get_embeddings(model, X_ref_imgs, device)
# Get embeddings for the set with no drift
X_test_no_drift_emb = get_embeddings(model, X_test_imgs_orig, device)
# Get embeddings for the set WITH drift (brightened images)
X_test_drift_emb = get_embeddings(model, X_test_imgs_drift, device)

print(f"Shape of reference embeddings: {X_ref_emb.shape}")
print(f"Shape of drifted test embeddings: {X_test_drift_emb.shape}")
print("-" * 20)


# --- 4. Drift Detection on Embeddings ---

print("Initializing MMD drift detector (using PyTorch backend)...")
drift_detector = MMDDrift(
    x_ref=X_ref_emb,
    p_val=0.05,
    backend='pytorch'
)
print("Detector initialized.")
print("-" * 20)

# Test on the drifted embeddings (Original vs. Brightened)
print("Making prediction on the drifted dataset (Original vs. Brightened)...")
prediction_drift = drift_detector.predict(X_test_drift_emb)
is_drift = prediction_drift['data']['is_drift']
p_value = prediction_drift['data']['p_val']

print(f"\nOverall drift detected: {is_drift == 1}")
print(f"P-value: {p_value:.4f}")
if is_drift == 1:
    print("The result confirms that the brightened images have drifted from the original ones.")
else:
    print("The result indicates no significant drift was detected.")
print("-" * 20)

# Test on the non-drifted embeddings (Original vs. Original)
print("Making prediction on the non-drifted dataset (Original vs. Original)...")
prediction_no_drift = drift_detector.predict(X_test_no_drift_emb)
is_drift_no = prediction_no_drift['data']['is_drift']
p_value_no = prediction_no_drift['data']['p_val']

print(f"\nOverall drift detected: {is_drift_no == 1}")
print(f"P-value: {p_value_no:.4f}")
if is_drift_no == 1:
    print("The result indicates that drift has occurred.")
else:
    print("The result indicates no significant drift was detected, as expected.")
