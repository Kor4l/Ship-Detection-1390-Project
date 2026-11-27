import cv2
import numpy as np
import matplotlib.pyplot as plt
import pipeline as P

data_path = r"C:\Users\16585\Desktop\archive\shipsnet\shipsnet"

X, y, names = P.load_dataset(data_path)

tr, va, te = P.stratified_split(y, seed=0)

# Select a training ship image
ship_indices = tr[y[tr] == 1]
index = ship_indices[0]

img = X[index]

# Parameters from Experiment 3
params = P.DEFAULT_PARAMS.copy()

params["use_tophat"] = True
params["tophat_ksize"] = 51
params["open_ksize"] = 1
params["close_ksize"] = 5
params["water_max_v"] = 170
params["water_max_s"] = 140
params["water_max_std"] = 10
params["water_std_ksize"] = 7

# Original image
rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# Grayscale
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# White Top-hat
response = P.response_image(img, params)

# Otsu thresholding
threshold, otsu = cv2.threshold(
    response, 0, 255,
    cv2.THRESH_BINARY + cv2.THRESH_OTSU
)

# Morphological closing
mask = P.binary_mask(response, params)

# Largest connected component
n, labels, stats, centroids = cv2.connectedComponentsWithStats(
    mask, connectivity=8
)

largest = np.zeros_like(mask)

if n > 1:
    largest_index = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    largest[labels == largest_index] = 255

# Water mask
v, s, std = P.water_pixel_parts(
    img, params["water_std_ksize"]
)

water = (
    (v <= params["water_max_v"]) &
    (s <= params["water_max_s"]) &
    (std <= params["water_max_std"])
)

# Extract features
features = P.extract_features(img, params)

print("Selected image:", names[index])
print("Ground truth:", y[index])
print("Otsu threshold:", threshold)

print("\nExtracted Features")
print("-----------------------------")

for name in P.FEATURE_NAMES:
    print(name, ":", features[name])

# Display pipeline stages
fig, axes = plt.subplots(2, 4, figsize=(14, 7))

axes[0, 0].imshow(rgb)
axes[0, 0].set_title("1. Original RGB")

axes[0, 1].imshow(gray, cmap="gray", vmin=0, vmax=255)
axes[0, 1].set_title("2. Grayscale")

axes[0, 2].imshow(response, cmap="gray", vmin=0, vmax=255)
axes[0, 2].set_title("3. White Top-hat")

axes[0, 3].imshow(otsu, cmap="gray")
axes[0, 3].set_title("4. Otsu Thresholding")

axes[1, 0].imshow(mask, cmap="gray")
axes[1, 0].set_title("5. Morphological Closing")

axes[1, 1].imshow(largest, cmap="gray")
axes[1, 1].set_title("6. Largest Component")

axes[1, 2].imshow(water, cmap="gray")
axes[1, 2].set_title("7. Water Mask")

axes[1, 3].axis("off")

for ax in axes.flat:
    ax.axis("off")

plt.tight_layout()
plt.savefig("pipeline_stages.png", dpi=300, bbox_inches="tight")
plt.show()