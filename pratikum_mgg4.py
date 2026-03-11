import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage import exposure
from skimage.measure import shannon_entropy
import pandas as pd

# ======================================
# LOAD IMAGES (GRAYSCALE)
# ======================================

under = cv2.imread("underexposed.jpeg", cv2.IMREAD_GRAYSCALE)
over = cv2.imread("overexposed.jpeg", cv2.IMREAD_GRAYSCALE)
illum = cv2.imread("illumination.jpeg", cv2.IMREAD_GRAYSCALE)

images = {
    "Underexposed": under,
    "Overexposed": over,
    "Uneven Illumination": illum
}

print("=== DIGITAL IMAGE PROCESSING PIPELINE ===")

# ======================================
# POINT PROCESSING
# ======================================

def negative_transform(img):
    return 255 - img


def log_transform(img):
    img_float = img.astype(np.float32)
    c = 255 / np.log(1 + np.max(img_float))
    log_img = c * np.log(1 + img_float)
    return log_img.astype(np.uint8)


def gamma_transform(img, gamma):
    norm = img / 255.0
    gamma_img = np.power(norm, gamma)
    return (gamma_img * 255).astype(np.uint8)


# ======================================
# CONTRAST STRETCHING
# ======================================

def contrast_stretch_manual(img):
    r_min = np.min(img)
    r_max = np.max(img)
    stretched = (img - r_min) * (255 / (r_max - r_min))
    return stretched.astype(np.uint8)


def contrast_stretch_auto(img):
    p2, p98 = np.percentile(img, (2, 98))
    return exposure.rescale_intensity(img, in_range=(p2, p98))


# ======================================
# HISTOGRAM BASED METHODS
# ======================================

def histogram_equalization(img):
    return cv2.equalizeHist(img)


def clahe_equalization(img):
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(img)


# ======================================
# METRIC FUNCTIONS
# ======================================

def contrast_ratio(img):
    return np.max(img) - np.min(img)


def entropy_metric(img):
    return shannon_entropy(img)


# ======================================
# MAIN PROCESS LOOP
# ======================================

for name, img in images.items():

    print("\n==============================")
    print("PROCESSING:", name)
    print("==============================")

    # ----------------------------------
    # STORE RESULTS
    # ----------------------------------

    results = {}

    results["Original"] = img
    results["Negative"] = negative_transform(img)
    results["Log Transform"] = log_transform(img)

    results["Gamma 0.5"] = gamma_transform(img, 0.5)
    results["Gamma 1.5"] = gamma_transform(img, 1.5)
    results["Gamma 2.5"] = gamma_transform(img, 2.5)

    results["Stretch Manual"] = contrast_stretch_manual(img)
    results["Stretch Auto"] = contrast_stretch_auto(img)

    results["Histogram Equalization"] = histogram_equalization(img)
    results["CLAHE"] = clahe_equalization(img)


    # ======================================
    # VISUAL INSPECTION WINDOW
    # ======================================

    plt.figure(figsize=(16, 8))

    for i, (title, image) in enumerate(results.items()):
        plt.subplot(2, 5, i + 1)
        plt.imshow(image, cmap='gray')
        plt.title(title)
        plt.axis("off")

    plt.suptitle(f"Visual Inspection - {name}")
    plt.tight_layout()
    plt.show()


    # ======================================
    # HISTOGRAM COMPARISON
    # ======================================

    plt.figure(figsize=(14, 8))

    for i, (title, image) in enumerate(results.items()):
        plt.subplot(2, 5, i + 1)
        plt.hist(image.ravel(), 256, [0, 256])
        plt.title(title)

    plt.suptitle(f"Histogram Comparison - {name}")
    plt.tight_layout()
    plt.show()


    # ======================================
    # METRIC TABLE (CONTRAST + ENTROPY + SNR)
    # ======================================

    metric_rows = []

    def snr(original, processed):
        noise = original.astype(np.float32) - processed.astype(np.float32)
        signal_power = np.mean(original.astype(np.float32) ** 2)
        noise_power = np.mean(noise ** 2)
        if noise_power == 0:
            return 0
        return 10 * np.log10(signal_power / noise_power)

    for title, image in results.items():
        if title == "Original":
            snr_val = 0
        else:
            snr_val = snr(img, image)

        metric_rows.append([
            title,
            contrast_ratio(image),
            entropy_metric(image),
            snr_val
        ])

    df = pd.DataFrame(metric_rows, columns=[
        "Method",
        "Contrast Ratio",
        "Entropy",
        "SNR"
    ])

    print("Metric Comparison")
    print(df.to_string(index=False))


    # ======================================
    # BAR GRAPH: ENTROPY
    # ======================================

    plt.figure(figsize=(10, 5))
    plt.bar(df["Method"], df["Entropy"])
    plt.xticks(rotation=45)
    plt.title(f"Entropy Comparison - {name}")
    plt.tight_layout()
    plt.show()


    # ======================================
    # BAR GRAPH: CONTRAST
    # ======================================

    plt.figure(figsize=(10, 5))
    plt.bar(df["Method"], df["Contrast Ratio"])
    plt.xticks(rotation=45)
    plt.title(f"Contrast Ratio Comparison - {name}")
    plt.tight_layout()
    plt.show()


print("\n=== PROCESSING FINISHED ===")
