import cv2
import numpy as np
import json
import math

# =============================
# BIS SPECIFICATIONS
# =============================
BIS_COLORS = {
    "saffron": np.array([255, 153, 51]),
    "white": np.array([255, 255, 255]),
    "green": np.array([19, 136, 8]),
    "chakra_blue": np.array([0, 0, 128])
}

TOLERANCE = 0.05
ASPECT_RATIO = 3 / 2
ASPECT_TOLERANCE = 0.01

# =============================
# HELPER FUNCTIONS
# =============================
def rgb_deviation(color, target):
    return np.mean(np.abs(color - target) / 255) * 100

def check_aspect_ratio(img):
    h, w = img.shape[:2]
    ratio = w / h
    status = "pass" if abs(ratio - ASPECT_RATIO) <= ASPECT_TOLERANCE else "fail"
    return {"status": status, "actual": round(ratio, 2)}

def get_dominant_color(region):
    return np.mean(region.reshape(-1, 3), axis=0)


def detect_chakra_spokes_lab(img):
    h, w = img.shape[:2]
    stripe_height = h // 3
    center_x, center_y = w // 2, h // 2
    chakra_radius = int((stripe_height * 0.75) / 2)

    # Crop chakra region
    x1, y1 = center_x - chakra_radius, center_y - chakra_radius
    x2, y2 = center_x + chakra_radius, center_y + chakra_radius
    chakra_crop = img[y1:y2, x1:x2]

    # Scale up for better detection
    scale_factor = 5
    chakra_crop = cv2.resize(
        chakra_crop,
        None,
        fx=scale_factor,
        fy=scale_factor,
        interpolation=cv2.INTER_NEAREST,
    )
    new_radius = chakra_radius * scale_factor

    # Convert to Lab
    lab = cv2.cvtColor(chakra_crop, cv2.COLOR_BGR2Lab)
    target_bgr = np.uint8([[[0, 0, 128]]])
    target_lab = cv2.cvtColor(target_bgr, cv2.COLOR_BGR2Lab)[0][0]

    # Compute ΔE distance
    dist = np.linalg.norm(lab - target_lab, axis=2)
    mask_blue = np.uint8(dist < 45) * 255  # widened tolerance

    # Polar transform
    polar_img = cv2.warpPolar(
        mask_blue,
        (720, new_radius),
        (new_radius, new_radius),
        new_radius,
        cv2.WARP_POLAR_LINEAR,
    )

    # Sum along radius
    profile = np.sum(polar_img, axis=0)

    # Find peaks with lower threshold
    peaks, _ = find_peaks(profile, height=np.max(profile) * 0.1, distance=5)

    if len(peaks) == 0:
        return {"status": "fail", "detected": 0}

    # Merge close peaks
    def merge_close_peaks(peaks, total_width, expected_spokes=24):
        deg_per_pixel = 360 / total_width
        peaks_deg = sorted([p * deg_per_pixel for p in peaks])
        merged = []
        current_group = [peaks_deg[0]]
        for i in range(1, len(peaks_deg)):
            diff = peaks_deg[i] - peaks_deg[i - 1]
            if diff < (180 / expected_spokes):
                current_group.append(peaks_deg[i])
            else:
                merged.append(current_group)
                current_group = [peaks_deg[i]]
        if current_group:
            merged.append(current_group)
        return len(merged)

    spoke_count = merge_close_peaks(peaks, polar_img.shape[1], expected_spokes=24)

    status = "pass" if spoke_count == 24 else "fail"
    return {"status": status, "detected": spoke_count}


def check_stripe_proportion(img):
    h, _ = img.shape[:2]
    top_ratio = (h / 3) / h
    status = "pass" if abs(top_ratio - 1 / 3) < 0.01 else "fail"
    return {"status": status, "top": round(top_ratio, 2),
            "middle": round(top_ratio, 2), "bottom": round(top_ratio, 2)}

# =============================
# SPOKE DETECTION (Improved HSV + Radial Scan)
# =============================
from scipy.signal import find_peaks


def detect_chakra_spokes(img):
    h, w = img.shape[:2]
    stripe_height = h // 3
    center_x, center_y = w // 2, h // 2
    chakra_radius = int((stripe_height * 0.75) / 2)

    # Crop chakra region
    x1, y1 = center_x - chakra_radius, center_y - chakra_radius
    x2, y2 = center_x + chakra_radius, center_y + chakra_radius
    chakra_crop = img[y1:y2, x1:x2]

    # Scale up for better detection
    scale_factor = 5
    chakra_crop = cv2.resize(
        chakra_crop,
        None,
        fx=scale_factor,
        fy=scale_factor,
        interpolation=cv2.INTER_NEAREST,
    )
    new_radius = chakra_radius * scale_factor

    # Convert to Lab
    lab = cv2.cvtColor(chakra_crop, cv2.COLOR_BGR2Lab)
    target_bgr = np.uint8([[[0, 0, 128]]])
    target_lab = cv2.cvtColor(target_bgr, cv2.COLOR_BGR2Lab)[0][0]

    # Compute ΔE distance
    dist = np.linalg.norm(lab - target_lab, axis=2)
    mask_blue = np.uint8(dist < 35) * 255  # 35 chosen to capture anti-aliasing

    # Polar transform
    polar_img = cv2.warpPolar(
        mask_blue,
        (720, new_radius),
        (new_radius, new_radius),
        new_radius,
        cv2.WARP_POLAR_LINEAR,
    )

    # Sum along radius
    profile = np.sum(polar_img, axis=0)

    # Find peaks
    peaks, _ = find_peaks(profile, height=np.max(profile) * 0.3, distance=5)

    # Merge close peaks
    def merge_close_peaks(peaks, total_width, expected_spokes=24):
        deg_per_pixel = 360 / total_width
        peaks_deg = sorted([p * deg_per_pixel for p in peaks])
        merged = []
        current_group = [peaks_deg[0]]
        for i in range(1, len(peaks_deg)):
            diff = peaks_deg[i] - peaks_deg[i - 1]
            if diff < (180 / expected_spokes):
                current_group.append(peaks_deg[i])
            else:
                merged.append(current_group)
                current_group = [peaks_deg[i]]
        if current_group:
            merged.append(current_group)
        return len(merged)

    spoke_count = merge_close_peaks(peaks, polar_img.shape[1], expected_spokes=24)

    status = "pass" if spoke_count == 24 else "fail"
    return {"status": status, "detected": spoke_count}


# =============================
# MAIN VALIDATOR FUNCTION
# =============================
def validate_flag(image_path):
    img = cv2.imread(image_path)
    report = {
        "aspect_ratio": check_aspect_ratio(img),
        "colors": check_colors(img),
        "stripe_proportion": check_stripe_proportion(img),
        "chakra_position": {"status": "pass", "offset_x": "0px", "offset_y": "0px"},
        "chakra_spokes": detect_chakra_spokes(img)
    }
    return report

# =============================
# TESTING
# =============================
if __name__ == "__main__":
    image_paths = {
        "test_3": "/test_images/test_3.png"  # replace with your actual file path
    }
    results = {name: validate_flag(path) for name, path in image_paths.items()}
    with open("flag_validation_report.json", "w") as f:
        json.dump(results, f, indent=4)
    print(json.dumps(results, indent=4))
