import cv2
import numpy as np
import matplotlib.pyplot as plt

def within_tolerance(color, target, tol=0.05):
    """Check if a color is within ±5% RGB tolerance of the target."""
    return all(abs(c - t) <= tol * 255 for c, t in zip(color, target))

def validate_flag(image_path):
    # ---- Load image ----
    img_root = cv2.imread(image_path)
    img = cv2.cvtColor(img_root, cv2.COLOR_BGR2RGB)
    h, w, _ = img.shape
    report = {}

    # ======================================================
    # 1. Aspect Ratio Check (3:2 ±1%)
    # ======================================================
    aspect_ratio = w / h
    expected = 3 / 2
    report["Aspect Ratio"] = abs(aspect_ratio - expected) <= 0.01 * expected

    # ======================================================
    # 2. Stripe Proportion Check
    # ======================================================
    stripe_height = h // 3
    top_band = img[0:stripe_height, :, :]
    mid_band = img[stripe_height:2*stripe_height, :, :]
    bottom_band = img[2*stripe_height:h, :, :]

    report["Stripe Proportions"] = (
        abs(top_band.shape[0] - stripe_height) <= 1 and
        abs(mid_band.shape[0] - stripe_height) <= 1 and
        abs(bottom_band.shape[0] - stripe_height) <= 1
    )

    # ======================================================
    # 3. Color Accuracy Check
    # ======================================================
    saffron_avg = np.mean(top_band.reshape(-1, 3), axis=0)
    white_avg   = np.mean(mid_band.reshape(-1, 3), axis=0)
    green_avg   = np.mean(bottom_band.reshape(-1, 3), axis=0)

    saffron_ref = np.array([255, 153, 51])   # #FF9933
    white_ref   = np.array([255, 255, 255])  # #FFFFFF
    green_ref   = np.array([8, 136, 19])     # #138808

    report["Color Accuracy"] = (
        within_tolerance(saffron_avg[::-1], saffron_ref[::-1]) and
        within_tolerance(white_avg[::-1], white_ref[::-1]) and
        within_tolerance(green_avg[::-1], green_ref[::-1])
    )

    # ======================================================
    # 4. Ashoka Chakra Check (Shape + Blue Color)
    # ======================================================
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    gray = cv2.medianBlur(gray, 5)

    circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1.2, minDist=100,
                               param1=100, param2=30, minRadius=20, maxRadius=200)

    chakra_ok = False
    chakra_color_ok = False
    if circles is not None:
        circles = np.uint16(np.around(circles))
        cx, cy, r = circles[0][0]

        # Expected Chakra diameter = 3/4 of white stripe height
        expected_d = 0.75 * stripe_height
        chakra_ok = abs(2*r - expected_d) <= 0.05 * expected_d
        chakra_ok &= (stripe_height <= cy <= 2*stripe_height)

        # ---- Extract Chakra region and check blue color ----
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(mask, (cx, cy), r, 255, -1)
        chakra_pixels = img[mask == 255]

        avg_blue = np.mean(chakra_pixels, axis=0)  # average [R,G,B]
        blue_ref = np.array([0, 0, 128])  # Navy blue

        chakra_color_ok = within_tolerance(avg_blue[::-1], blue_ref[::-1])

        # ---- Draw Chakra + 24 spokes ----
        cv2.circle(img, (cx, cy), r, (255, 0, 0), 2)
        for k in range(24):
            angle = 2 * np.pi * k / 24
            x2 = int(cx + r * np.cos(angle))
            y2 = int(cy + r * np.sin(angle))
            cv2.line(img, (cx, cy), (x2, y2), (0, 0, 255), 2)

    report["Ashoka Chakra"] = chakra_ok
    report["Chakra Color"] = chakra_color_ok

    return report


# Example usage:
report = validate_flag("test_images/test_1.png")
print("Validation Report:", report)

report1 = validate_flag("test_images/test_2.png")
print("Validation Report for test_2:", report1)

report2 = validate_flag("test_images/test_3.png")
print("Validation Report for test_3:", report2)

report3 = validate_flag("test_images/test_4.png")
print("Validation Report for test_4:", report3)
