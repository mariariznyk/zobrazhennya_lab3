import os
import sys
import cv2
import math
import numpy as np
from scipy.optimize import least_squares


SUPPORTED_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def print_menu():
    print("\n=== PANORAMA STITCHING MENU ===")
    print("1. Build panorama from folder")
    print("2. Show loaded image list")
    print("3. Change folder path")
    print("4. Exit")


def get_image_paths(folder_path):
    if not os.path.isdir(folder_path):
        return []
    files = []
    for name in sorted(os.listdir(folder_path)):
        if name.lower().endswith(SUPPORTED_EXTENSIONS):
            files.append(os.path.join(folder_path, name))
    return files


def load_images(folder_path):
    paths = get_image_paths(folder_path)
    images = []
    valid_paths = []

    for path in paths:
        image = cv2.imread(path)
        if image is not None:
            images.append(image)
            valid_paths.append(path)

    return valid_paths, images


def create_feature_detector():
    return cv2.ORB_create(
        nfeatures=5000,
        scaleFactor=1.2,
        nlevels=8,
        edgeThreshold=31,
        patchSize=31,
        fastThreshold=10
    )


def detect_and_describe(image, detector):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    keypoints, descriptors = detector.detectAndCompute(gray, None)
    return keypoints, descriptors


def match_descriptors(desc1, desc2, ratio=0.75):
    if desc1 is None or desc2 is None:
        return []

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    knn_matches = matcher.knnMatch(desc1, desc2, k=2)

    good_matches = []
    for pair in knn_matches:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < ratio * n.distance:
            good_matches.append(m)

    good_matches = sorted(good_matches, key=lambda x: x.distance)
    return good_matches


def points_from_matches(kp1, kp2, matches):
    pts1 = np.float32([kp1[m.queryIdx].pt for m in matches])
    pts2 = np.float32([kp2[m.trainIdx].pt for m in matches])
    return pts1, pts2


def reprojection_residuals(h_flat, src_pts, dst_pts):
    H = h_flat.reshape(3, 3)
    src_h = np.hstack([src_pts, np.ones((len(src_pts), 1))])
    projected = (H @ src_h.T).T
    projected = projected[:, :2] / projected[:, 2:3]
    residuals = (projected - dst_pts).ravel()
    return residuals


def refine_homography_least_squares(H_init, src_pts, dst_pts):
    h0 = H_init.reshape(-1)

    def constraint_scale(h):
        if abs(h[-1]) < 1e-12:
            h[-1] = 1.0
        return h / h[-1]

    h0 = constraint_scale(h0)

    result = least_squares(
        reprojection_residuals,
        h0,
        method="lm",
        args=(src_pts, dst_pts),
        max_nfev=200
    )

    H_refined = result.x.reshape(3, 3)
    if abs(H_refined[2, 2]) > 1e-12:
        H_refined = H_refined / H_refined[2, 2]
    return H_refined


def estimate_homography_ransac(kp1, kp2, matches, ransac_thresh=4.0):
    if len(matches) < 4:
        return None, None, None, None

    src_pts, dst_pts = points_from_matches(kp1, kp2, matches)

    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, ransac_thresh)
    if H is None or mask is None:
        return None, None, None, None

    mask = mask.ravel().astype(bool)
    inlier_src = src_pts[mask]
    inlier_dst = dst_pts[mask]

    if len(inlier_src) < 4:
        return None, None, None, None

    H_refined = refine_homography_least_squares(H, inlier_src, inlier_dst)
    return H_refined, mask, src_pts, dst_pts


def build_pairwise_transform(img_left, img_right):
    detector = create_feature_detector()

    kp_left, desc_left = detect_and_describe(img_left, detector)
    kp_right, desc_right = detect_and_describe(img_right, detector)

    print(f"Detected keypoints: left={len(kp_left)}, right={len(kp_right)}")

    matches = match_descriptors(desc_right, desc_left, ratio=0.75)
    print(f"Good matches found: {len(matches)}")

    if len(matches) < 4:
        print("Not enough matches to estimate transformation.")
        return None

    H_right_to_left, inlier_mask, _, _ = estimate_homography_ransac(
        kp_right, kp_left, matches, ransac_thresh=4.0
    )

    if H_right_to_left is None:
        print("RANSAC failed to estimate a valid transformation.")
        return None

    inliers = int(np.sum(inlier_mask))
    print(f"RANSAC inliers: {inliers} / {len(matches)}")
    return H_right_to_left


def transform_corners(image, H):
    h, w = image.shape[:2]
    corners = np.float32([
        [0, 0],
        [w, 0],
        [w, h],
        [0, h]
    ]).reshape(-1, 1, 2)
    transformed = cv2.perspectiveTransform(corners, H)
    return transformed.reshape(-1, 2)


def compute_canvas(images, transforms):
    all_corners = []

    for image, H in zip(images, transforms):
        corners = transform_corners(image, H)
        all_corners.append(corners)

    all_corners = np.vstack(all_corners)
    min_x = np.min(all_corners[:, 0])
    min_y = np.min(all_corners[:, 1])
    max_x = np.max(all_corners[:, 0])
    max_y = np.max(all_corners[:, 1])

    shift_x = -min_x if min_x < 0 else 0
    shift_y = -min_y if min_y < 0 else 0

    width = int(math.ceil(max_x + shift_x))
    height = int(math.ceil(max_y + shift_y))

    T = np.array([
        [1, 0, shift_x],
        [0, 1, shift_y],
        [0, 0, 1]
    ], dtype=np.float64)

    return width, height, T


def blend_images(base, overlay):
    base_mask = np.any(base > 0, axis=2)
    overlay_mask = np.any(overlay > 0, axis=2)

    result = base.copy()

    only_overlay = overlay_mask & (~base_mask)
    both = overlay_mask & base_mask

    result[only_overlay] = overlay[only_overlay]
    result[both] = ((base[both].astype(np.float32) + overlay[both].astype(np.float32)) / 2).astype(np.uint8)

    return result


def stitch_images(images):
    if len(images) < 2:
        print("At least two images are required.")
        return None

    n = len(images)
    center_idx = n // 2

    transforms = [None] * n
    transforms[center_idx] = np.eye(3, dtype=np.float64)

    for i in range(center_idx + 1, n):
        print(f"\nEstimating transform for image {i} -> image {i - 1}")
        H = build_pairwise_transform(images[i - 1], images[i])
        if H is None:
            print(f"Failed to register image index {i}.")
            return None
        transforms[i] = transforms[i - 1] @ H

    for i in range(center_idx - 1, -1, -1):
        print(f"\nEstimating transform for image {i} -> image {i + 1}")
        H = build_pairwise_transform(images[i + 1], images[i])
        if H is None:
            print(f"Failed to register image index {i}.")
            return None
        transforms[i] = transforms[i + 1] @ H

    width, height, T = compute_canvas(images, transforms)
    print(f"\nCanvas size: width={width}, height={height}")

    panorama = np.zeros((height, width, 3), dtype=np.uint8)

    for idx, (image, H) in enumerate(zip(images, transforms)):
        print(f"Warping image {idx + 1}/{len(images)}")
        H_total = T @ H
        warped = cv2.warpPerspective(image, H_total, (width, height))
        panorama = blend_images(panorama, warped)

    panorama = crop_black_borders(panorama)
    return panorama


def crop_black_borders(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)
    coords = cv2.findNonZero(thresh)

    if coords is None:
        return image

    x, y, w, h = cv2.boundingRect(coords)
    return image[y:y + h, x:x + w]


def save_panorama(panorama, output_path):
    ok = cv2.imwrite(output_path, panorama)
    return ok


def show_image(window_name, image, max_width=1400, max_height=900):
    if image is None:
        return

    h, w = image.shape[:2]
    scale = min(max_width / w, max_height / h, 1.0)
    if scale < 1.0:
        image = cv2.resize(image, (int(w * scale), int(h * scale)))

    cv2.imshow(window_name, image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def print_image_list(paths):
    if not paths:
        print("No images found.")
        return
    print("\nLoaded images:")
    for i, path in enumerate(paths, start=1):
        print(f"{i}. {path}")


def main():
    folder_path = input("Enter image folder path: ").strip().strip('"')
    last_paths = []
    last_images = []

    while True:
        print_menu()
        choice = input("Select an option: ").strip()

        if choice == "1":
            last_paths, last_images = load_images(folder_path)

            if len(last_images) < 2:
                print("Not enough valid images in the folder.")
                continue

            print(f"\nValid images loaded: {len(last_images)}")
            print_image_list(last_paths)

            panorama = stitch_images(last_images)
            if panorama is None:
                print("Panorama creation failed.")
                continue

            output_name = "panorama_result.jpg"
            output_path = os.path.join(folder_path, output_name)

            if save_panorama(panorama, output_path):
                print(f"\nPanorama saved successfully: {output_path}")
            else:
                print("\nFailed to save panorama.")

            preview = input("Do you want to preview the panorama? (y/n): ").strip().lower()
            if preview == "y":
                show_image("Panorama", panorama)

        elif choice == "2":
            last_paths, last_images = load_images(folder_path)
            print_image_list(last_paths)

        elif choice == "3":
            folder_path = input("Enter new image folder path: ").strip().strip('"')
            print("Folder path updated.")

        elif choice == "4":
            print("Program finished.")
            break

        else:
            print("Invalid option. Please try again.")


if __name__ == "__main__":
    main()