#!/usr/bin/env python3
"""
Test script to create a sample face image and verify contour extraction + scaling.
"""
import os
import math
import numpy as np
import cv2

def create_sample_face_image(filename="sample_face.png"):
    # Create a 400x400 blank white image
    img = np.full((400, 400, 3), 255, dtype=np.uint8)
    
    # Draw face outline (ellipse)
    cv2.ellipse(img, (200, 200), (120, 150), 0, 0, 360, (0, 0, 0), 3)
    
    # Left eye
    cv2.circle(img, (150, 160), 20, (0, 0, 0), 2)
    # Right eye
    cv2.circle(img, (250, 160), 20, (0, 0, 0), 2)
    
    # Nose (triangle/line)
    cv2.line(img, (200, 180), (190, 220), (0, 0, 0), 2)
    cv2.line(img, (190, 220), (210, 220), (0, 0, 0), 2)
    
    # Smile (ellipse arc)
    cv2.ellipse(img, (200, 260), (60, 40), 0, 20, 160, (0, 0, 0), 3)
    
    cv2.imwrite(filename, img)
    print(f"Sample face image created at {filename}")

def extract_contours_from_image(image_path, target_width=0.30, target_height=0.25, cx=0.55, cz=0.28, offset=0.08):
    if not os.path.exists(image_path):
        print(f"File {image_path} not found!")
        return []

    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Apply Gaussian Blur + Canny Edge Detection
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    # Find contours
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    raw_filtered = [c for c in contours if len(c) >= 12]

    if not raw_filtered:
        return []

    # 1. Simplify contours to clean polygonal chains
    simplified = []
    for c in raw_filtered:
        epsilon = 0.003 * cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, epsilon, True)
        pts = approx.reshape(-1, 2).astype(float)
        if len(pts) >= 3:
            simplified.append(pts)

    # 2. Sort by length
    simplified.sort(key=lambda p: cv2.arcLength(p.astype(np.float32), True), reverse=True)

    # 3. Deduplicate nearby parallel/inner-outer boundaries
    def are_duplicate_contours(c1, c2, thresh_px=10.0):
        step1 = max(1, len(c1) // 30)
        pts1 = c1[::step1]
        d1 = np.min(np.linalg.norm(pts1[:, None, :] - c2[None, :, :], axis=2), axis=1)
        if np.mean(d1) > thresh_px:
            return False
        step2 = max(1, len(c2) // 30)
        pts2 = c2[::step2]
        d2 = np.min(np.linalg.norm(pts2[:, None, :] - c1[None, :, :], axis=2), axis=1)
        return np.mean(d2) <= thresh_px

    unique_contours = []
    for c in simplified:
        if not any(are_duplicate_contours(c, u, thresh_px=10.0) for u in unique_contours):
            unique_contours.append(c)

    print(f"Extracted {len(contours)} raw contours -> Filtered to {len(unique_contours)} UNIQUE single-pass contours.")

    # Get overall bounding box of all filtered contours
    all_pts = np.vstack([u for u in unique_contours])
    u_min, v_min = all_pts.min(axis=0)
    u_max, v_max = all_pts.max(axis=0)

    img_w = max(1, u_max - u_min)
    img_h = max(1, v_max - v_min)

    # Scale while preserving aspect ratio
    scale = min(target_width / img_w, target_height / img_h)

    fit_w = img_w * scale
    fit_h = img_h * scale

    wx = cx - offset

    raw_paths = []
    total_waypoints = 0

    for pts in unique_contours:
        world_contour = []
        for u, v in pts:
            u_norm = (u - (u_min + u_max) / 2.0)
            v_norm = (v - (v_min + v_max) / 2.0)

            y_world = float(u_norm * scale)
            z_world = float(cz - (v_norm * scale))

            world_contour.append(np.array([wx, y_world, z_world]))

        if np.linalg.norm(world_contour[0] - world_contour[-1]) > 1e-4:
            world_contour.append(world_contour[0].copy())

        raw_paths.append(world_contour)
        total_waypoints += len(world_contour)

    # 4. Nearest neighbor ordering
    ordered_paths = []
    if raw_paths:
        ordered_paths.append(raw_paths[0])
        remaining = raw_paths[1:]
        while remaining:
            curr_end = ordered_paths[-1][-1]
            best_i, best_d = 0, float('inf')
            for i, cand in enumerate(remaining):
                d = np.linalg.norm(cand[0] - curr_end)
                if d < best_d:
                    best_d = d
                    best_i = i
            ordered_paths.append(remaining.pop(best_i))

    print(f"Generated {len(ordered_paths)} single-pass contour paths with {total_waypoints} total waypoints.")
    print(f"Fitted size: width={fit_w:.3f}m, height={fit_h:.3f}m on board (cx={cx}, cz={cz})")
    return ordered_paths

if __name__ == "__main__":
    create_sample_face_image()
    extract_contours_from_image("sample_face.png")
