"""
pick_fence_zone.py
Interactive tool to define a 4-point fence zone by clicking on the video frame.

How to use:
  1. Run:  python pick_fence_zone.py
  2. A window will open showing a frame from the video.
  3. Click the 4 corners of the fence in order:
       Click 1 -> top-left
       Click 2 -> top-right
       Click 3 -> bottom-right
       Click 4 -> bottom-left
  4. Once you click the 4th point, the script will automatically save it to config.py and close.
"""

import os
import re
import cv2
import matplotlib.pyplot as plt

import config

INPUT_VIDEO = r"C:\Users\manda\Downloads\perimeter_intrusion\perimeter_intrusion\clideo_editor_2e1ad2f72f524380b8a9974a766ad566.mp4"
CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config.py")

def _save_to_config(poly):
    labels = ["top-left", "top-right", "bottom-right", "bottom-left"]
    poly_str = "[\n"
    for i, (x, y) in enumerate(poly):
        poly_str += f"    ({x}, {y}),   # {labels[i]}\n"
    poly_str += "]"

    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        content = f.read()

    pattern = r"FENCE_ZONE_POLY\s*=\s*\[.*?\]"
    replacement = f"FENCE_ZONE_POLY = {poly_str}"
    new_content = re.sub(pattern, replacement, content, flags=re.DOTALL)

    if new_content == content:
        new_content += f"\nFENCE_ZONE_POLY = {poly_str}\n"

    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        f.write(new_content)

    print(f"\n[SAVED] FENCE_ZONE_POLY successfully updated in config.py!")
    for i, (x, y) in enumerate(poly):
        print(f"  {labels[i]}: ({x}, {y})")

if __name__ == "__main__":
    cap = cv2.VideoCapture(INPUT_VIDEO)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, min(100, total // 4))
    ret, frame = cap.read()
    cap.release()
    
    if not ret:
        print("Error: Could not read frame from video.")
        exit(1)
        
    if getattr(config, "RESIZE_WIDTH", None):
        h, w = frame.shape[:2]
        nw = config.RESIZE_WIDTH
        nh = int(h * nw / w)
        frame = cv2.resize(frame, (nw, nh))
        
    # Convert BGR to RGB for matplotlib
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    print("\n=== Fence Zone Picker ===")
    print("A window will open shortly.")
    print("Click exactly 4 corners of the fence in this order:")
    print("  1. Top-Left\n  2. Top-Right\n  3. Bottom-Right\n  4. Bottom-Left")
    print("If you make a mistake, middle-click or right-click to undo a point.")
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.imshow(frame_rgb)
    ax.set_title("Click 4 corners of the fence zone (TL -> TR -> BR -> BL)\nRight-click to undo a point")
    ax.axis('off')
    
    plt.tight_layout()
    
    # ginput(4) blocks until the user clicks 4 times
    pts = plt.ginput(4, timeout=0, show_clicks=True)
    
    plt.close()
    
    if len(pts) == 4:
        # Convert floats to integers
        poly = [(int(round(x)), int(round(y))) for (x, y) in pts]
        _save_to_config(poly)
        print("\nYou can now run main.py!")
    else:
        print("\n[CANCELLED] You didn't select all 4 points. Nothing was saved.")
