"""top-hat, otsu, opening and closing, and connected components are here"""
import cv2
import numpy as np
from config import PipelineParams, WaterDef, CHIP_SIZE
#opencv stuff
def to_gray(img_bgr):
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

def ellipse(size):
    size = max(1, int(size))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))

def white_tophat(gray, se_size):return cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, ellipse(se_size))

def binarize(response, p: PipelineParams):
    if p.threshold_mode == "otsu":_, mask = cv2.threshold(response, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    elif p.threshold_mode == "global":_, mask = cv2.threshold(response, p.global_thresh, 255, cv2.THRESH_BINARY)
    else:raise ValueError(p.threshold_mode)
    return mask

def clean_mask(mask, p: PipelineParams):
    if p.open_size > 1:mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, ellipse(p.open_size))
    if p.close_size > 1:mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, ellipse(p.close_size))
    return mask

#blobby blob blob features
def largest_blob_features(mask, response):
    n, lab, stats, cents = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
    if n <= 1:return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h, area = stats[k]
    cx, cy = cents[k]
    H, W = mask.shape
    blob = lab == k
    m = cv2.moments(blob.astype(np.uint8), binaryImage=True)
    cov = np.array([[m["mu20"], m["mu11"]], [m["mu11"], m["mu02"]]]) / max(m["m00"], 1)
    ev = np.sort(np.linalg.eigvalsh(cov))[::-1]
    elongation = float(np.sqrt(ev[0] / ev[1])) if ev[1] > 1e-6 else float(max(w, h))
    sides = []
    if x == 0: sides.append("left")
    if y == 0: sides.append("top")
    if x + w >= W: sides.append("right")
    if y + h >= H: sides.append("bottom")
    return {
        "area": int(area),
        "elongation": elongation,
        "touched_sides": sides,
        "n_sides": len(sides),
        "centroid_dist": float(np.hypot(cx - W / 2, cy - H / 2)),
        "bbox": (int(x), int(y), int(w), int(h)),
        "mean_response": float(response[blob].mean()),
        "n_blobs": int(n - 1),}

def border_ok(feat, p: PipelineParams):
    if p.border_mode == "strict":return feat["n_sides"] == 0
    if p.border_mode == "one_side":return feat["n_sides"] <= 1
    if p.border_mode == "centroid":return feat["centroid_dist"] <= p.centroid_max_dist
    if p.border_mode == "none":return True
    raise ValueError(p.border_mode)

#water mask
def local_std(gray, win):
    g = gray.astype(np.float32)
    mean = cv2.blur(g, (win, win))
    sq = cv2.blur(g * g, (win, win))
    return np.sqrt(np.maximum(sq - mean * mean, 0))

def water_mask(img_bgr, wd: WaterDef):
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    s, v = hsv[..., 1], hsv[..., 2]
    std = local_std(to_gray(img_bgr), wd.std_window)
    return (v <= wd.v_max) & (s <= wd.s_max) & (std <= wd.std_max)

#post full chip
def process_chip(img_bgr, p: PipelineParams, wd: WaterDef = None, keep_images=False):
    gray = to_gray(img_bgr)
    response = white_tophat(gray, p.se_size) if p.use_tophat else gray
    info = {"peak_response": float(np.percentile(response, p.tophat_percentile))}
    mask = clean_mask(binarize(response, p), p)
    info["blob"] = largest_blob_features(mask, response)
    if wd is not None:info["water_frac"] = float(water_mask(img_bgr, wd).mean())
    if keep_images:info["response_img"], info["mask_img"] = response, mask
    return info

def decide(info, p: PipelineParams):
    if p.use_land_rule and info.get("water_frac", 1.0) < p.min_water_frac:return 0, "land"
    if p.use_tophat and info["peak_response"] < p.min_tophat:return 0, "empty_water"
    b = info["blob"]
    if b is None:return 0, "no_blob"
    if b["area"] < p.area_min:return 0, "area_low"
    if b["area"] > p.area_max:return 0, "area_high"
    if not border_ok(b, p):return 0, "border"
    return 1, "ship"

def predict(images, p: PipelineParams, wd: WaterDef = None):
    preds, reasons, infos = [], [], []
    for img in images:
        info = process_chip(img, p, wd)
        y, r = decide(info, p)
        preds.append(y); reasons.append(r); infos.append(info)
    return np.array(preds), reasons, infos
