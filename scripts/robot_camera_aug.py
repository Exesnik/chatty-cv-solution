"""Camera degradation augmentations matching Chatty's robot camera (and wider for hidden profile).

Reference factors modeled:
  - random low-res downscale/upscale (simulating distant small faces)
  - Gaussian defocus blur
  - directional motion blur (head turn)
  - exposure gain, highlight clipping, white balance shift
  - brightness-dependent sensor noise
  - JPEG compression artifacts
"""
import cv2
import numpy as np


def apply_robot_camera_aug(img_bgr: np.ndarray, rng: np.random.Generator, p: float = 0.7) -> np.ndarray:
    if rng.random() > p:
        return img_bgr

    x = img_bgr.copy()
    h, w = x.shape[:2]

    # 1. Occasional downscale-upscale (small face distance variation)
    if rng.random() < 0.5:
        scale = float(rng.uniform(0.35, 0.90))
        nw, nh = max(16, int(round(w * scale))), max(16, int(round(h * scale)))
        x = cv2.resize(x, (nw, nh), interpolation=cv2.INTER_AREA)
        x = cv2.resize(x, (w, h), interpolation=cv2.INTER_LINEAR)

    # 2. Defocus Gaussian blur
    if rng.random() < 0.6:
        sigma = float(rng.uniform(0.3, 1.5))
        x = cv2.GaussianBlur(x, (0, 0), sigma)

    # 3. Motion blur (wider than candidate profile for hidden robustness)
    if rng.random() < 0.45:
        length = int(rng.integers(2, 7))
        k = np.zeros((length, length), dtype=np.float32)
        k[length // 2, :] = 1.0 / length
        angle = float(rng.uniform(0, 180))
        rot = cv2.getRotationMatrix2D(((length - 1) / 2.0, (length - 1) / 2.0), angle, 1.0)
        k = cv2.warpAffine(k, rot, (length, length))
        k /= max(float(k.sum()), 1e-6)
        x = cv2.filter2D(x, -1, k)

    # 4. Exposure, white balance, highlight clip
    f = x.astype(np.float32) / 255.0
    gain = float(rng.uniform(0.65, 1.45))
    wb = float(rng.uniform(0.85, 1.15))
    clip_white = float(rng.uniform(0.88, 1.0))
    f *= gain
    f[..., 0] *= wb
    f[..., 2] *= 2.0 - wb
    f = np.minimum(f / clip_white, 1.0)

    # 5. Brightness-dependent noise
    noise_level = float(rng.uniform(1.0, 7.0)) / 255.0
    sigma_map = noise_level * np.sqrt(np.clip(f, 0.02, 1.0) / 0.5)
    f = np.clip(f + rng.standard_normal(f.shape).astype(np.float32) * sigma_map, 0.0, 1.0)
    x = (f * 255.0 + 0.5).astype(np.uint8)

    # 6. JPEG compression
    if rng.random() < 0.7:
        quality = int(rng.integers(40, 90))
        ok, buf = cv2.imencode(".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if ok:
            decoded = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if decoded is not None:
                x = decoded

    return x
