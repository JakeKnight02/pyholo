"""pyholo.io
===========

Core I/O utilities for the pyholo holography framework.

This module handles image and video input/output without relying on Pillow.
It uses only NumPy, OpenCV, and ImageIO for performance and minimal dependencies.
All images are normalized to float32 arrays in the range [0, 1].
Includes a built-in debug mode for verifying library functionality and dependencies.
"""

from typing import Tuple, Optional
import os
import numpy as np

# Optional dependencies (OpenCV preferred)
try:
    import cv2
    _HAS_CV2 = True
except Exception:
    _HAS_CV2 = False

try:
    import imageio.v3 as iio
    _HAS_IIO = True
except Exception:
    _HAS_IIO = False

DEBUG_MODE = False  # Global debug flag

def set_debug_mode(state: bool = True) -> None:
    """Enable or disable global debug mode."""
    global DEBUG_MODE
    DEBUG_MODE = state
    if DEBUG_MODE:
        print("[pyholo.io] Debug mode enabled.")
    else:
        print("[pyholo.io] Debug mode disabled.")


def debug_log(message: str) -> None:
    """Print debug messages if debug mode is active."""
    if DEBUG_MODE:
        print(f"[pyholo.io::DEBUG] {message}")


def safe_dtype(img: np.ndarray, dtype=np.float32) -> np.ndarray:
    if not isinstance(img, np.ndarray):
        img = np.asarray(img)
    if np.issubdtype(img.dtype, np.integer):
        info = np.iinfo(img.dtype)
        img = img.astype(np.float32) / float(info.max)
    return img.astype(dtype, copy=False)


def srgb_to_linear(img: np.ndarray) -> np.ndarray:
    x = safe_dtype(img)
    a, threshold = 0.055, 0.04045
    linear = np.where(x <= threshold, x / 12.92, ((x + a) / (1 + a)) ** 2.4)
    debug_log(f"Converted sRGB to linear: shape={x.shape}, dtype={x.dtype}")
    return linear


def linear_to_srgb(img: np.ndarray) -> np.ndarray:
    x = safe_dtype(img)
    a, threshold = 0.055, 0.0031308
    srgb = np.where(x <= threshold, x * 12.92, (1 + a) * (x ** (1 / 2.4)) - a)
    debug_log(f"Converted linear to sRGB: shape={x.shape}, dtype={x.dtype}")
    return np.clip(srgb, 0.0, 1.0)


def image_to_luminance(img: np.ndarray, method: str = 'rec709') -> np.ndarray:
    arr = safe_dtype(img)
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3 and arr.shape[2] >= 3:
        r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
        if method.lower() in ('rec709', 'rec.709'):
            lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
        else:
            lum = (r + g + b) / 3.0
        debug_log(f"Converted RGB to luminance: shape={lum.shape}")
        return lum
    raise ValueError("Expected HxW or HxWx3 array")


def load_image(path: str, grayscale: bool = False, linearize: bool = True,
               max_size: Optional[Tuple[int, int]] = None) -> np.ndarray:
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    
    debug_log(f"Loading image: {path}")

    img = None
    if _HAS_CV2:
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise IOError(f"Failed to load image: {path}")
        if img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB if img.shape[2] == 4 else cv2.COLOR_BGR2RGB)
    elif _HAS_IIO:
        img = iio.imread(path)
    else:
        raise RuntimeError("No image backend available (install opencv-python or imageio)")

    img = safe_dtype(img, np.float32)

    if max_size is not None and _HAS_CV2:
        h, w = img.shape[:2]
        max_w, max_h = max_size
        scale = min(max_w / w, max_h / h)
        if scale < 1.0:
            img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
            debug_log(f"Resized image to {img.shape}")

    if linearize and img.ndim == 3:
        img = srgb_to_linear(img)
    if grayscale:
        img = image_to_luminance(img)
    debug_log(f"Loaded image: shape={img.shape}, dtype={img.dtype}")
    return img


def save_image(path: str, img: np.ndarray, to_srgb: bool = True) -> None:
    arr = safe_dtype(img)
    if to_srgb and arr.ndim == 3 and arr.shape[2] >= 3:
        arr = linear_to_srgb(arr)
    out = np.clip(arr, 0.0, 1.0)
    out8 = (out * 255.0).round().astype(np.uint8)

    if _HAS_CV2:
        if out8.ndim == 3 and out8.shape[2] >= 3:
            out8 = out8[..., ::-1]
        cv2.imwrite(path, out8)
    elif _HAS_IIO:
        iio.imwrite(path, out8)
    else:
        raise RuntimeError("No image backend available for writing")
    debug_log(f"Saved image: {path}")


def fft2_real(img: np.ndarray, norm: str = 'ortho') -> np.ndarray:
    arr = safe_dtype(img)
    res = None
    if arr.ndim == 2:
        res = np.fft.fft2(arr, norm=norm)
    elif arr.ndim == 3 and arr.shape[2] == 3:
        res = np.stack([np.fft.fft2(arr[..., c], norm=norm) for c in range(3)], axis=-1)
    else:
        raise ValueError("fft2_real expects 2D or 3-channel array")
    debug_log(f"FFT computed: shape={arr.shape}")
    return res


def ifft2_real(freq: np.ndarray, norm: str = 'ortho') -> np.ndarray:
    if np.iscomplexobj(freq):
        if freq.ndim == 2:
            res = np.fft.ifft2(freq, norm=norm).real.astype(np.float32)
        elif freq.ndim == 3 and freq.shape[2] == 3:
            res = np.stack([np.fft.ifft2(freq[..., c], norm=norm).real for c in range(3)], axis=-1)
            res = res.astype(np.float32)
        else:
            raise ValueError("ifft2_real expects 2D or 3-channel complex array")
        debug_log(f"Inverse FFT computed: shape={res.shape}")
        return res
    raise ValueError("ifft2_real expects complex array")


def debug_test() -> None:
    """Run a complete internal test of pyholo.io functionality and dependencies."""
    import tempfile

    print("[pyholo.io] Running self-test...")

    # Dependency check
    print("\n[Dependency Check]")
    print(f"OpenCV available: {_HAS_CV2}")
    print(f"ImageIO available: {_HAS_IIO}")
    print(f"NumPy version: {np.__version__}")

    # Generate synthetic test image
    test_img = np.zeros((1024, 1280, 3), np.float32) #y,x
    
    if _HAS_CV2:
        cv2.circle(test_img, (640, 512), 320, (1.0, 1.0, 1.0), -1) #x,y
    else:
        yy, xx = np.ogrid[:1024, :1280]
        mask = (xx - 640)**2 + (yy - 640)**2 < 64**2
        test_img[mask] = [1.0, 1, 1]
    debug_log("Generated synthetic test image.")

    tmp_path = os.path.join(tempfile.gettempdir(), "pyholo_test.png")
    save_image(tmp_path, test_img)
    reloaded = load_image(tmp_path)
    assert reloaded.shape == test_img.shape, "Shape mismatch after reload."

    lum = image_to_luminance(reloaded)
    assert lum.ndim == 2, "Luminance conversion failed."

    f = fft2_real(lum)
    r = ifft2_real(f)
    diff = np.mean(np.abs(r - lum))
    assert diff < 1e-5, "FFT round-trip error too high."

    # Test optional functions if available
    if _HAS_IIO or _HAS_CV2:
        try:
            resize_test = np.random.rand(64, 64, 3).astype(np.float32)
            if _HAS_CV2:
                from cv2 import resize
                resize_test = resize(resize_test, (32, 32))
            debug_log("Resizing test successful.")
        except Exception as e:
            print(f"[Warning] Resize test failed: {e}")

    print(f"\n[pyholo.io] Debug test completed successfully. Output stored at: {tmp_path}")