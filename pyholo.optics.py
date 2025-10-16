"""
pyholo.optics

Core optical sampling and propagation utilities for pyholo.

Design:
- Minimal external deps: numpy and pyholo.io (local helpers).
- Uses FFT-based Fraunhofer propagation and a Fresnel (angular-spectrum / chirp) operator.
- Provides sampling parameter computations, aliasing checks, padding helpers.
- Includes debug mode integration via pyholo.io.set_debug_mode / debug_log.

Notes:
- Inputs are expected as numpy arrays in linear-light domain (float32 in [0,1]) for amplitude,
  or complex-valued arrays representing complex hologram fields A*exp(i*phi).
- Physical units: meters for distances, wavelengths, pixel pitch.
"""

from typing import Tuple, Optional
import numpy as np

# Import local helpers from pyholo.io (must be available)
try:
    from pyholo.io import (
        safe_dtype, fft2_real, ifft2_real,
        image_to_luminance, set_debug_mode, debug_log
    )
except Exception:
    # Fallback import name if user uses a single-file layout:
    # attempt to import from the saved module name created earlier.
    try:
        from pyholo_io_module import (
            safe_dtype, fft2_real, ifft2_real,
            image_to_luminance, set_debug_mode, debug_log
        )
    except Exception:
        raise ImportError(
            "pyholo.optics requires pyholo.io helpers. "
            "Ensure pyholo.io is importable or pyholo_io_module is present."
        )

# ---------------------------
# Basic frequency / sampling
# ---------------------------
def make_frequency_grid(shape: Tuple[int, int], pixel_pitch: float = 1.0) -> np.ndarray:
    """
    Create a radial spatial-frequency grid (cycles per meter) for array of shape (H, W).
    pixel_pitch: physical pixel pitch (m) of the sampling plane.
    Returns rho (H, W).
    """
    H, W = shape
    fx = np.fft.fftfreq(W, d=pixel_pitch)  # cycles per meter along x
    fy = np.fft.fftfreq(H, d=pixel_pitch)  # cycles per meter along y
    FY, FX = np.meshgrid(fy, fx, indexing='ij')
    rho = np.sqrt(FX**2 + FY**2)
    debug_log(f"Frequency grid created: shape={rho.shape}, pixel_pitch={pixel_pitch}")
    return rho

def compute_replay_sampling(slm_pixels: Tuple[int,int],
                            pixel_pitch: float,
                            wavelength: float,
                            z: float) -> Tuple[float, float, float]:
    """
    Compute replay-plane sampling intervals and extent for Fraunhofer mapping.

    Returns (delta_x_prime, extent_x_prime, nyquist_freq)
    - delta_x_prime: sampling pitch in replay plane (m)
    - extent_x_prime: half-extent (one-sided) of replay plane L' = N * delta_x_prime
    - nyquist_freq: maximum spatial frequency representable (cycles/m) on SLM plane
    """
    Nx, Ny = slm_pixels
    # Fraunhofer mapping: Δx' = λ z / (N_x * p)
    delta_xp = (wavelength * z) / (Nx * pixel_pitch)
    extent_xp = Nx * delta_xp  # full extent; caller can divide as needed
    # Nyquist on SLM plane (cycles per meter)
    nyquist = 1.0 / (2.0 * pixel_pitch)
    debug_log(f"Replay sampling: Δx'={delta_xp:.3e} m, L'={extent_xp:.3e} m, nyquist={nyquist:.3e} c/m")
    return delta_xp, extent_xp, nyquist

# ---------------------------
# Propagation primitives
# ---------------------------
def fraunhofer_propagation(hologram_complex: np.ndarray,
                           normalize: bool = True) -> np.ndarray:
    """
    Compute Fraunhofer (far-field) replay field via 2D FFT.
    Input: complex hologram field on SLM plane (HxW) or (B,H,W) complex arrays.
    Output: complex replay field (same array shape).
    Notes:
      - Uses fft2_real / ifft2_real where appropriate for real inputs.
      - Caller must handle physical scaling factors if absolute irradiance is required.
    """
    # Accept complex or real input; ensure dtype
    arr = safe_dtype(hologram_complex)
    if np.iscomplexobj(arr):
        # use numpy.fft directly to preserve complexness
        debug_log(f"Fraunhofer: using numpy.fft.fft2 on complex input shape={arr.shape}")
        return np.fft.fft2(arr, norm='ortho')
    else:
        # real-valued amplitude case: use helper
        debug_log(f"Fraunhofer: using fft2_real on real input shape={arr.shape}")
        return fft2_real(arr)

def fresnel_propagation(field: np.ndarray,
                        z: float,
                        wavelength: float,
                        pixel_pitch: float,
                        method: str = 'angular',
                        pad: bool = True) -> np.ndarray:
    """
    Fresnel propagation (approximate) from input plane to plane at distance z.

    field: complex or real array (HxW) representing SLM-plane field.
    z: propagation distance (m)
    wavelength: wavelength (m)
    pixel_pitch: sampling pitch (m)
    method: 'angular' (angular spectrum) or 'fresnel' (convolution/chirp). Default 'angular'.
    pad: whether to pad the array to reduce circular convolution aliasing.

    Returns complex field at propagated plane (same resolution unless padded).
    """
    field = safe_dtype(field)
    H, W = field.shape[:2]

    # Optionally pad to 2x to reduce aliasing during FFT-based propagation
    padH, padW = (H*2, W*2) if pad else (H, W)
    pad_top = (padH - H) // 2
    pad_left = (padW - W) // 2

    # Complex conversion if input is real amplitude
    if not np.iscomplexobj(field):
        field = field.astype(np.complex64)

    # Pad
    if pad:
        buf = np.zeros((padH, padW), dtype=field.dtype)
        buf[pad_top:pad_top+H, pad_left:pad_left+W] = field
        field_pad = buf
        debug_log(f"Fresnel: padded from {(H,W)} to {(padH,padW)}")
    else:
        field_pad = field

    # Frequency coordinates
    fx = np.fft.fftfreq(padW, d=pixel_pitch)
    fy = np.fft.fftfreq(padH, d=pixel_pitch)
    FY, FX = np.meshgrid(fy, fx, indexing='ij')
    k = 2.0 * np.pi / wavelength
    if method == 'angular':
        # Angular spectrum transfer function
        H_spec = np.exp(1j * k * z * np.sqrt(np.maximum(0.0, 1.0 - (wavelength*FX)**2 - (wavelength*FY)**2)))
        # evanescent components handled by sqrt(max(0,...))
        F_field = np.fft.fft2(field_pad, norm='ortho')
        out_spec = F_field * H_spec
        u2 = np.fft.ifft2(out_spec, norm='ortho')
    elif method == 'fresnel':
        # Fresnel convolution (chirp) method
        # impulse response h(x,y) = exp(j k / (2z) (x^2 + y^2)) * exp(j k z) / (j λ z)
        # Implement via multiplication by quadratic phase, FFT, multiply by kernel, IFFT
        x = (np.arange(padW) - padW//2) * pixel_pitch
        y = (np.arange(padH) - padH//2) * pixel_pitch
        X, Y = np.meshgrid(x, y, indexing='xy')
        quad = np.exp(1j * (k / (2.0 * z)) * (X**2 + Y**2))
        # Pre- and post-multiplication
        pre = field_pad * np.exp(1j * (k / (2.0 * z)) * ( ( (np.arange(W)-W//2)*pixel_pitch )**2 )[:,None] ) if False else field_pad
        # Simpler numeric Fresnel via freq domain:
        F_field = np.fft.fft2(field_pad, norm='ortho')
        H_fres = np.exp(-1j * np.pi * wavelength * z * (FX**2 + FY**2))
        u2 = np.fft.ifft2(F_field * H_fres, norm='ortho')
    else:
        raise ValueError("Unknown method for fresnel_propagation: choose 'angular' or 'fresnel'")

    # Crop back to original size if padded
    if pad:
        u2_cropped = u2[pad_top:pad_top+H, pad_left:pad_left+W]
        debug_log(f"Fresnel: cropped output to {(H,W)}")
        return u2_cropped
    debug_log(f"Fresnel: produced output shape {u2.shape}")
    return u2

# ---------------------------
# Utility helpers
# ---------------------------
def pad_to_size(arr: np.ndarray, target_shape: Tuple[int,int],
                mode: str = 'constant') -> np.ndarray:
    """
    Pad 2D (or 3D with channel last) array to target shape by centering.
    mode: only 'constant' supported currently.
    """
    H, W = arr.shape[:2]
    TH, TW = target_shape
    if TH < H or TW < W:
        raise ValueError("Target shape must be >= input shape")
    pad_top = (TH - H) // 2
    pad_left = (TW - W) // 2
    out = np.zeros((TH, TW) + arr.shape[2:], dtype=arr.dtype)
    out[pad_top:pad_top+H, pad_left:pad_left+W] = arr
    debug_log(f"Padded array from {(H,W)} to {(TH,TW)}")
    return out

def crop_center(arr: np.ndarray, out_shape: Tuple[int,int]) -> np.ndarray:
    """Crop center region of array to out_shape."""
    H, W = arr.shape[:2]
    OH, OW = out_shape
    if OH > H or OW > W:
        raise ValueError("out_shape must be <= input shape")
    top = (H - OH) // 2
    left = (W - OW) // 2
    return arr[top:top+OH, left:left+OW]

def check_aliasing(target_phys_size: Tuple[float,float],
                   slm_pixels: Tuple[int,int],
                   pixel_pitch: float,
                   wavelength: float,
                   z: float) -> bool:
    """
    Return True if target physical size (width, height in meters) fits within Fraunhofer extent
    of SLM without aliasing. Uses compute_replay_sampling.
    """
    Nx, Ny = slm_pixels
    delta_xp, extent_xp, nyq = compute_replay_sampling(slm_pixels, pixel_pitch, wavelength, z)
    targ_w, targ_h = target_phys_size
    fits_w = targ_w <= extent_xp
    fits_h = targ_h <= extent_xp  # symmetric for square sampling; caller can adapt
    debug_log(f"Aliasing check: target {target_phys_size}, extent {extent_xp:.3e}, fits=(w:{fits_w}, h:{fits_h})")
    return fits_w and fits_h

# ---------------------------
# Small test routine
# ---------------------------
def debug_test() -> None:
    """
    Run a compact self-test of pyholo.optics, using only pyholo.io + numpy.
    Exercises: frequency grid, sampling computation, fraunhofer & fresnel propagation,
    padding/cropping, aliasing check.
    """
    print("[pyholo.optics] Running self-test...")

    # Enable debug logs for this run
    set_debug_mode(True)

    # Basic params
    H, W = 128, 128
    pixel_pitch = 8e-6  # 8 microns
    wavelength = 532e-9  # 532 nm
    z = 0.5  # 0.5 m propagation
    slm_pixels = (W, H)

    # Create simple test field: circular aperture amplitude
    y, x = np.ogrid[:H, :W]
    cx, cy = W//2, H//2
    r = 20
    amp = np.zeros((H, W), dtype=np.float32)
    mask = (x - cx)**2 + (y - cy)**2 <= r*r
    amp[mask] = 1.0
    debug_log("Created circular test aperture.")

    # Frequency grid
    rho = make_frequency_grid((H, W), pixel_pitch)
    assert rho.shape == (H, W)

    # Sampling params
    delta_xp, extent_xp, nyq = compute_replay_sampling(slm_pixels, pixel_pitch, wavelength, z)

    # Fraunhofer propagation
    holo = np.exp(1j * np.zeros_like(amp)) * amp  # amplitude-only real input -> complex
    F = fraunhofer_propagation(holo)
    assert F.shape == holo.shape
    debug_log("Fraunhofer propagation completed.")

    # Fresnel propagation
    U = fresnel_propagation(holo, z=z, wavelength=wavelength, pixel_pitch=pixel_pitch, method='angular', pad=True)
    assert U.shape == holo.shape
    debug_log("Fresnel propagation completed.")

    # Padding / cropping
    padded = pad_to_size(amp, (256, 256))
    cropped = crop_center(padded, (H, W))
    assert cropped.shape == amp.shape
    debug_log("Pad and crop successful.")

    # Aliasing check
    target_size = (extent_xp * 0.9, extent_xp * 0.9)
    fits = check_aliasing(target_size, slm_pixels, pixel_pitch, wavelength, z)
    print(f"[pyholo.optics] Aliasing fit check: {fits}")

    print("[pyholo.optics] Self-test complete.")
    # Turn off debug logs
    set_debug_mode(False)

# If module invoked directly, run the debug_test
if __name__ == "__main__":
    debug_test()
