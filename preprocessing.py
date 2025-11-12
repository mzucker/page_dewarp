"""
Preprocessing module for page_dewarp.

Adapted from noteshrink by Matt Zucker:
https://github.com/mzucker/noteshrink

This module provides preprocessing techniques to enhance low-quality scans
before dewarping, including:
- Background/foreground separation using SV (Saturation-Value) space
- Adaptive color quantization for noise reduction
- Contrast enhancement
- Sharpening
"""

import numpy as np
import cv2
from scipy.cluster.vq import kmeans, vq
import logging

logger = logging.getLogger(__name__)


def rgb_to_sv(rgb_image):
    """
    Convert RGB image to Saturation-Value (SV) space.

    This is more robust than simple grayscale for separating
    ink/text from background, especially with colored paper or shadows.

    Args:
        rgb_image: RGB image as numpy array (H, W, 3)

    Returns:
        saturation: Saturation channel (H, W)
        value: Value/brightness channel (H, W)
    """
    # Convert to HSV
    hsv = cv2.cvtColor(rgb_image, cv2.COLOR_BGR2HSV)

    # Extract saturation and value channels
    saturation = hsv[:, :, 1].astype(np.float32) / 255.0
    value = hsv[:, :, 2].astype(np.float32) / 255.0

    return saturation, value


def quantize_image(image, bits_to_keep=6):
    """
    Quantize image colors to reduce noise from scanning artifacts.

    Reduces the number of bits per channel, effectively rounding colors
    to their nearest quantization level. This eliminates minor variations
    from scanner noise while preserving important features.

    Args:
        image: Input image (H, W, 3)
        bits_to_keep: Number of bits to keep per channel (default: 6)

    Returns:
        Quantized image
    """
    if bits_to_keep < 1 or bits_to_keep > 8:
        raise ValueError("bits_to_keep must be between 1 and 8")

    shift = 8 - bits_to_keep
    halfbin = (1 << shift) >> 1

    # Quantize by bit-shifting
    quantized = ((image >> shift) << shift) + halfbin

    return quantized.astype(np.uint8)


def get_background_color(image, quantize_bits=6, sample_fraction=0.05):
    """
    Detect the dominant background color in the image.

    Uses quantization and frequency analysis to find the most common
    color, which is typically the page background.

    Args:
        image: Input BGR image
        quantize_bits: Bits per channel for quantization
        sample_fraction: Fraction of image to sample (for speed)

    Returns:
        bg_color: Background color as (B, G, R) tuple
    """
    # Quantize to reduce noise
    quantized = quantize_image(image, quantize_bits)

    # Sample pixels for faster processing
    h, w = image.shape[:2]
    sample_size = int(h * w * sample_fraction)

    # Flatten and sample
    pixels = quantized.reshape(-1, 3)
    if sample_size < pixels.shape[0]:
        indices = np.random.choice(pixels.shape[0], sample_size, replace=False)
        pixels = pixels[indices]

    # Find most frequent color
    # Pack RGB into single integer for efficient counting
    packed = (pixels[:, 0].astype(np.uint32) << 16 |
              pixels[:, 1].astype(np.uint32) << 8 |
              pixels[:, 2].astype(np.uint32))

    unique, counts = np.unique(packed, return_counts=True)
    most_common = unique[np.argmax(counts)]

    # Unpack
    b = (most_common >> 16) & 0xFF
    g = (most_common >> 8) & 0xFF
    r = most_common & 0xFF

    bg_color = (b, g, r)

    logger.debug('Detected background color: RGB(%d, %d, %d)', r, g, b)

    return bg_color


def get_foreground_mask(image, bg_color, value_threshold=0.25, sat_threshold=0.20):
    """
    Create a mask separating foreground (text/ink) from background.

    Uses Saturation-Value space for robust separation even with
    colored paper, shadows, or varying lighting.

    Args:
        image: Input BGR image
        bg_color: Background color (B, G, R)
        value_threshold: Brightness difference threshold (0-1)
        sat_threshold: Saturation difference threshold (0-1)

    Returns:
        mask: Binary mask (255=foreground, 0=background)
    """
    # Convert image and background to SV space
    img_sat, img_val = rgb_to_sv(image)

    bg_array = np.array([[list(bg_color)]], dtype=np.uint8)
    bg_sat, bg_val = rgb_to_sv(bg_array)
    bg_sat = float(bg_sat[0, 0])
    bg_val = float(bg_val[0, 0])

    # Calculate differences in SV space
    sat_diff = np.abs(img_sat - bg_sat)
    val_diff = np.abs(img_val - bg_val)

    # Pixel is foreground if either saturation or value differs significantly
    mask = ((sat_diff > sat_threshold) | (val_diff > value_threshold))

    return (mask * 255).astype(np.uint8)


def extract_palette_kmeans(image, fg_mask, num_colors=8, sample_fraction=0.05):
    """
    Extract a palette of dominant foreground colors using K-means clustering.

    Args:
        image: Input BGR image
        fg_mask: Foreground mask
        num_colors: Number of colors in palette
        sample_fraction: Fraction of foreground pixels to sample

    Returns:
        palette: Array of palette colors (num_colors, 3)
    """
    # Get foreground pixels
    fg_pixels = image[fg_mask > 0]

    if len(fg_pixels) == 0:
        logger.warning('No foreground pixels found for palette extraction')
        return None

    # Sample for efficiency
    sample_size = int(len(fg_pixels) * sample_fraction)
    if sample_size < num_colors:
        sample_size = min(len(fg_pixels), num_colors * 10)

    if sample_size < len(fg_pixels):
        indices = np.random.choice(len(fg_pixels), sample_size, replace=False)
        samples = fg_pixels[indices]
    else:
        samples = fg_pixels

    # Convert to float for k-means
    samples = samples.astype(np.float32)

    # K-means clustering
    try:
        palette, _ = kmeans(samples, num_colors, iter=20)
        palette = palette.astype(np.uint8)
        logger.debug('Extracted %d-color palette', num_colors)
        return palette
    except Exception as e:
        logger.warning('K-means clustering failed: %s', e)
        return None


def apply_palette(image, palette, mask=None):
    """
    Apply palette to image using nearest-neighbor quantization.

    Args:
        image: Input image
        palette: Color palette (N, 3)
        mask: Optional mask to restrict application

    Returns:
        Quantized image
    """
    if palette is None:
        return image

    original_shape = image.shape
    pixels = image.reshape(-1, 3).astype(np.float32)

    # Find nearest palette color for each pixel
    palette_float = palette.astype(np.float32)
    labels, _ = vq(pixels, palette_float)

    # Apply palette
    quantized = palette[labels]
    result = quantized.reshape(original_shape).astype(np.uint8)

    # Apply mask if provided
    if mask is not None:
        result = np.where(mask[:, :, np.newaxis] > 0, result, image)

    return result


def enhance_contrast(image, clip_limit=3.0, tile_size=(8, 8)):
    """
    Enhance contrast using CLAHE (Contrast Limited Adaptive Histogram Equalization).

    Works in LAB color space to avoid color distortion.

    Args:
        image: Input BGR image
        clip_limit: Contrast limit
        tile_size: Size of grid for histogram equalization

    Returns:
        Contrast-enhanced image
    """
    # Convert to LAB
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    # Apply CLAHE to L channel
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_size)
    l_enhanced = clahe.apply(l)

    # Merge and convert back
    lab_enhanced = cv2.merge([l_enhanced, a, b])
    result = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)

    return result


def sharpen_image(image, amount=1.0):
    """
    Sharpen image using unsharp masking.

    Args:
        image: Input image
        amount: Sharpening strength (0.0 = none, 1.0 = normal, >1.0 = strong)

    Returns:
        Sharpened image
    """
    if amount <= 0:
        return image

    # Create Gaussian blur
    blurred = cv2.GaussianBlur(image, (0, 0), 3)

    # Unsharp mask: original + amount * (original - blurred)
    sharpened = cv2.addWeighted(image, 1.0 + amount, blurred, -amount, 0)

    return sharpened


def denoise_image(image, h=10, template_window_size=7, search_window_size=21):
    """
    Denoise image using Non-local Means Denoising.

    Args:
        image: Input image
        h: Filter strength (higher = more denoising)
        template_window_size: Size of template patch
        search_window_size: Size of search area

    Returns:
        Denoised image
    """
    if len(image.shape) == 3:
        # Color image
        denoised = cv2.fastNlMeansDenoisingColored(
            image, None, h, h, template_window_size, search_window_size
        )
    else:
        # Grayscale image
        denoised = cv2.fastNlMeansDenoising(
            image, None, h, template_window_size, search_window_size
        )

    return denoised


def preprocess_for_low_quality(image, config=None):
    """
    Complete preprocessing pipeline for low-quality scans.

    Combines multiple techniques:
    1. Denoising
    2. Background/foreground separation
    3. Contrast enhancement
    4. Sharpening
    5. Optional palette quantization

    Args:
        image: Input BGR image
        config: Dict with preprocessing parameters:
            - denoise: bool (default: True)
            - denoise_strength: int (default: 10)
            - enhance_contrast: bool (default: True)
            - sharpen: bool (default: True)
            - sharpen_amount: float (default: 1.0)
            - use_palette: bool (default: False)
            - palette_colors: int (default: 8)
            - quantize_bits: int (default: 6)

    Returns:
        Preprocessed image
    """
    if config is None:
        config = {}

    # Default parameters
    denoise = config.get('denoise', True)
    denoise_strength = config.get('denoise_strength', 10)
    enhance_contrast_flag = config.get('enhance_contrast', True)
    sharpen_flag = config.get('sharpen', True)
    sharpen_amount = config.get('sharpen_amount', 1.0)
    use_palette = config.get('use_palette', False)
    palette_colors = config.get('palette_colors', 8)
    quantize_bits = config.get('quantize_bits', 6)

    result = image.copy()

    # Step 1: Denoise
    if denoise:
        logger.debug('  Denoising (strength=%d)', denoise_strength)
        result = denoise_image(result, h=denoise_strength)

    # Step 2: Background/foreground separation with palette (optional)
    if use_palette:
        logger.debug('  Detecting background and extracting palette')

        # Quantize for better background detection
        quantized = quantize_image(result, quantize_bits)

        # Detect background
        bg_color = get_background_color(quantized)

        # Create foreground mask
        fg_mask = get_foreground_mask(quantized, bg_color)

        # Extract palette from foreground
        palette = extract_palette_kmeans(quantized, fg_mask, num_colors=palette_colors)

        if palette is not None:
            # Apply palette
            result = apply_palette(quantized, palette, fg_mask)
            logger.debug('  Applied %d-color palette', palette_colors)

    # Step 3: Enhance contrast
    if enhance_contrast_flag:
        logger.debug('  Enhancing contrast')
        result = enhance_contrast(result)

    # Step 4: Sharpen
    if sharpen_flag:
        logger.debug('  Sharpening (amount=%.1f)', sharpen_amount)
        result = sharpen_image(result, amount=sharpen_amount)

    return result


def auto_detect_quality(image):
    """
    Automatically detect image quality and recommend preprocessing.

    Analyzes:
    - Sharpness (Laplacian variance)
    - Noise level (local variance)
    - Contrast (histogram spread)

    Args:
        image: Input image

    Returns:
        quality_score: 0-100 (higher is better)
        recommendations: Dict of recommended preprocessing settings
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Measure sharpness
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    sharpness_score = min(100, laplacian_var / 10)

    # Measure noise (using local variance)
    mean = cv2.blur(gray.astype(np.float32), (5, 5))
    sqr_mean = cv2.blur((gray.astype(np.float32) ** 2), (5, 5))
    variance = sqr_mean - mean ** 2
    noise_level = np.median(variance)
    noise_score = max(0, 100 - noise_level)

    # Measure contrast
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
    hist = hist.flatten() / hist.sum()
    entropy = -np.sum(hist * np.log2(hist + 1e-10))
    contrast_score = min(100, entropy * 12.5)

    # Overall quality
    quality_score = (sharpness_score * 0.4 + noise_score * 0.3 + contrast_score * 0.3)

    # Recommendations based on quality
    recommendations = {
        'denoise': noise_level > 50,
        'denoise_strength': min(15, int(noise_level / 10)),
        'enhance_contrast': contrast_score < 60,
        'sharpen': sharpness_score < 50,
        'sharpen_amount': 1.5 if sharpness_score < 30 else 1.0,
        'use_palette': False,  # Only enable if user requests
    }

    logger.debug('Quality assessment: overall=%.1f, sharpness=%.1f, noise=%.1f, contrast=%.1f',
                quality_score, sharpness_score, noise_score, contrast_score)

    return quality_score, recommendations
