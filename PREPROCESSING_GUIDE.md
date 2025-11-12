# Preprocessing Guide for Low-Quality Scans

## Overview

The preprocessing module integrates techniques from **noteshrink** (by Matt Zucker) to enhance low-quality scans before dewarping. This is particularly useful for:

- Blurry or out-of-focus images
- Low-resolution scans (small text, few pixels tall)
- Grainy or noisy scans
- Documents with shadows or uneven lighting
- Aged documents with stains
- Handwritten notes

## Quick Start

### Automatic Preprocessing

Let the tool analyze quality and apply appropriate preprocessing:

```bash
python page_dewarp.py scan.jpg --auto-preprocess
```

### Manual Preprocessing

Enable all preprocessing steps:

```bash
python page_dewarp.py scan.jpg --preprocess
```

### Selective Preprocessing

Choose specific enhancements:

```bash
# Just denoise
python page_dewarp.py scan.jpg --denoise

# Denoise + sharpen
python page_dewarp.py scan.jpg --denoise --sharpen

# Full enhancement pipeline
python page_dewarp.py scan.jpg --denoise --enhance-contrast --sharpen
```

## Preprocessing Techniques

### 1. Denoising

**Purpose**: Remove scanner noise, grain, and compression artifacts

**When to use**:
- Grainy scans from phone cameras
- Low-light photographs
- JPEG compression artifacts
- Speckled or salt-and-pepper noise

**Usage**:
```bash
# Default strength (10)
python page_dewarp.py scan.jpg --denoise

# Higher strength for very noisy images (1-30)
python page_dewarp.py scan.jpg --denoise --denoise-strength 20
```

**Algorithm**: Non-local Means Denoising (cv2.fastNlMeansDenoising)
- Preserves edges while removing noise
- Searches for similar patches across the image
- Averages similar patches to reduce noise

### 2. Contrast Enhancement

**Purpose**: Improve visibility of text against background

**When to use**:
- Low-contrast scans
- Faded documents
- Shadowed or unevenly lit pages
- Washed-out images

**Usage**:
```bash
python page_dewarp.py scan.jpg --enhance-contrast
```

**Algorithm**: CLAHE (Contrast Limited Adaptive Histogram Equalization)
- Works in LAB color space to avoid color distortion
- Adaptive: enhances local contrast rather than global
- Contrast-limited: prevents over-amplification of noise

### 3. Sharpening

**Purpose**: Improve text clarity and edge definition

**When to use**:
- Blurry or out-of-focus images
- Small text (few pixels tall)
- Soft/fuzzy edges
- After denoising (which can soften details)

**Usage**:
```bash
# Normal sharpening
python page_dewarp.py scan.jpg --sharpen

# Aggressive sharpening for very blurry images
python page_dewarp.py scan.jpg --sharpen --sharpen-amount 2.0
```

**Algorithm**: Unsharp masking
- Creates blurred version of image
- Subtracts blur from original to find edges
- Adds edges back to enhance sharpness

### 4. Palette Quantization (Noteshrink-style)

**Purpose**: Separate text/ink from background and shadows

**When to use**:
- Handwritten notes
- Colored paper or backgrounds
- Heavy shadows or uneven lighting
- Multiple ink colors
- Stains and discoloration

**Usage**:
```bash
# Default 8 colors
python page_dewarp.py notes.jpg --use-palette

# More colors for complex documents
python page_dewarp.py notes.jpg --use-palette --palette-colors 12
```

**Algorithm**:
1. **Background Detection**: Uses Saturation-Value (SV) space to find dominant background color
2. **Foreground Masking**: Separates text/ink from background using SV thresholds
3. **K-means Clustering**: Extracts dominant foreground colors
4. **Palette Application**: Quantizes image to palette colors

**Key Innovation**: SV space is more robust than RGB or grayscale for handling:
- Colored paper (yellow, blue, aged)
- Shadows (dark but low saturation)
- Ink vs. background (high saturation difference)

## Automatic Quality Detection

The `--auto-preprocess` flag analyzes images and automatically determines appropriate preprocessing:

```bash
python page_dewarp.py scan.jpg --auto-preprocess
```

**Metrics Analyzed**:

1. **Sharpness**: Laplacian variance
   - High (>500): Sharp image
   - Medium (100-500): Moderate sharpness
   - Low (<100): Blurry, needs sharpening

2. **Noise Level**: Local variance analysis
   - Low (<50): Clean image
   - Medium (50-100): Some noise
   - High (>100): Very noisy, needs denoising

3. **Contrast**: Histogram entropy
   - High (>60): Good contrast
   - Low (<60): Needs enhancement

**Automatic Recommendations**:
```
Quality Score < 60 → Apply preprocessing
  Sharpness < 50 → Enable sharpening
  Noise > 50 → Enable denoising (strength = noise/10)
  Contrast < 60 → Enable contrast enhancement
```

## Configuration Files

Create presets for different document types:

**Low Quality Preset** (`low_quality.json`):
```json
{
  "text_min_width": 8,
  "text_min_height": 1,
  "adaptive_winsz": 35,
  "preprocessing": {
    "enabled": true,
    "denoise": true,
    "denoise_strength": 15,
    "enhance_contrast": true,
    "sharpen": true,
    "sharpen_amount": 1.5
  }
}
```

**Handwritten Notes Preset** (`handwritten.json`):
```json
{
  "text_min_width": 10,
  "adaptive_winsz": 45,
  "preprocessing": {
    "enabled": true,
    "denoise": true,
    "use_palette": true,
    "palette_colors": 8,
    "enhance_contrast": true
  }
}
```

**Usage**:
```bash
python page_dewarp.py scan.jpg --config low_quality.json
```

## Processing Pipeline

When preprocessing is enabled, images flow through this pipeline:

```
1. Load Image
   ↓
2. Quality Detection (if --auto-preprocess)
   ↓
3. Denoising (if enabled)
   ↓
4. Palette Quantization (if --use-palette)
   │  ├─ Background Detection (SV space)
   │  ├─ Foreground Masking
   │  ├─ K-means Clustering
   │  └─ Palette Application
   ↓
5. Contrast Enhancement (if enabled)
   ↓
6. Sharpening (if enabled)
   ↓
7. Resize for Processing
   ↓
8. Text Detection & Dewarping
```

## Best Practices

### For Blurry Scans
```bash
python page_dewarp.py blurry.jpg --sharpen --sharpen-amount 1.5
```

### For Noisy Scans
```bash
python page_dewarp.py noisy.jpg --denoise --denoise-strength 15 --sharpen
```
Note: Denoise first, then sharpen to avoid amplifying noise

### For Low-Resolution Scans (Text Few Pixels Tall)
```bash
python page_dewarp.py lowres.jpg --sharpen --enhance-contrast --config low_quality.json
```
Use low_quality.json to reduce text detection thresholds

### For Handwritten Notes
```bash
python page_dewarp.py notes.jpg --use-palette --denoise --enhance-contrast
```

### For Aged Documents
```bash
python page_dewarp.py old.jpg --auto-preprocess
```
Let auto-detection handle stains and discoloration

### For Clean High-Quality Scans
```bash
python page_dewarp.py scan.jpg
```
No preprocessing needed - skip to avoid unnecessary processing time

## Performance Considerations

**Processing Time**:
- Denoising: +2-5 seconds per image
- Palette quantization: +1-3 seconds per image
- Contrast/Sharpen: <1 second per image

**Recommendations**:
- Use `--auto-preprocess` to skip preprocessing for good-quality images
- Process high-quality scans without preprocessing
- Batch process similar quality images with same settings

## Troubleshooting

### Text Not Detected After Preprocessing

**Problem**: Preprocessing removes too much detail

**Solution**:
1. Reduce denoise strength: `--denoise-strength 5`
2. Skip palette quantization
3. Use config with lower text detection thresholds

### Preprocessing Makes Image Worse

**Problem**: Over-processing introduces artifacts

**Solution**:
1. Use `--auto-preprocess` for automatic tuning
2. Apply selective preprocessing: only what's needed
3. Reduce sharpen amount: `--sharpen-amount 0.5`

### Slow Processing

**Problem**: Preprocessing adds significant time

**Solution**:
1. Use `--auto-preprocess` to skip when not needed
2. Disable palette quantization (slowest step)
3. Batch process with consistent settings

### Background Not Properly Removed

**Problem**: Palette quantization doesn't separate foreground

**Solution**:
1. Adjust palette colors: `--palette-colors 12`
2. Try without palette: just use contrast + sharpen
3. Manually adjust config thresholds

## Examples with Real-World Scenarios

### Scenario 1: Phone Photo of Book Page
```bash
# Blurry, slight shadows, decent resolution
python page_dewarp.py photo.jpg --denoise --enhance-contrast --sharpen
```

### Scenario 2: Old Scanner, 150 DPI, Text ~5px Tall
```bash
# Low resolution, clean but small text
python page_dewarp.py scan150.jpg --sharpen --sharpen-amount 2.0 --config low_quality.json
```

### Scenario 3: Coffee-Stained Handwritten Notes
```bash
# Stains, multiple colors, uneven background
python page_dewarp.py notes.jpg --use-palette --palette-colors 10 --enhance-contrast
```

### Scenario 4: Faded Receipt
```bash
# Low contrast, small text, thermal paper fading
python page_dewarp.py receipt.jpg --enhance-contrast --sharpen --config receipt.json
```

### Scenario 5: Modern High-Quality Scanner, 300 DPI
```bash
# No preprocessing needed
python page_dewarp.py scan300.jpg
```

## Technical Details

### Saturation-Value (SV) Space

Traditional approaches use RGB or grayscale intensity, but these fail with:
- Colored paper (can't distinguish yellow paper from yellow highlighting)
- Shadows (dark but not necessarily ink)
- Multiple ink colors

**SV Space Advantages**:
- **Saturation**: Ink has high saturation, paper/shadows have low saturation
- **Value**: Distinguishes light vs. dark independent of color
- **Robust**: Works with any paper color, any ink color

**Conversion**:
```python
RGB → HSV
Saturation = HSV[S] / 255
Value = HSV[V] / 255
```

**Foreground Detection**:
```python
pixel_is_foreground = (
    |pixel_saturation - bg_saturation| > 0.20 OR
    |pixel_value - bg_value| > 0.25
)
```

### Color Quantization

Reduces bit depth to eliminate minor variations:
```python
shift = 8 - bits_to_keep  # e.g., 6 bits → shift=2
quantized = ((image >> shift) << shift) + halfbin
```

For 6 bits per channel:
- 8-bit RGB: 16 million colors
- 6-bit RGB: 262,144 colors
- Effect: Rounds colors to nearest step, eliminating scanner noise

## Integration with noteshrink

This module adapts techniques from noteshrink while maintaining page_dewarp's focus:

**From noteshrink**:
- SV-based background detection
- K-means palette extraction
- Color quantization for noise reduction

**page_dewarp additions**:
- Standard denoising (NLM)
- CLAHE contrast enhancement
- Unsharp mask sharpening
- Auto quality detection
- Integration with text detection pipeline

**Key Difference**:
- noteshrink: Create compact colorful PDFs of notes
- page_dewarp + preprocessing: Enhance quality before geometric dewarping

## References

- **noteshrink**: https://github.com/mzucker/noteshrink
- **noteshrink writeup**: https://mzucker.github.io/2016/09/20/noteshrink.html
- **page_dewarp writeup**: https://mzucker.github.io/2016/08/15/page-dewarping.html
- **OpenCV denoising**: https://docs.opencv.org/4.x/d5/d69/tutorial_py_non_local_means.html
- **CLAHE**: https://docs.opencv.org/4.x/d5/daf/tutorial_py_histogram_equalization.html
