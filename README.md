# page_dewarp

Page dewarping and thresholding using a "cubic sheet" model.

This tool corrects distorted photographs of book pages and documents, straightening curved pages and producing clean, readable scans suitable for OCR or archiving.

**Full writeup:** https://mzucker.github.io/2016/08/15/page-dewarping.html

## Features

- **3D Geometric Modeling**: Uses cubic polynomial model to represent page curvature
- **Advanced Text Detection**: Automatic detection of text regions with fallback strategies
- **Multiple Output Formats**: Binary (B&W), grayscale, or full color output
- **Quality Metrics**: Confidence scoring and detailed quality metrics
- **Batch Processing**: Process multiple images with progress tracking
- **Configurable Parameters**: JSON configuration file support
- **Modern CLI**: Comprehensive command-line interface with argparse
- **Multiple Optimization Methods**: Powell, L-BFGS-B, Nelder-Mead, SLSQP

## Installation

### Requirements

- Python 3.8 or higher
- OpenCV 4.5 or greater
- NumPy
- SciPy
- Pillow
- tqdm
- PyYAML

### Install from source

```bash
# Clone the repository
git clone https://github.com/mzucker/page_dewarp.git
cd page_dewarp

# Install dependencies
pip install -r requirements.txt

# Or install in development mode
pip install -e .
```

## Usage

### Basic Usage

Process a single image:
```bash
python page_dewarp.py input.jpg
```

Process multiple images:
```bash
python page_dewarp.py image1.jpg image2.jpg image3.jpg
```

Process all JPG files in a directory:
```bash
python page_dewarp.py *.jpg
```

### Output Formats

Binary (black & white) output (default):
```bash
python page_dewarp.py scan.jpg
# Creates: scan_thresh.png
```

Grayscale output:
```bash
python page_dewarp.py scan.jpg --output-format grayscale
# Creates: scan_gray.png
```

Color output:
```bash
python page_dewarp.py scan.jpg --output-format color
# Creates: scan_color.png
```

### Output Directory

Specify output directory:
```bash
python page_dewarp.py *.jpg --output-dir ./processed
```

### Quality Metrics

Enable verbose output to see quality metrics:
```bash
python page_dewarp.py scan.jpg -v
```

This will display:
- Confidence Score (0-100)
- Error Reduction percentage
- Number of text spans detected
- Input image sharpness

Metrics are also saved to `*_metrics.json` files when using `-v`.

### Configuration File

Use a custom configuration file:
```bash
python page_dewarp.py scan.jpg --config my_config.json
```

See `config_example.json` for all available parameters.

### Optimization Methods

Choose different optimization algorithms:
```bash
# Powell (default - good general purpose)
python page_dewarp.py scan.jpg

# L-BFGS-B (faster for large images)
python page_dewarp.py scan.jpg --optimization-method L-BFGS-B

# Nelder-Mead (more robust)
python page_dewarp.py scan.jpg --optimization-method Nelder-Mead
```

Limit optimization iterations:
```bash
python page_dewarp.py scan.jpg --max-iterations 1000
```

### Debug Options

Enable debug visualization:
```bash
# Debug level 1 (show key stages)
python page_dewarp.py scan.jpg --debug-level 1

# Debug level 2 (show more details)
python page_dewarp.py scan.jpg --debug-level 2

# Debug level 3 (show everything)
python page_dewarp.py scan.jpg --debug-level 3

# Show debug on screen instead of saving files
python page_dewarp.py scan.jpg --debug-level 2 --debug-output screen
```

### Advanced Options

```bash
# Complete example with many options
python page_dewarp.py scans/*.jpg \
  --output-dir ./output \
  --output-format grayscale \
  --output-zoom 1.5 \
  --output-dpi 400 \
  --optimization-method L-BFGS-B \
  --config my_config.json \
  --verbose
```

### Quiet Mode

Minimal output (only warnings/errors):
```bash
python page_dewarp.py scan.jpg --quiet
```

Disable progress bar:
```bash
python page_dewarp.py *.jpg --no-progress
```

## Command-Line Options

```
positional arguments:
  images                Input image files to process

optional arguments:
  -h, --help            Show help message and exit
  -o, --output-dir DIR  Output directory (default: current directory)
  -f, --output-format {binary,grayscale,color}
                        Output format (default: binary)
  --output-zoom ZOOM    Output zoom relative to original (default: 1.0)
  --output-dpi DPI      Output DPI for PNG files (default: 300)
  -d, --debug-level {0,1,2,3}
                        Debug level: 0=none, 1=some, 2=lots, 3=all
  --debug-output {file,screen,both}
                        Where to send debug output (default: file)
  -c, --config FILE     JSON configuration file
  --optimization-method {Powell,L-BFGS-B,Nelder-Mead,SLSQP}
                        Optimization method (default: Powell)
  --max-iterations N    Maximum optimization iterations
  --no-progress         Disable progress bar
  -v, --verbose         Verbose output with quality metrics
  -q, --quiet           Quiet mode (minimal output)
```

## Configuration Parameters

Create a JSON file with any of these parameters to customize behavior:

```json
{
  "page_margin_x": 50,      // Pixels to ignore near left/right edges
  "page_margin_y": 20,      // Pixels to ignore near top/bottom edges
  "output_zoom": 1.0,       // Output zoom factor
  "output_dpi": 300,        // Output DPI
  "text_min_width": 15,     // Minimum text contour width
  "text_min_height": 2,     // Minimum text contour height
  "text_min_aspect": 1.5,   // Minimum width/height ratio
  "text_max_thickness": 10, // Maximum text line thickness
  "adaptive_winsz": 55,     // Adaptive threshold window size
  "span_min_width": 30,     // Minimum span width to keep
  "span_px_per_step": 20    // Sampling step along spans
}
```

## Tips for Low-Quality Scans

For low-quality scans with small or blurry text:

1. **Use a custom config file** with lower detection thresholds:
   ```json
   {
     "text_min_width": 8,
     "text_min_height": 1,
     "adaptive_winsz": 35,
     "span_min_width": 20
   }
   ```

2. **Try different optimization methods**:
   ```bash
   python page_dewarp.py blurry.jpg --optimization-method Nelder-Mead
   ```

3. **Enable verbose mode** to see quality metrics:
   ```bash
   python page_dewarp.py blurry.jpg -v
   ```

4. **Use grayscale output** to preserve more detail:
   ```bash
   python page_dewarp.py blurry.jpg --output-format grayscale
   ```

## Converting to PDF

After processing images, convert to PDF using ImageMagick:

```bash
# For binary images (best compression)
convert -compress Group4 *_thresh.png output.pdf

# For grayscale images
convert -compress JPEG -quality 85 *_gray.png output.pdf

# For color images
convert -compress JPEG -quality 90 *_color.png output.pdf
```

## Quality Metrics

When using `--verbose`, the tool provides:

- **Confidence Score**: Overall quality score (0-100)
  - Based on text detection, optimization convergence, and image sharpness
  - Higher is better

- **Error Reduction**: Percentage improvement from optimization
  - Shows how well the dewarping model fits the detected text

- **Spans Detected**: Number of text lines found
  - More spans generally means better detection

- **Input Sharpness**: Laplacian variance of input image
  - Higher values indicate sharper images
  - Low values (<100) suggest blurry input

These metrics are saved to `*_metrics.json` files for further analysis.

## Algorithm Overview

1. **Preprocessing**: Resize image to screen resolution for processing
2. **Text Detection**: Use adaptive thresholding and morphological operations
3. **Span Assembly**: Group detected contours into horizontal text lines
4. **3D Model Fitting**: Estimate page orientation and corners using PCA
5. **Optimization**: Minimize reprojection error using cubic sheet model
6. **Image Remapping**: Apply transformation to flatten the page

## Development

### Running Tests

```bash
pytest tests/
```

### Code Formatting

```bash
black page_dewarp.py
ruff check page_dewarp.py
```

### Type Checking

```bash
mypy page_dewarp.py
```

## Python Version Support

- Python 3.8+
- Modernized from original Python 2.7 code
- Uses type hints and modern Python features

## Changelog

### Version 2.0.0 (2025)
- **BREAKING**: Requires Python 3.8+
- Added modern CLI with argparse
- Added configuration file support (JSON)
- Added multiple output formats (binary, grayscale, color)
- Added quality metrics and confidence scoring
- Added batch processing with progress bars
- Added multiple optimization methods
- Replaced print statements with proper logging
- Modern packaging with pyproject.toml
- Improved error handling and debugging

### Version 1.0.0 (2016)
- Initial release by Matt Zucker
- Python 2.7 support
- Basic dewarping functionality

## License

MIT License - see LICENSE.txt

## Author

Original implementation by Matt Zucker (2016)
Modernization and enhancements (2025)

## Contributing

Contributions welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Add tests for new features
4. Submit a pull request

## Citation

If you use this tool in academic work, please cite:

```
Zucker, M. (2016). Page dewarping.
https://mzucker.github.io/2016/08/15/page-dewarping.html
```

## Troubleshooting

### "Only N spans detected"
- Try adjusting text detection parameters in config file
- Use `--debug-level 2` to visualize text detection
- Lower `text_min_width` and `text_min_height` for small text

### Poor dewarping results
- Check confidence score with `--verbose`
- Try different optimization methods
- Adjust `adaptive_winsz` for better text detection
- Use higher resolution input images

### Slow processing
- Use `--optimization-method L-BFGS-B` for faster optimization
- Limit iterations with `--max-iterations 500`
- Process smaller images

## Links

- **Original writeup**: https://mzucker.github.io/2016/08/15/page-dewarping.html
- **GitHub repository**: https://github.com/mzucker/page_dewarp
- **Issues**: https://github.com/mzucker/page_dewarp/issues
