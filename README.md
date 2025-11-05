# Synthetic Circle Dataset Generator

A small utility to generate grayscale images composed of randomly placed circles and their binary masks. Circle radii are sampled from a uniform distribution. The sampler oversamples candidates and truncates them so that the cumulative circle area approximately matches a target area fraction. Simple post-processing (Gaussian blur and Poisson noise) and a visualization helper are included.

- Outputs  
  - Image: `float32`, range `[0, 255]`  
  - Mask: `uint8`, values `{0, 1}`
- Dependencies: `numpy`, `opencv-python`, `Pillow`, `matplotlib`

## Installation
```bash
pip install -r requirements.txt
