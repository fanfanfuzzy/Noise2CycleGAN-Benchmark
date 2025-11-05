import numpy as np
import cv2
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt
import random

# ------------------------------------------------------------
# Size distribution (uniform) and size sampling for target area
# ------------------------------------------------------------
def generate_uniform_particle_distribution(min_size, max_size):
    """
    Return a uniform probability distribution over integer radii in [min_size, max_size].
    """
    sizes = np.arange(int(min_size), int(max_size) + 1)
    p = np.ones(len(sizes), dtype=np.float64)
    p /= p.sum()
    sizes = np.arange(min_size, max_size + 1)
    probabilities = np.ones(len(sizes)) 
    probabilities /= probabilities.sum() 
    return probabilities
    

def make_circle_size(min_size, max_size, circle_area, probabilities):
    """
    Sample radii so that the cumulative area of circles approximately matches circle_area.
    Oversampling is used, then truncated by cumulative area threshold.
    """
    sizes = np.arange(int(min_size), int(max_size) + 1)
    oversample_factor = 100
    est_n = int((circle_area / (np.pi * np.mean(sizes) ** 2)) * oversample_factor)
    est_n = max(est_n, 1)

    pool = np.random.choice(sizes, size=est_n, p=probabilities)
    areas = np.pi * pool.astype(np.float64) ** 2
    cum = np.cumsum(areas)
    idx = np.searchsorted(cum, circle_area)
    sampled = pool[:idx]
    return sampled.astype(int)


# ------------------------------------------------------------
# Circle image generator (drawn with PIL)
# ------------------------------------------------------------
class CircleDataGenerator(object):
    def __init__(self, width, height, brightness_range, max_size):
        self.width = int(width)
        self.height = int(height)
        self.brightness_range = (int(brightness_range[0]), int(brightness_range[1]))
        self.background_color = 153
        self.outline = False
        self.min_size = 1
        self.max_size = int(max_size)
        self.probabilities = generate_uniform_particle_distribution(self.min_size, self.max_size)

    def generate_sample(self, circle_area_rate):
        """
        Generate one grayscale image and its binary mask (circles=1).
        circle_area_rate: target area fraction of circles in the image.
        Returns: (image float32 0–255, mask uint8 {0,1})
        """
        img = Image.new("L", (self.width, self.height), int(self.background_color))
        mask = Image.new("L", (self.width, self.height), 0)
        draw_img = ImageDraw.Draw(img)
        draw_mask = ImageDraw.Draw(mask)

        target_area = float(self.width * self.height * circle_area_rate)
        min_one_area = float(np.pi * (max(1, int(self.min_size)) ** 2))
        if target_area < min_one_area:
            target_area = min_one_area

        sizes = make_circle_size(self.min_size, self.max_size, target_area, self.probabilities)
        if len(sizes) == 0:
            sizes = [max(1, int(self.min_size))]

        for r in sizes:
            r = int(max(1, r))
            x = random.randint(r, self.width - r)
            y = random.randint(r, self.height - r)
            xy = (x - r, y - r, x + r, y + r)
            val = random.randint(self.brightness_range[0], self.brightness_range[1])
            if self.outline:
                draw_img.ellipse(xy, fill=val, outline=255, width=3)
                draw_mask.ellipse(xy, fill=1)
            else:
                draw_img.ellipse(xy, fill=val)
                draw_mask.ellipse(xy, fill=1)

        return np.array(img, dtype=np.float32), np.array(mask, dtype=np.uint8)


# ------------------------------------------------------------
# Simple post-processing utilities
# ------------------------------------------------------------
def blur_dataset(arr, sigma):
    """
    Apply Gaussian blur to a 2D image or a batch (N,H,W).
    sigma is in pixels. Output dtype is float32 clipped to [0,255].
    """
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim == 2:
        b = cv2.GaussianBlur(a, ksize=(0, 0), sigmaX=float(sigma), sigmaY=float(sigma))
        return np.clip(b, 0, 255).astype(np.float32)
    if a.ndim == 3:
        out = np.empty_like(a, dtype=np.float32)
        for i in range(a.shape[0]):
            out[i] = cv2.GaussianBlur(a[i], ksize=(0, 0), sigmaX=float(sigma), sigmaY=float(sigma))
        return np.clip(out, 0, 255).astype(np.float32)
    raise ValueError("Input must be 2D or 3D (N,H,W).")


def add_poisson_noise(images, scale):
    """
    Add Poisson noise to a 2D image or a batch (N,H,W).
    scale controls noise strength. Output dtype is float32 clipped to [0,255].
    """
    x = np.asarray(images, dtype=np.float32)
    s = float(scale)
    if x.ndim not in (2, 3):
        raise ValueError("Input must be 2D or 3D (N,H,W).")
    lam = np.clip(x, 0, None) * s
    y = np.random.poisson(lam).astype(np.float32) / s
    return np.clip(y, 0, 255).astype(np.float32)


# ------------------------------------------------------------
# Visualization
# ------------------------------------------------------------
def display_results(original_image, reconstructed_image=None,
                    title_original="", title_reconstructed=""):
    """
    Show one image, or side-by-side when reconstructed_image is given.
    """
    plt.rcParams['axes.grid'] = False
    plt.rcParams['xtick.bottom'] = False
    plt.rcParams['ytick.left'] = False
    plt.rcParams['xtick.labelbottom'] = False
    plt.rcParams['ytick.labelleft'] = False

    if reconstructed_image is None:
        fig, ax = plt.subplots(figsize=(6, 6))
        im = ax.imshow(original_image, cmap='gray', vmin=0, vmax=255)
        ax.set_title(title_original)
        ax.axis('off')
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    else:
        fig, axes = plt.subplots(1, 2, figsize=(12, 6))
        im1 = axes[0].imshow(original_image, cmap='gray', vmin=0, vmax=255)
        axes[0].set_title(title_original)
        axes[0].axis('off')
        fig.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04)

        im2 = axes[1].imshow(reconstructed_image, cmap='gray', vmin=0, vmax=255)
        axes[1].set_title(title_reconstructed)
        axes[1].axis('off')
        fig.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.show()

    plt.rcParams['axes.grid'] = True
    plt.rcParams['xtick.bottom'] = True
    plt.rcParams['ytick.left'] = True
    plt.rcParams['xtick.labelbottom'] = True
    plt.rcParams['ytick.labelleft'] = True


# ------------------------------------------------------------
# Quick test
# ------------------------------------------------------------
size = width = height = 256
brightness_range = (0, 50)  # intensity range for circles
max_radius = (38 / 2) * 1.5

generator = CircleDataGenerator(width, height, brightness_range, max_radius)

img, mask = generator.generate_sample(0.3)
display_results(img, title_original="original")

scale = 1.13
blurred = blur_dataset(img, sigma=6)
noisy = add_poisson_noise(np.array([blurred]), scale=scale)
display_results(noisy[0], img, title_original="Noisy", title_reconstructed="Clean")
