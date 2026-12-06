"""Shared image preprocessing for training, testing and web inference."""
import numpy as np
from PIL import Image, ImageOps

IMAGE_SIZE = (224, 224)


def load_image(source):
    """Return an EXIF-corrected RGB image, independent of the input file."""
    with Image.open(source) as image:
        return ImageOps.exif_transpose(image).convert('RGB')


def image_array(image):
    """Keep pixel values in [0, 255]; the saved model rescales them."""
    return np.asarray(image.resize(IMAGE_SIZE, Image.Resampling.BILINEAR),
                      dtype=np.float32)
