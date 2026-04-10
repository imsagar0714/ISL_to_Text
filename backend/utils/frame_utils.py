import base64
from io import BytesIO

import cv2
import numpy as np
from PIL import Image


def decode_data_url_to_bgr(data_url: str) -> np.ndarray:
    if not data_url:
        raise ValueError("Frame payload is empty")

    encoded = data_url.split(",", 1)[1] if "," in data_url else data_url
    image_bytes = base64.b64decode(encoded)

    image = Image.open(BytesIO(image_bytes)).convert("RGB")
    rgb = np.asarray(image)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
