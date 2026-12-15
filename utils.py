import random

import numpy as np
import torch

# Image size

# CNN: 64x64. The demo CNN from lecture was designed for small images
# (28x28). With 3 max-pools, 64 -> 32 -> 16 -> 8, so Flatten gives 256 * 8 * 8 = 16,384 numbers, a reasonable size for the Linear layer.
# (At 224x224 the Flatten would be 200,704 numbers -> a huge Linear layer.)
IMG_SIZE = {"cnn": 64}

# ImageNet mean/std, used to normalize each color channel: (pixel - mean) / std.
# These are the standard values for color photos.
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def set_seed(seed: int = 42) -> None:
    """Fix every random number generator so a run can be reproduced.

    Same idea as torch.manual_seed(0) in the labs, applied to Python's
    random module and NumPy too.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Use the NVIDIA GPU if there is one, then Apple Silicon (MPS), then CPU."""
    #this was supposedly faster so i went with it. i had issues with running it on CPU so this ensured i was in the right place.
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
