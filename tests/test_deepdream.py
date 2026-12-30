"""Self-check: deepdream keeps the photo's shape and makes the layer or channel fire more."""

import torch

from dreams.deepdream import deepdream
from dreams.inception import Inception

device = "cuda" if torch.cuda.is_available() else "cpu"
model = Inception(device)
torch.manual_seed(0)
photo = torch.rand(1, 3, 240, 330, device=device)

for channel in (None, 97):
    image = deepdream(model, photo, "mixed4a", channel)
    assert image.shape == photo.shape and 0 <= image.min() and image.max() <= 1
    picked = slice(None) if channel is None else channel
    before, after = (model(x, "mixed4a")[:, picked].mean().item() for x in (photo, image))
    print(f"channel={channel}: {before:.2f} -> {after:.2f}")
    assert after > 2 * max(before, 1)
print("ok")
