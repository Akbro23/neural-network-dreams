"""Self-check: dreaming makes the chosen channels fire much more than noise does."""

import torch

from dreams.dream import dream
from dreams.inception import CHANNELS, Inception

device = "cuda" if torch.cuda.is_available() else "cpu"
model = Inception(device)

with torch.no_grad():
    for layer, count in CHANNELS.items():
        assert model(torch.rand(1, 3, 64, 64, device=device), layer).shape[1] == count, layer

channels = [97, 5]
for pixels in (False, True):
    before, after = (
        model(dream(model, "mixed4a", channels, 128, pixels, steps, device), "mixed4a")[[0, 1], channels].mean((1, 2))
        for steps in (0, 64)
    )
    print(f"pixels={pixels}: {before.tolist()} -> {after.tolist()}")
    assert (after > 5 * before.clamp(min=1)).all()
print("ok")
