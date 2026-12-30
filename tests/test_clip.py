"""Self-check: CLIP's layers have the right shape, dreaming excites its channels, and texts steer it."""

from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor

from dreams.clip import CHANNELS, Clip
from dreams.deepdream import deepdream
from dreams.dream import dream, dream_text

device = "cuda" if torch.cuda.is_available() else "cpu"
model = Clip(device)

torch.manual_seed(0)
image = torch.rand(1, 3, 288, 288, device=device)
with torch.no_grad():
    for layer, count in CHANNELS.items():
        assert model(image, layer).shape[1] == count, layer

channels = [1326, 550]
before, after = (
    model(dream(model, "clip_layer4", channels, 224, steps=steps, device=device), "clip_layer4")[[0, 1], channels]
    .mean((1, 2))
    for steps in (0, 128)
)
print(f"{before.tolist()} -> {after.tolist()}")
assert (after > 5 * before.clamp(min=0.1)).all()

photo = Image.open(Path(__file__).parents[1] / "photos/karlsruhe-palace.jpg").convert("RGB").resize((330, 240))
photo = to_tensor(photo)[None].to(device)
image = deepdream(model, photo, "clip_layer4", 1326, steps=20, spectrum=True)
assert image.shape == photo.shape and 0 <= image.min() and image.max() <= 1
before, after = (model(x, "clip_layer4")[:, 1326].mean().item() for x in (photo, image))
print(f"photo: {before:.2f} -> {after:.2f}")
assert after > 5 * max(before, 0.1)

texts = ["a photo of a dog", "fireworks over a city at night"]
goals = torch.stack([model.embed_text(text) for text in texts])
for i, text in enumerate(texts):
    images = dream_text(model, text, 288, steps=32, device=device)
    with torch.no_grad():
        matches = (model.embed_images(images) @ goals.T)[0].tolist()
    print(f"{text}: {[round(match, 2) for match in matches]}")
    assert matches[i] > matches[1 - i] + 0.1
print("ok")
