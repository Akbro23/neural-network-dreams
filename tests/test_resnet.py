"""Self-check: the robust ResNet's layers have the right shape, and dreaming a class makes it win."""

import torch

from dreams.dream import dream
from dreams.resnet import CHANNELS, ResNet

device = "cuda" if torch.cuda.is_available() else "cpu"
model = ResNet(device)
torch.manual_seed(0)

with torch.no_grad():
    for layer, count in CHANNELS.items():
        assert model(torch.rand(1, 3, 64, 64, device=device), layer).shape[1] == count, layer

classes = [1, 980]  # goldfish, volcano
images = dream(model, "resnet_classes", classes, 224, steps=64, device=device)
with torch.no_grad():
    winners = model(images, "resnet_classes")[:, :, 0, 0].argmax(1).tolist()
print(f"dreamed {classes}, recognized {winners}")
assert winners == classes
print("ok")
