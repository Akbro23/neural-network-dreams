"""A ResNet-50 trained by Salman et al. to resist adversarial attacks, which gives it cleaner dreams.

https://github.com/microsoft/robust-models-transfer (MIT license)
"""

import torch
from torchvision.models import resnet50

URL = "https://huggingface.co/madrylab/robust-imagenet-models/resolve/1c68d6e185c2a503ec164cc8f736b1642b12d769/resnet50_l2_eps3.ckpt"
# torch.hub checks the download against the hash in this file name.
FILE_NAME = "robust_resnet50-380b14e6f9750bffa1447cf7017f65da4dc5ce71a3dd112f107515dcf7b14d9d.ckpt"

# The last one holds the scores of the 1000 ImageNet classes.
CHANNELS = {"resnet_layer1": 256, "resnet_layer2": 512, "resnet_layer3": 1024, "resnet_layer4": 2048, "resnet_classes": 1000}


class ResNet:
    def __init__(self, device):
        # The safe loader (weights_only=True) can't read this old format. The pinned file was
        # inspected and holds only tensors, so keep the hash if you change this.
        checkpoint = torch.hub.load_state_dict_from_url(
            URL, map_location="cpu", file_name=FILE_NAME, check_hash=True, weights_only=False
        )
        prefix = "module.model."
        self.net = resnet50()
        self.net.load_state_dict(
            {name.removeprefix(prefix): weight for name, weight in checkpoint["model"].items() if name.startswith(prefix)}
        )
        self.net.to(device).eval().requires_grad_(False)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device)[:, None, None]
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device)[:, None, None]

    def __call__(self, image, layer, leaky_gradient=False):
        """Activations of `layer`, NCHW. `image` is RGB in 0..1, NCHW. `leaky_gradient` has no effect."""
        x = (image - self.mean) / self.std
        for name, module in self.net.named_children():
            if name == "fc":
                return module(x.flatten(1))[:, :, None, None]
            x = module(x)
            if f"resnet_{name}" == layer:
                return x
