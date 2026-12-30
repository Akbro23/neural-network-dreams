"""InceptionV1 with the original Google weights, the network used in Distill's articles.

Architecture follows ProGamerGov's MIT-licensed PyTorch port:
https://github.com/ProGamerGov/neural-dream
"""

import torch
import torch.nn.functional as F

URL = "https://github.com/ProGamerGov/pytorch-old-tensorflow-models/raw/master/inception5h.pth"
# torch.hub checks the download against the hash in this file name.
FILE_NAME = "inception5h-44f1f1e0734fa77edd0ab948c0d4d5c9ab6f4efce10b02d793fd14ab2d71a73b.pth"

CHANNELS = {
    "conv2d0": 64, "conv2d1": 64, "conv2d2": 192,
    "mixed3a": 256, "mixed3b": 480,
    "mixed4a": 508, "mixed4b": 512, "mixed4c": 512, "mixed4d": 528, "mixed4e": 832,
    "mixed5a": 832, "mixed5b": 1024,
}  # fmt: skip


def norm(x):
    return F.local_response_norm(x, size=9, alpha=1e-4, beta=0.5, k=1)


def halve(x):
    return F.max_pool2d(F.pad(x, (0, 1, 0, 1), value=float("-inf")), 3, stride=2)


class Inception:
    def __init__(self, device):
        # The safe loader (weights_only=True) can't read this old format. The pinned file was
        # inspected and holds only tensors, so keep the hash if you change this.
        self.weights = torch.hub.load_state_dict_from_url(
            URL, map_location=device, file_name=FILE_NAME, check_hash=True, weights_only=False
        )

    def __call__(self, image, layer=None, leaky_gradient=False):
        """Activations of `layer`, or class scores if None. `image` is RGB in 0..1, NCHW.

        `leaky_gradient` lets gradients through switched-off ReLUs.
        """

        def conv(name, x, **kwargs):
            name += "_pre_relu_conv"
            x = F.conv2d(x, self.weights[f"{name}.weight"], self.weights[f"{name}.bias"], **kwargs)
            return x + (x.relu() - x).detach() if leaky_gradient else x.relu()

        def mixed(name, x):
            return torch.cat([
                conv(f"{name}_1x1", x),
                conv(f"{name}_3x3", conv(f"{name}_3x3_bottleneck", x), padding=1),
                conv(f"{name}_5x5", conv(f"{name}_5x5_bottleneck", x), padding=2),
                conv(f"{name}_pool_reduce", F.max_pool2d(x, 3, stride=1, padding=1)),
            ], dim=1)  # fmt: skip

        x = image * 255 - 117
        for name in CHANNELS:
            if name == "conv2d0":
                x = conv(name, F.pad(x, (2, 3, 2, 3)), stride=2)
            elif name == "conv2d1":
                x = conv(name, norm(halve(x)))
            elif name == "conv2d2":
                x = conv(name, x, padding=1)
            else:
                if name == "mixed3a":
                    x = halve(norm(x))
                elif name in ("mixed4a", "mixed5a"):
                    x = halve(x)
                x = mixed(name, x)
            if name == layer:
                return x
        name = "softmax2_pre_activation_matmul"
        return F.linear(x.mean((2, 3)), self.weights[f"{name}.weight"], self.weights[f"{name}.bias"])
