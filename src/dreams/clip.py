"""OpenAI's CLIP RN50x4: activations of its image layers, and embeddings of images and texts.

Architecture follows https://github.com/openai/CLIP (MIT license).
"""

from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer

# OpenCLIP's copy of the weights: recent PyTorch versions can't open OpenAI's own file.
URL = "https://huggingface.co/timm/resnet50x4_clip.openai/resolve/b4f04cac7ac8a139850feb016771d4d5dc561b6b"
SHA256 = {
    "open_clip_model.safetensors": "fcd5a494550d0951f314a9d74225887e727ddc20c28c78962b58464705bfb465",
    "tokenizer.json": "72ed5c96db5729294468543e4bc75fce14ca63f58e37300290189ba1c1e52b85",
}

# clip_layer4 holds the "multimodal neurons" of https://distill.pub/2021/multimodal-neurons
CHANNELS = {"clip_layer1": 320, "clip_layer2": 640, "clip_layer3": 1280, "clip_layer4": 2560}
BLOCKS = {"clip_layer1": 4, "clip_layer2": 6, "clip_layer3": 10, "clip_layer4": 6}

IMAGE_SIZE = 288  # what embed_images expects


def download(name):
    path = Path(torch.hub.get_dir(), "checkpoints", f"clip_rn50x4_{name}")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading CLIP's {name} to {path}")
        torch.hub.download_url_to_file(f"{URL}/{name}", str(path), hash_prefix=SHA256[name])
    return str(path)


def attention(query, x, heads, weights, out, **kwargs):
    """Multi-head attention. `weights` holds (weight, bias) for query, key and value."""
    q, k, v = (
        F.linear(y, *pair).unflatten(-1, (heads, -1)).transpose(1, 2) for y, pair in zip((query, x, x), weights)
    )
    return F.linear(F.scaled_dot_product_attention(q, k, v, **kwargs).transpose(1, 2).flatten(2), *out)


class Clip:
    def __init__(self, device):
        self.device = device
        with safe_open(download("open_clip_model.safetensors"), "pt", device=device) as file:
            self.weights = {
                name.removeprefix("visual."): file.get_tensor(name).float()
                for name in file.keys()
                if name.startswith("visual.")
            }
        self.mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device)[:, None, None]
        self.std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device)[:, None, None]

    def __call__(self, image, layer, leaky_gradient=False):
        """Activations of `layer`. `image` is RGB in 0..1, NCHW.

        `leaky_gradient` lets gradients through the switched-off ReLUs of `layer` itself. Doing
        that in every block, as in Inception, makes the gradient overflow in a network this deep.
        """

        def conv(x, name, norm, **kwargs):
            x = F.conv2d(x, self.weights[f"{name}.weight"], **kwargs)
            stats = [self.weights[f"{norm}.{key}"] for key in ("running_mean", "running_var", "weight", "bias")]
            return F.batch_norm(x, *stats)

        def block(x, name, stride):
            y = conv(x, f"{name}.conv1", f"{name}.bn1").relu()
            y = conv(y, f"{name}.conv2", f"{name}.bn2", padding=1).relu()
            y = conv(F.avg_pool2d(y, stride), f"{name}.conv3", f"{name}.bn3")
            if f"{name}.downsample.0.weight" in self.weights:
                x = conv(F.avg_pool2d(x, stride), f"{name}.downsample.0", f"{name}.downsample.1")
            return x + y

        x = (image - self.mean) / self.std
        x = conv(x, "conv1", "bn1", stride=2, padding=1).relu()
        x = conv(x, "conv2", "bn2", padding=1).relu()
        x = conv(x, "conv3", "bn3", padding=1).relu()
        x = F.avg_pool2d(x, 2)
        for name, blocks in BLOCKS.items():
            for i in range(blocks):
                stride = 2 if i == 0 and name != "clip_layer1" else 1
                x = block(x, f"{name.removeprefix('clip_')}.{i}", stride)
                if leaky_gradient and name == layer and i == blocks - 1:
                    return x + (x.relu() - x).detach()
                x = x.relu()
            if name == layer:
                return x
        raise ValueError(f"unknown layer {layer}")

    def embed_images(self, images):
        """Unit-length embeddings of NCHW images that are IMAGE_SIZE px square."""
        x = self(images, "clip_layer4").flatten(2).transpose(1, 2)
        x = torch.cat([x.mean(1, keepdim=True), x], dim=1) + self.weights["attnpool.positional_embedding"]

        def pair(name):
            return self.weights[f"attnpool.{name}.weight"], self.weights[f"attnpool.{name}.bias"]

        x = attention(x[:, :1], x, 40, [pair("q_proj"), pair("k_proj"), pair("v_proj")], pair("c_proj"))
        return F.normalize(x[:, 0], dim=-1)

    @torch.no_grad()
    def embed_text(self, text):
        """Unit-length embedding of a text, which can be compared with those of images."""
        tokens = Tokenizer.from_file(download("tokenizer.json")).compile().encode(text).ids
        # The text half is only needed once, so it isn't kept on the GPU.
        with safe_open(download("open_clip_model.safetensors"), "pt", device=self.device) as file:
            weights = {name: file.get_tensor(name).float() for name in file.keys() if not name.startswith("visual.")}
        positions = weights["positional_embedding"]
        if len(tokens) > len(positions):
            raise ValueError(f"text is too long for CLIP: {len(tokens)} tokens, at most {len(positions)}")

        def pair(name):
            return weights[f"{name}.weight"], weights[f"{name}.bias"]

        x = (weights["token_embedding.weight"][tokens] + positions[: len(tokens)])[None]
        for i in range(12):
            name = f"transformer.resblocks.{i}"
            y = F.layer_norm(x, x.shape[-1:], *pair(f"{name}.ln_1"))
            qkv = zip(weights[f"{name}.attn.in_proj_weight"].chunk(3), weights[f"{name}.attn.in_proj_bias"].chunk(3))
            x = x + attention(y, y, 10, qkv, pair(f"{name}.attn.out_proj"), is_causal=True)
            y = F.linear(F.layer_norm(x, x.shape[-1:], *pair(f"{name}.ln_2")), *pair(f"{name}.mlp.c_fc"))
            x = x + F.linear(y * (1.702 * y).sigmoid(), *pair(f"{name}.mlp.c_proj"))
        x = F.layer_norm(x, x.shape[-1:], *pair("ln_final"))
        # The last token, which marks the end of the text, sums it up.
        return F.normalize(x[0, -1] @ weights["text_projection"], dim=-1)
