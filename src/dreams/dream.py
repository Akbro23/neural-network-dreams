"""Dream up images from noise that make one channel of a network fire strongly, or match a text."""

import argparse
import math
import re
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import ImageDraw
from torchvision.transforms.functional import to_pil_image
from torchvision.utils import make_grid

from dreams.clip import IMAGE_SIZE, Clip
from dreams.models import CHANNELS, load

# How red, green and blue vary together in ImageNet photos (from Lucid).
COLOR = torch.tensor([[0.26, 0.09, 0.02], [0.27, 0.00, -0.05], [0.27, -0.09, 0.03]])
COLOR = COLOR / COLOR.norm(dim=0).max()


def noise(count, size, pixels, device):
    """Starting noise: pixel values, or the real and imaginary parts of a spectrum."""
    shape = (count, 3, size, size) if pixels else (count, 3, size, size // 2 + 1, 2)
    return (torch.randn(shape, device=device) * 0.01).requires_grad_()


def from_spectrum(params, height, width):
    """Pixel values of a spectrum given as real and imaginary parts."""
    fy = torch.fft.fftfreq(height, device=params.device)[:, None]
    fx = torch.fft.rfftfreq(width, device=params.device)
    # Boost low frequencies, as in real photos.
    scale = 1 / torch.hypot(fy, fx).clamp(min=1 / max(height, width))
    return torch.fft.irfft2(torch.view_as_complex(params) * scale, s=(height, width), norm="ortho") / 4


def mix_colors(image):
    """Turn decorrelated colors into red, green and blue."""
    return torch.einsum("rc,ncyx->nryx", COLOR.to(image), image)


def to_rgb(params, size, pixels):
    """Turn what we optimize into an RGB image in 0..1."""
    return mix_colors(params if pixels else from_spectrum(params, size, size)).sigmoid()


def wobble(image):
    """Randomly rotate (up to 10 degrees), scale (up to 10%) and shift (up to 16 px)."""
    angle = math.radians(torch.empty(1).uniform_(-10, 10).item())
    scale = torch.empty(1).uniform_(0.9, 1.1).item()
    height, width = image.shape[2:]
    dx, dy = torch.empty(2).uniform_(-16, 16).tolist()
    cos, sin = scale * math.cos(angle), scale * math.sin(angle)
    # affine_grid measures in half-widths and half-heights, hence the ratios.
    theta = torch.tensor(
        [[cos, -sin * height / width, 2 * dx / width], [sin * width / height, cos, 2 * dy / height]],
        device=image.device,
    )
    grid = F.affine_grid(theta.expand(len(image), 2, 3), image.shape, align_corners=False)
    return F.grid_sample(image, grid, padding_mode="reflection", align_corners=False)


def resize(image, size):
    return F.interpolate(image, size=size, mode="bicubic", antialias=True, align_corners=False)


def likeness(model, image, goal, crops=8):
    """How well random square crops of one image match `goal`, an embedding from CLIP."""
    height, width = image.shape[2:]
    short = min(height, width)
    views = []
    for _ in range(crops):
        side = torch.randint(min(IMAGE_SIZE, short * 2 // 3), short + 1, ()).item()
        y, x = (torch.randint(length - side + 1, ()).item() for length in (height, width))
        views.append(resize(image[..., y : y + side, x : x + side], (IMAGE_SIZE, IMAGE_SIZE)))
    return (model.embed_images(torch.cat(views)) @ goal).mean()


def climb(score, count, size, pixels, steps, device, no_wobble):
    """Raise `score(images, step)`, starting from noise."""
    params = noise(count, size, pixels, device)
    optimizer = torch.optim.Adam([params], lr=0.05)
    for step in range(steps):
        image = to_rgb(params, size, pixels)
        if not no_wobble:
            image = wobble(image)
        optimizer.zero_grad()
        (-score(image, step)).backward()
        optimizer.step()
    return to_rgb(params, size, pixels).detach()


def dream(model, layer, channels, size, pixels=False, steps=512, device="cpu", no_wobble=False):
    """One image per channel, as an NCHW tensor in 0..1."""
    index = torch.arange(len(channels))

    def score(images, step):
        # Channels that ignore the starting noise need the leaky gradient to get going.
        return model(images, layer, leaky_gradient=step < 16)[index, channels].mean((1, 2)).sum()

    return climb(score, len(channels), size, pixels, steps, device, no_wobble)


def dream_text(model, text, size, pixels=False, steps=256, device="cpu", no_wobble=False):
    """One image that matches `text`, as a 1CHW tensor in 0..1. `model` is a Clip."""
    goal = model.embed_text(text)
    return climb(lambda image, step: likeness(model, image, goal), 1, size, pixels, steps, device, no_wobble)


def slug(text):
    """`text` as part of a file name."""
    return re.sub(r"\W+", "-", text.lower()).strip("-")[:60]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("layer", choices=CHANNELS, nargs="?")
    parser.add_argument("channels", type=int, nargs="*", help="several make a sheet; default: the first 16")
    parser.add_argument("--text", help="what to dream of, in English, instead of a layer")
    parser.add_argument("--size", type=int, help="image side in px (default: 512, or 224 each on a sheet)")
    parser.add_argument("--pixels", action="store_true", help="optimize raw pixels instead of a spectrum")
    parser.add_argument("--no-wobble", action="store_true", help="skip the random rotate, scale and shift")
    args = parser.parse_args()
    if bool(args.layer) == bool(args.text):
        parser.error("give either a layer or --text")
    channels = args.channels or list(range(16))
    sheet = not args.text and len(channels) > 1
    size = args.size if args.size is not None else 224 if sheet else 512
    if args.layer and not all(0 <= channel < CHANNELS[args.layer] for channel in channels):
        parser.error(f"{args.layer} has channels 0 to {CHANNELS[args.layer] - 1}")
    if size < 32:
        parser.error("--size must be at least 32")

    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    options = {"pixels": args.pixels, "device": device, "no_wobble": args.no_wobble}
    if args.text:
        images = dream_text(Clip(device), args.text, size, **options)
        name = slug(args.text)
    else:
        images = dream(load(args.layer, device), args.layer, channels, size, **options)
        name = f"{args.layer}_{'-'.join(map(str, args.channels)) or 'sheet'}"

    picture = to_pil_image(make_grid(images, nrow=4, padding=0).cpu())
    if sheet:
        draw = ImageDraw.Draw(picture)
        for i, channel in enumerate(channels):
            xy = (i % 4 * size + 6, i // 4 * size + 4)
            draw.text(xy, str(channel), fill="white", stroke_width=2, stroke_fill="black", font_size=18)
    name += f"_{size}" + "_pixels" * args.pixels + "_no-wobble" * args.no_wobble + ".png"
    path = Path("outputs") / name
    path.parent.mkdir(exist_ok=True)
    picture.save(path)
    print(path)


if __name__ == "__main__":
    main()
