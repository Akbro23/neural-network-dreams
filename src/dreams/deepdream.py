"""Exaggerate whatever a layer of a network already sees in a photo, or move the photo towards a text."""

import argparse
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torchvision.transforms.functional import to_pil_image, to_tensor

from dreams import clip
from dreams.dream import from_spectrum, likeness, mix_colors, resize, slug, wobble
from dreams.models import CHANNELS, load


def climb_pixels(score, image, steps):
    """Raise `score` by nudging pixels."""
    for _ in range(steps):
        # shortcut: whole image at once, add tiling when a size no longer fits on the GPU
        shift = torch.randint(-32, 33, (2,)).tolist()
        image = image.roll(shift, (2, 3)).requires_grad_()
        (gradient,) = torch.autograd.grad(score(image), image)
        image = image.detach() + 0.01 * gradient / (gradient.abs().mean() + 1e-12)
        image = image.clamp(0, 1).roll([-s for s in shift], (2, 3))
    return image


def climb_spectrum(score, start, steps):
    """Raise `score` by adding a spectrum to `start`. Avoids the static CLIP gets from pixels."""
    height, width = start.shape[2:]
    params = torch.zeros(1, 3, height, width // 2 + 1, 2, device=start.device, requires_grad=True)
    optimizer = torch.optim.Adam([params], lr=0.02)

    def image():
        return (start + mix_colors(from_spectrum(params, height, width))).clamp(0, 1)

    for _ in range(steps):
        optimizer.zero_grad()
        (-score(wobble(image()))).backward()
        optimizer.step()
    return image().detach()


def deepdream(model, photo, layer=None, channel=None, steps=10, spectrum=False, text=None):
    """Dream over `photo` (1CHW, RGB in 0..1), from coarse to fine.

    Exaggerates a layer or channel, or with a Clip `model`, moves towards `text`.
    """
    goal = None if text is None else model.embed_text(text)

    def score(image):
        if goal is not None:
            return likeness(model, image, goal)
        activations = model(image, layer)
        # Squaring favors the channels that already respond most to the photo.
        return activations.square().mean() if channel is None else activations[:, channel].mean()

    climb = climb_spectrum if spectrum else climb_pixels
    height, width = photo.shape[2:]
    # Each scale is 1.4 times smaller than the next; the smallest gives the largest motifs.
    scales = [1.0]
    while min(height, width) * scales[-1] / 1.4 >= 160:
        scales.append(scales[-1] / 1.4)

    dreamed = torch.zeros_like(photo)  # what the network has added so far
    for scale in reversed(scales):
        size = (round(height * scale), round(width * scale))
        # Start from the photo at this scale, so its own detail stays sharp.
        base = resize(photo, size)
        image = climb(score, (base + resize(dreamed, size)).clamp(0, 1), steps)
        dreamed = image - base
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photo", type=Path)
    parser.add_argument("layer", choices=CHANNELS, nargs="?", help="default: mixed4c")
    parser.add_argument("channel", type=int, nargs="?", help="omit to amplify the whole layer")
    parser.add_argument("--text", help="what to move towards, in English, instead of a layer")
    parser.add_argument("--size", type=int, help="long side in px (default: 2048, or 1024 for CLIP)")
    parser.add_argument("--steps", type=int, default=10, help="strength: steps per scale (default: 10)")
    args = parser.parse_args()
    if args.layer and args.text:
        parser.error("give either a layer or --text")
    layer = args.layer or "mixed4c"
    if args.channel is not None and not 0 <= args.channel < CHANNELS[layer]:
        parser.error(f"{layer} has channels 0 to {CHANNELS[layer] - 1}")
    is_clip = bool(args.text) or layer in clip.CHANNELS
    size = args.size if args.size is not None else 1024 if is_clip else 2048
    if size < 224:
        parser.error("--size must be at least 224")
    if args.steps < 1:
        parser.error("--steps must be at least 1")
    try:
        photo = ImageOps.exif_transpose(Image.open(args.photo)).convert("RGB")
    except OSError as error:
        parser.error(f"can't open photo: {error}")
    photo = ImageOps.contain(photo, (size, size))

    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    photo = to_tensor(photo)[None].to(device)
    model = clip.Clip(device) if args.text else load(layer, device)
    image = deepdream(model, photo, layer, args.channel, args.steps, spectrum=is_clip, text=args.text)

    name = slug(args.text) if args.text else layer if args.channel is None else f"{layer}_{args.channel}"
    path = Path("outputs") / f"{args.photo.stem}_{name}_{size}_steps{args.steps}.png"
    path.parent.mkdir(exist_ok=True)
    to_pil_image(image[0].cpu()).save(path)
    print(path)


if __name__ == "__main__":
    main()
