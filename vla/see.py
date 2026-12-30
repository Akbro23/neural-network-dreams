"""Redraw a photo from noise, using only what SmolVLA's vision part keeps of it."""

import argparse
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from PIL import Image, ImageOps
from torchvision.transforms.functional import to_pil_image, to_tensor
from torchvision.utils import make_grid

from dreams.dream import noise, to_rgb, wobble

SIZE = 512  # what SmolVLA's vision part expects


def redraw(describe, photo, steps):
    """An image that `describe` turns into nearly the same numbers as `photo` (1CHW, RGB in 0..1)."""
    params = noise(1, SIZE, False, photo.device)
    optimizer = torch.optim.Adam([params], lr=0.05)
    for _ in range(steps):
        # The same wobble for both, or patterns win that only work at exact pixel positions.
        real, ours = wobble(torch.cat([photo, to_rgb(params, SIZE, False)])).split(1)
        with torch.no_grad():
            goal = describe(real)
        loss = (describe(ours) - goal).square().mean() / goal.var()
        optimizer.zero_grad()
        # Scaled up because small gradients vanish in half precision. Adam ignores the scale.
        (loss * 256).backward()
        optimizer.step()
    print(f"difference in what it sees: {loss.item():.2f} (1 is about as far as a blank description)")
    return to_rgb(params, SIZE, False).detach()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photo", type=Path)
    parser.add_argument("--steps", type=int, default=500, help="fewer than about 500 leaves things out")
    parser.add_argument("--seed", type=int, default=0, help="another number gives another drawing")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be at least 1")
    try:
        photo = ImageOps.exif_transpose(Image.open(args.photo)).convert("RGB")
    except OSError as error:
        parser.error(f"can't open photo: {error}")
    photo = to_tensor(ImageOps.fit(photo, (SIZE, SIZE)))[None].cuda()

    path = snapshot_download("lerobot/smolvla_libero", revision="1611e7bf8e0769ca05e39c7604fdee32a96dd82d")
    vision = SmolVLAPolicy.from_pretrained(path).cuda().eval().requires_grad_(False).model.vlm_with_expert
    # Four times faster than the model's own bfloat16 on GPUs without support for it.
    vision.get_vlm_model().vision_model.half()
    vision.get_vlm_model().connector.half()

    torch.manual_seed(args.seed)
    image = redraw(lambda x: vision.embed_image(x * 2 - 1).float(), photo, args.steps)

    out = Path(__file__).parents[1] / "outputs" / f"{args.photo.stem}_robot-eyes_seed{args.seed}.png"
    out.parent.mkdir(exist_ok=True)
    to_pil_image(make_grid(torch.cat([photo, image]), padding=4).cpu()).save(out)
    print(out)


if __name__ == "__main__":
    main()
