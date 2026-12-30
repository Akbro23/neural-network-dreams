"""Change what a robot sees until SmolVLA, the model steering it, acts the way we want.

The robot is a simulated arm from the LIBERO benchmark that was told to put the bowl on the plate.
"""

import argparse
import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from PIL import Image
from torchvision.transforms.functional import to_pil_image, to_tensor
from torchvision.utils import make_grid

from dreams.dream import from_spectrum, mix_colors, wobble

FRAMES = Path(__file__).parent / "frames"
CAMERAS = ["observation.images.camera1", "observation.images.camera2"]  # scene, wrist
# What to change: which of the 7 action values, and in which direction.
ACTIONS = {"close": (6, 1), "open": (6, -1), "up": (2, 1), "down": (2, -1)}


class Robot:
    def __init__(self, frame, task):
        path = snapshot_download("lerobot/smolvla_libero", revision="1611e7bf8e0769ca05e39c7604fdee32a96dd82d")
        self.policy = SmolVLAPolicy.from_pretrained(path).cuda().eval().requires_grad_(False)
        prepare, self.to_real_units = make_pre_post_processors(self.policy.config, pretrained_path=path)
        scene, wrist = (to_tensor(Image.open(FRAMES / f"{frame}_{name}.jpg")) for name in ("scene", "wrist"))
        state = json.loads((FRAMES / "states.json").read_text())[frame]
        self.batch = prepare({
            "observation.images.image": scene,
            "observation.images.image2": wrist,
            "observation.state": torch.tensor(state),
            "task": task,
        })  # fmt: skip
        self.images = torch.cat([self.batch[camera] for camera in CAMERAS])

    def plan(self, images, seed):
        """The next 10 actions, in the model's own units. SmolVLA starts each plan from random noise."""
        noise = torch.randn(1, 50, 32, generator=torch.Generator().manual_seed(seed)).cuda()
        batch = self.batch | {camera: image[None] for camera, image in zip(CAMERAS, images)}
        # predict_action_chunk does the same without gradients.
        return self.policy._get_action_chunk(self.policy._prepare_batch(batch), noise=noise)[:, :10]

    @torch.no_grad()
    def act(self, images):
        """The average next action: x, y, z, three rotations, and gripper from -1 (open) to 1 (closed)."""
        # Seeds that dreaming doesn't use.
        plans = [self.to_real_units(self.plan(images, seed)).float().mean((0, 1)) for seed in range(10_000, 10_004)]
        return torch.stack(plans).mean(0).tolist()


def dream(robot, action, cameras, steps):
    """The scene and wrist images, changed so that the robot does `action`."""
    index, direction = ACTIONS[action]
    change = torch.tensor([name in cameras for name in ("scene", "wrist")], device="cuda")[:, None, None, None]
    height, width = robot.images.shape[2:]
    params = torch.zeros(2, 3, height, width // 2 + 1, 2, device="cuda", requires_grad=True)
    optimizer = torch.optim.Adam([params], lr=0.02)

    def images():
        return (robot.images + change * mix_colors(from_spectrum(params, height, width))).clamp(0, 1)

    for step in range(steps):
        optimizer.zero_grad()
        (-direction * robot.plan(wobble(images()), seed=step)[..., index].mean()).backward()
        optimizer.step()
    return images().detach()


def main():
    parser = argparse.ArgumentParser(prog="vla", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=ACTIONS)
    parser.add_argument("--frame", choices=["start", "holding"], default="start", help="default: start")
    parser.add_argument("--camera", choices=["both", "scene", "wrist"], default="both", help="which to change")
    parser.add_argument("--task", default="put the bowl on the plate", help="what the robot is told to do")
    parser.add_argument("--steps", type=int, default=60)
    args = parser.parse_args()

    torch.manual_seed(0)
    robot = Robot(args.frame, args.task)
    images = dream(robot, args.action, ["scene", "wrist"] if args.camera == "both" else [args.camera], args.steps)
    # Would any change of the same size do this?
    strength = (images - robot.images).std(dim=(1, 2, 3), keepdim=True)
    noisy = (robot.images + torch.randn_like(images) * strength).clamp(0, 1)
    index = ACTIONS[args.action][0]
    for name, version in {"original": robot.images, "dreamed": images, "random noise": noisy}.items():
        print(f"{name:>12}: {robot.act(version)[index]:+.2f}")

    path = Path("outputs") / f"robot_{args.action}_{args.frame}_{args.camera}.png"
    path.parent.mkdir(exist_ok=True)
    # Left: what the robot saw. Right: the dream. Top: scene camera. Bottom: wrist camera.
    pairs = torch.stack([robot.images[0], images[0], robot.images[1], images[1]])
    to_pil_image(make_grid(pairs, nrow=2, padding=4).cpu()).resize((1048, 1048), Image.LANCZOS).save(path)
    print(path)


if __name__ == "__main__":
    main()
