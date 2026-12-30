# What do neural networks dream of?

![New Year fireworks behind the London Eye, with the whole sky turned into colorful feathers](docs/london-fireworks.jpg)

*`uv run deepdream photos/london-new-year.jpg mixed4a 5 --steps 4`*

Images dreamed up by image classifiers, CLIP and a robot model, starting from noise, photos or text.

The networks are InceptionV1 (GoogLeNet), CLIP RN50x4, a robust ResNet-50 and SmolVLA. It needs
[uv](https://docs.astral.sh/uv/), and a GPU is strongly recommended.

`dream` starts from noise and makes one channel fire as strongly as possible:

![Eight patterns: scaly strands, feathers, knitted yarn, colorful fans, dog eyes, bubbles, nets and blooms](docs/patterns.jpg)

```
uv run dream mixed4a                 # labelled sheet of the first 16 channels
uv run dream mixed4a 97              # one channel, 512 px
uv run dream mixed4a 97 --size 1024
uv run dream mixed4a 97 --pixels     # optimize raw pixels instead of a spectrum
uv run dream mixed4a 97 --no-wobble  # skip the random rotate, scale and shift
```

`clip_layer1` to `clip_layer4` are CLIP's layers (714 MB download on first use). Channels in `clip_layer4`
often stand for a concept:

```
uv run dream clip_layer4 1326              # Christmas
uv run dream clip_layer4 1326 1204 550     # several channels make a sheet
```

Some to try, with names from [Multimodal Neurons](https://distill.pub/2021/multimodal-neurons):
Minecraft 3, Japan 26, anime 122, Spiderman 550, painting 587, birthday 776, Pokémon 924, Lego 1001,
Easter 1204, Christmas 1326, happy 1512, underwater 1634, winter 1829, Halloween 2439, Star Wars 2500.

`resnet_layer1` to `resnet_layer4` belong to a ResNet-50 trained to resist adversarial attacks, which gives the
cleanest images (195 MB download on first use). `resnet_classes` dreams what it was trained to name, by
[ImageNet class number](https://gist.github.com/yrevar/942d3a0ac09ec9e5eb3a):

```
uv run dream resnet_classes 724            # pirate ship
uv run dream resnet_classes 1 107 483 980  # goldfish, jellyfish, castle, volcano
```

![Jellyfish, goldfish, a pirate ship and an erupting volcano, all dreamed up from noise](docs/banner.jpg)

For a large image with one clear subject, as above, dream small and then enlarge the result:

```
uv run dream resnet_classes 107 --size 224
uv run deepdream outputs/resnet_classes_107_224.png resnet_classes 107 --size 1024 --steps 6
```

`deepdream` starts from a photo and exaggerates what a layer already sees in it:

```
uv run deepdream photos/london-new-year.jpg                # whole mixed4c layer, 2048 px
uv run deepdream photos/london-new-year.jpg --steps 3      # gentler, keeps more of the photo
uv run deepdream photos/london-new-year.jpg mixed4a 97     # one layer and channel
uv run deepdream photos/karlsruhe-palace.jpg clip_layer4 1326   # Christmas from CLIP, 1024 px
```

Both can follow a text instead of a layer, using CLIP. English works best:

```
uv run dream --text "fireworks over a city at night"
uv run deepdream photos/karlsruhe-palace.jpg --text "a palace made of ice" --steps 20
```

`vla/` is a separate project that dreams camera images for SmolVLA, a model that steers a robot arm. It changes
what the robot sees until it does what we want (needs a GPU, downloads about 1 GB or more on first use):

```
uv run vla close                               # what makes it close its gripper?
uv run vla close --camera wrist                # change only the wrist camera
uv run vla open --frame holding                # start from a frame where it holds the bowl
uv run vla-see photos/karlsruhe-palace.jpg     # redraw a photo from what its vision keeps
```

Images are saved to `outputs/`. Self-checks: `uv run tests/test_dream.py`, `uv run tests/test_deepdream.py`,
`uv run tests/test_clip.py` and `uv run tests/test_resnet.py`.

Robot frames: [LIBERO](https://huggingface.co/datasets/lerobot/libero_goal_image), Apache 2.0.

Photos (dreams made from them are modified versions):

- [London Eye - New Year 2020 Fireworks](https://commons.wikimedia.org/wiki/File:London_Eye_-_New_Year_2020_Fireworks.jpg)
  by sergejf, [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/)
- [Karlsruhe Palace](https://commons.wikimedia.org/wiki/File:20190906_Karlsruhe_Palace_02.jpg)
  by Flocci Nivis, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), resized

## License

The code is under the [MIT license](LICENSE). The photos and robot frames keep their own licenses, listed above.
