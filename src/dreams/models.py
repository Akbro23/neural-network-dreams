"""All layers we can dream about, and the network each belongs to."""

from dreams import clip, inception, resnet

CHANNELS = inception.CHANNELS | clip.CHANNELS | resnet.CHANNELS


def load(layer, device):
    if layer in clip.CHANNELS:
        return clip.Clip(device)
    if layer in resnet.CHANNELS:
        return resnet.ResNet(device)
    return inception.Inception(device)
