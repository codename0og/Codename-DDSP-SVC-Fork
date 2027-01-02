import torch

from .redimnet2 import ReDimNet2Custom, ReDimNet2Wrap


def load_local(path):
    """Load a released ReDimNet2 checkpoint from a local .pt file."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = ReDimNet2Wrap(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model
