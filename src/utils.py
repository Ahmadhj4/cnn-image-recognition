import torch


def get_device():
    """
    This checks whether CUDA (GPU) is available.
    If not, it uses CPU.

    On many Macs, this will usually be CPU unless specific acceleration is configured.
    """
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")