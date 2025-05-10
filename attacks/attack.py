import torch
from torch import Tensor, nn
from abc import ABC, abstractmethod


class Attack(ABC):
    def __init__(self, vae: nn.Module, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.vae = vae.to(self.device)
        self.vae.requires_grad_(False)
        self.noise: Tensor = None

    @abstractmethod
    def attack(self, images: Tensor, return_noise=False, **kwargs):
        pass