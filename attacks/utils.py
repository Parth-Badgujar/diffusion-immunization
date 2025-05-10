import torch
from typing import Union
import torchvision.transforms as T
from PIL import Image


def process(image: Image.Image) -> torch.Tensor:
    resize = T.Resize(512)
    crop = T.CenterCrop(512)
    image = crop(resize(image)).convert("RGB")
    image = T.ToTensor()(image) * 2.0 - 1.0
    return image.unsqueeze(0)


def random_sphere(nb_points, nb_dims, radius, norm):
    if norm == 1:
        u = torch.rand(nb_points, nb_dims)
        v = torch.sort(u, dim=1).values
        v_pre = torch.cat([torch.zeros(nb_points, 1), v[:, :nb_dims - 1]], dim=1)
        x = v - v_pre
        signs = torch.randint(0, 2, (nb_points, nb_dims)).float() * 2 - 1
        return radius * x * signs

    elif norm == 2:
        a = torch.randn(nb_points, nb_dims)
        s2 = (a ** 2).sum(dim=1)
        base = radius / s2.sqrt()
        return a * base.unsqueeze(1)

    elif norm in [torch.inf, float('inf')]:
        if isinstance(radius, torch.Tensor):
            radius = radius * torch.ones(nb_points, nb_dims)
        return torch.empty(nb_points, nb_dims).uniform_(-radius, radius)

    raise NotImplementedError(f"Norm {norm} not supported")


def projection(values, eps, norm_p):
    norm = float('inf') if norm_p in [torch.inf, float('inf'), 'inf'] else float(norm_p)
    shape = values.shape
    v = values.reshape(len(values), -1)

    if isinstance(eps, (int, float)):
        eps_t = torch.full_like(v, eps)
    else:
        eps_t = eps.reshape(len(eps), -1).expand_as(v)

    if norm == float('inf'):
        v = v.sign() * torch.min(v.abs(), eps_t)
    else:
        v_norm = torch.norm(v, p=norm, dim=1, keepdim=True)
        scale = torch.where(v_norm > 0, torch.clamp(eps_t[:, [0]] / v_norm, max=1.0), torch.ones_like(v_norm))
        v = v * scale

    return v.reshape(shape)
