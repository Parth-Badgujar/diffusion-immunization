import torch
from .attack import Attack


class FGSM(Attack):
    def attack(self, images, return_noise=False, eps=0.3):
        images = images.to(self.device).requires_grad_(True)
        loss = self.vae.encode(images).latent_dist.mean.norm()
        grad = torch.autograd.grad(loss, images)[0]

        noise = eps * grad.sign()
        result = torch.clamp(images + noise, 0, 1).detach().cpu()
        if return_noise:
            return result, noise.detach().cpu()
        return result