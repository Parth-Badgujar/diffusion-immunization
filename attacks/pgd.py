import torch
from .attack import Attack


class PGD(Attack):
    def attack(self, images, return_noise=False, eps=32/255, num_iters=8, alpha=1e-2):
        images = images.to(self.device)
        noise = ((2 * torch.rand_like(images)) - 1) * eps

        for _ in range(num_iters):
            noise = noise.detach().requires_grad_(True)
            loss = self.vae.encode(images + noise).latent_dist.mean.norm()
            loss.backward()

            with torch.no_grad():
                noise = noise + alpha * noise.grad.sign()
                noise = torch.clamp(noise, -eps, eps)

        result = torch.clamp(images + noise, 0, 1).detach().cpu()
        if return_noise:
            return result, noise.detach().cpu()
        return result