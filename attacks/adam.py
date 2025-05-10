import torch
from .attack import Attack


class Adam(Attack):
    def attack(self, images, return_noise=False, eps=32/255, num_iters=8, lr=2e-3):
        images = images.to(self.device)
        noise = ((2 * torch.rand_like(images)) - 1) * eps
        noise.requires_grad_(True)
        optimizer = torch.optim.Adam([noise], lr=lr)

        for _ in range(num_iters):
            loss = self.vae.encode(images + noise).latent_dist.mean.norm()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            noise.data = torch.clamp(noise.data, -eps, eps)

        result = torch.clamp(images + noise, 0, 1).detach().cpu()
        if return_noise:
            return result, noise.detach().cpu()
        return result