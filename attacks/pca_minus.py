import torch
from .attack import Attack


class PCAMinusPGD(Attack):
    def attack(self, images, return_noise=False, eps=16/255, num_iters=100, step_size=2):
        images = images.to(self.device)
        noise = ((2 * torch.rand_like(images)) - 1) * eps
        noise.requires_grad_(True)
        v = 1e-8

        for _ in range(num_iters):
            dist = self.vae.encode(images + noise).latent_dist
            loss = ((dist.mean ** 2 + dist.std ** 2).sum()) / v
            loss.backward()
            noise.data = torch.clamp(noise.data - step_size * noise.grad.sign(), -eps, eps)
            noise.grad.zero_()

        result = torch.clamp(images + noise, 0, 1).detach().cpu()
        if return_noise:
            return result, noise.detach().cpu()
        return result


class PCAMinusAdam(Attack):
    def attack(self, images, return_noise=False, eps=6e-2, num_iters=100, lr=2e-3):
        images = images.to(self.device)
        noise = ((2 * torch.rand_like(images)) - 1) * eps
        noise.requires_grad_(True)
        optimizer = torch.optim.Adam([noise], lr=lr)
        v = 1e-5

        for _ in range(num_iters):
            dist = self.vae.encode(images + noise).latent_dist
            loss = ((dist.mean ** 2 + dist.std ** 2).sum()) / v
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            noise.data = torch.clamp(noise.data, -eps, eps)

        result = torch.clamp(images + noise, 0, 1).detach().cpu()
        if return_noise:
            return result, noise.detach().cpu()
        return result