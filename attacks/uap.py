import torch
import random
from .attack import Attack
from .utils import projection


class UAP(Attack):
    def __init__(self, vae, attacker, delta=0.2, max_iter=5, eps=32/255,
                 loss_min=0, device=None, norm=torch.inf):
        super().__init__(vae, device=device)
        self.attacker = attacker
        self.delta = delta
        self.max_iter = max_iter
        self.eps = eps
        self.norm = norm
        self.loss_min = loss_min

    def _calc_loss(self, images):
        images = images.to(self.device)
        total = 0.0
        for i in range(len(images)):
            with torch.no_grad():
                mean = self.vae.encode(images[i:i+1]).latent_dist.mean
                total += mean.reshape(1, -1).norm().item()
        return total / len(images)

    def attack(self, images, return_noise=False):
        x = images.to(self.device).float()
        noise = torch.zeros_like(x[[0]])
        n = len(x)

        loss_best = self._calc_loss(x)
        success_rate = 0.0
        nb_iter = 0

        while success_rate < 1.0 - self.delta and nb_iter < self.max_iter:
            idx = random.sample(range(n), n)
            for i in idx:
                x_i = x[i:i+1]
                cur_loss = self.vae.encode(x_i + noise).latent_dist.mean.reshape(1, -1).norm()

                if cur_loss > self.loss_min:
                    adv_xi = self.attacker.attack(x_i + noise)
                    if not isinstance(adv_xi, torch.Tensor):
                        adv_xi = torch.tensor(adv_xi).to(self.device)
                    adv_xi = adv_xi.to(self.device)
                    noise_tmp = projection(adv_xi - x_i, self.eps, self.norm)
                    new_loss = self._calc_loss(x + noise_tmp)
                    if new_loss < loss_best:
                        noise = adv_xi - x_i
                        noise = projection(noise, self.eps, self.norm)
                        loss_best = new_loss

            nb_iter += 1
            loss_best = self._calc_loss(x + noise)
            success_rate = (torch.tensor(loss_best) < self.loss_min).float().item()

        self.noise = noise.detach().cpu()
        result = torch.clamp(x + noise, 0, 1).detach().cpu()
        if return_noise:
            return result, self.noise
        return result

    def apply(self, images):
        return torch.clamp(images.cpu() + self.noise, 0, 1)