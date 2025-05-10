import torch
from torch import nn
import math
from .attack import Attack
from .utils import projection, random_sphere


class AutoPGD(Attack):
    def __init__(self, vae, device=None, norm=torch.inf, eps=32/255, eps_step=0.03,
                 max_iter=8, nb_random_init=1, batch_size=8):
        super().__init__(vae, device=device)
        self.norm = norm
        self.eps = eps
        self.eps_step = eps_step
        self.max_iter = max_iter
        self.nb_random_init = nb_random_init
        self.batch_size = batch_size

    def attack(self, images, return_noise=False):
        x = images.to(self.device).float()
        x_adv = x.clone()

        for _ in range(max(1, self.nb_random_init)):
            x_robust = x_adv.clone()
            x_init = x.clone()

            n = x_robust.shape[0]
            m = x_robust[0].numel()
            rand_pert = random_sphere(n, m, self.eps, self.norm).reshape(x_robust.shape).float().to(self.device)
            x_robust = x_robust + rand_pert
            x_robust = x_init + projection(x_robust - x_init, self.eps, self.norm)

            for batch_id in range(math.ceil(n / self.batch_size)):
                i1 = batch_id * self.batch_size
                i2 = min((batch_id + 1) * self.batch_size, n)
                x_k = x_robust[i1:i2].clone()
                x_init_batch = x_init[i1:i2].clone()

                p_0, p_1 = 0, 0.22
                var_w = [p_0, p_1]
                while True:
                    p_next = var_w[-1] + max(var_w[-1] - var_w[-2] - 0.03, 0.06)
                    if p_next > 1:
                        break
                    var_w.append(p_next)
                var_w = [math.ceil(p * self.max_iter) for p in var_w]

                bs = x_k.shape[0]
                ndim = x_k[0].dim()
                eta = torch.full((bs,) + (1,) * ndim, self.eps_step, device=self.device)
                count_cond = torch.zeros(bs, device=self.device)

                for k in range(self.max_iter):
                    tol = 1e-8
                    x_k_var = x_k.clone().requires_grad_(True)
                    loss = self.vae.encode(x_k_var).latent_dist.mean.norm()
                    grad = torch.autograd.grad(loss, x_k_var)[0].detach()
                    grad = -grad

                    if self.norm in [torch.inf, float('inf')]:
                        grad = grad.sign()
                    elif self.norm == 1:
                        dims = tuple(range(1, grad.dim()))
                        grad = grad / (grad.abs().sum(dim=dims, keepdim=True) + tol)
                    elif self.norm == 2:
                        dims = tuple(range(1, grad.dim()))
                        grad = grad / (grad.square().sum(dim=dims, keepdim=True).sqrt() + tol)

                    z_k_p_1 = x_k + eta * grad

                    if k == 0:
                        x_1 = x_init_batch + projection(z_k_p_1 - x_init_batch, self.eps, self.norm)
                        f_0 = self.vae.encode(x_k).latent_dist.mean.norm(dim=list(range(1, x_k.dim()))) 
                        f_1 = self.vae.encode(x_1).latent_dist.mean.norm(dim=list(range(1, x_1.dim())))
                        eta_prev = eta.clone()
                        f_max_prev = f_0.clone()
                        f_max = f_0.clone()
                        x_max = x_k.clone()
                        x_max_prev = x_init_batch.clone()

                        mask = f_1 >= f_0
                        if mask.any():
                            f_max[mask] = f_1[mask]
                            x_max[mask] = x_1[mask]
                        count_cond[mask] += 1
                        x_k_prev = x_k.clone()
                        x_k = x_1.clone()
                    else:
                        z_k_p_1 = x_init_batch + projection(z_k_p_1 - x_init_batch, self.eps, self.norm)
                        alpha = 0.75
                        x_k_p_1 = x_k + alpha * (z_k_p_1 - x_k) + (1 - alpha) * (x_k - x_k_prev)
                        x_k_p_1 = x_init_batch + projection(x_k_p_1 - x_init_batch, self.eps, self.norm)

                        f_k_p_1 = self.vae.encode(x_k_p_1).latent_dist.mean.norm(dim=list(range(1, x_k_p_1.dim())))

                        if (f_k_p_1 == 0).all():
                            x_k = x_k_p_1.clone()
                            break

                        mask = f_k_p_1 < f_max
                        count_cond[mask] += 1
                        x_max[mask] = x_k_p_1[mask]
                        x_max_prev[mask] = x_k[mask]
                        f_max[mask] = f_k_p_1[mask]

                        x_k_prev = x_k.clone()
                        x_k = x_k_p_1.clone()

                        if k in var_w:
                            rho = 0.75
                            idx = var_w.index(k)
                            cond1 = count_cond < rho * (k - var_w[idx - 1])
                            cond2 = (eta_prev.squeeze() == eta.squeeze()) & (f_max_prev == f_max)
                            cond = cond1 | cond2
                            eta[cond] /= 2
                            x_k[cond] = x_max[cond]
                            x_k_prev[cond] = x_max_prev[cond]
                            count_cond.zero_()
                            eta_prev = eta.clone()
                            f_max_prev = f_max.clone()

                x_robust[i1:i2] = x_k
            x_adv = x_robust

        result = torch.clamp(x_adv, 0, 1).detach().cpu()
        if return_noise:
            return result, (x_adv - x).detach().cpu()
        return result