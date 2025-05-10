import lightning as L
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from .attack import Attack


class _Module(L.LightningModule):
    def __init__(self, eps, model, lr):
        super().__init__()
        self.eps = eps
        self.noise = nn.Parameter(torch.rand((1, 3, 512, 512)) * 2 * eps - eps)
        self.model = model
        self.model.eval()
        self.model.requires_grad_(False)
        self.lr = lr

    def forward(self, x):
        x = x[0]
        x_adv = x + self.noise
        b, c, h, w = self.model.encode(x_adv).latent_dist.mean.shape
        return self.model.encode(x_adv).latent_dist.mean.reshape(b, c * h * w).norm(dim=1).mean()

    def training_step(self, batch, batch_idx):
        loss = self(batch)
        self.log("loss", loss.item(), on_step=True, on_epoch=True, prog_bar=True)
        return loss

    def configure_optimizers(self):
        return [torch.optim.Adam(self.parameters(), lr=self.lr)]

    def on_train_batch_end(self, *args):
        self.noise.data = torch.clamp(self.noise.data, -self.eps, self.eps)


class MultiAdam(Attack):
    def __init__(self, vae, eps=32/255, num_iters=10, lr=0.05, precision="16-mixed",
                 log_every_n_steps=5, early_stop_callback=None, device=None):
        super().__init__(vae, device=device)
        self.eps = eps
        self.num_iters = num_iters
        self.lr = lr
        self.precision = precision
        self.log_every_n_steps = log_every_n_steps
        self.early_stop_callback = early_stop_callback

        self._module = _Module(self.eps, self.vae, self.lr)

        callbacks = [self.early_stop_callback] if self.early_stop_callback else []
        self._trainer = L.Trainer(
            accelerator="auto", precision=self.precision, max_epochs=self.num_iters,
            log_every_n_steps=self.log_every_n_steps, strategy="auto", callbacks=callbacks,
        )

    def attack(self, images, return_noise=False, batch_size=4, num_workers=1):
        dl = DataLoader(TensorDataset(images), batch_size=batch_size, num_workers=num_workers)
        self._trainer.fit(self._module, dl)
        self.noise = self._module.noise.data.detach().cpu()
        result = torch.clamp(images.cpu() + self.noise, 0, 1)
        if return_noise:
            return result, self.noise
        return result

    def apply(self, images):
        return torch.clamp(images.cpu() + self.noise, 0, 1)
