# One Noise to Fool Them All

Official implementation of **"One Noise to Fool Them All: Universal Adversarial Defenses Against Image Editing"**

📄 [Paper](assets/34_One_Noise_to_Fool_Them_All_.pdf) · 🌐 [Workshop](https://cvpr25-advml.github.io)

> **Accepted at CVPR Workshop 2025** — [*The 5th Workshop of Adversarial Machine Learning on Computer Vision: Foundation Models + X*](https://cvpr25-advml.github.io)

---

## Abstract

Recent advances in image-to-image editing models offer both benefits and risks. While they enhance creativity, accessibility, and applications in fields ranging from medicine to environmental science, they can also enable misuse, such as identity manipulation, copyright infringement, and deepfake creation. The dual nature of these technologies necessitates sophisticated defensive strategies that can proactively mitigate emerging risks. Image immunization techniques have emerged as a promising solution for addressing these challenges, employing adversarial perturbation strategies to disrupt potential malicious model capabilities. This research advances the state of the art by introducing novel methods to universalize immunization approaches, extending protective mechanisms beyond single-image scenarios to create more comprehensive and robust defense strategies against unauthorized image transformations and achieve true immunization.

---

## Background

Image editing with diffusion models has gotten scarily good. Tools like Stable Diffusion's img2img pipeline can take any photo and convincingly change its style, lighting, content — you name it. That's great for artists and creators, but terrible if someone takes *your* photo and does things with it you never consented to.

A few recent works have tried to tackle this problem by "immunizing" images — adding tiny adversarial perturbations that are invisible to humans but completely throw off the diffusion model when it tries to edit the image:

- **[PhotoGuard](https://arxiv.org/abs/2302.06588)** (Salman et al., MIT 2023) was one of the first to explore this idea. They proposed an *encoder attack* that perturbs the image so the VAE encoder maps it to a garbage latent code, and a more sophisticated *diffusion attack* that optimizes perturbations against the full diffusion process. Both approaches craft noise per image.

- **[Posterior Collapse Attack (PCA)](https://arxiv.org/abs/2408.10901)** (Zheng et al., 2024) took a different angle by exploiting a well-known failure mode of VAEs — posterior collapse. Instead of trying to push the latent code to some arbitrary bad region, PCA specifically forces the VAE posterior to collapse onto the prior, making the latent representation completely uninformative. This is more efficient since it only targets the encoder, not the whole diffusion model. They proposed two variants: *PCA-* (pushing the posterior toward a degenerate point) and *PCA+* (maximizing the negative KL divergence to induce collapse).

- **[Universal Adversarial Perturbations (UAP)](https://arxiv.org/abs/1610.08401)** (Moosavi-Dezfooli et al., 2017) showed that it's possible to find a single, image-agnostic perturbation that fools classifiers on most inputs. The idea of a universal perturbation — one noise vector that generalizes across images — is a key inspiration behind the multi-image approach in this work.

### So what's different here?

Both PhotoGuard and PCA work great, but they compute a **separate noise for each image**. That's expensive and impractical if you want to protect an entire album or dataset. You'd need to run the full optimization pipeline for every single photo.

This work asks: **can we learn one universal noise that protects many images at once?** Borrowing the idea of universal perturbations from UAP and combining it with the loss functions from PhotoGuard and PCA, we optimize a single shared perturbation across a dataset of images using PyTorch Lightning. The result is a noise tensor you can train once and slap onto any new image — no per-image optimization needed. We call these the *multi-image* variants (`MultiAdam`, `MultiPCAMinus`, `MultiPCAPlus`), alongside the standard single-image baselines for comparison.

## Attacks

We implement several adversarial attack strategies, broadly falling into two categories:

### Single-image attacks
Each image gets its own tailored noise. More precise, but you need to run the optimization for every image.

| Attack | Optimizer | Loss |
|---|---|---|
| `Adam` | Adam | Latent mean norm |
| `PGD` | Signed gradient | Latent mean norm |
| `FGSM` | Single gradient step | Latent mean norm |
| `PCAMinusPGD` / `PCAMinusAdam` | PGD / Adam | (mean² + std²) / ε |
| `PCAPlusPGD` / `PCAPlusAdam` | PGD / Adam | Negative KL divergence |
| `AutoPGD` | Adaptive PGD | Latent mean norm |

### Multi-image attacks (universal noise)
One noise to fool them all. A single perturbation optimized across an entire dataset.

| Attack | Loss |
|---|---|
| `MultiAdam` | Latent mean norm |
| `MultiPCAMinus` | (mean² + std²) / ε |
| `MultiPCAPlus` | Negative KL divergence |
| `UAP` | Iterative universal perturbation |

Multi-image attacks use PyTorch Lightning for training and produce a reusable noise tensor that can be applied to new images without re-optimization.

## Repo Structure

```
one_noise/
├── attacks/                    # All attack implementations
│   ├── attack.py               # Base Attack class
│   ├── adam.py                 # Adam optimizer attack
│   ├── pgd.py                 # PGD attack
│   ├── fgsm.py                # FGSM attack
│   ├── pca_minus.py           # PCA- variants (PGD + Adam)
│   ├── pca_plus.py            # PCA+ variants (PGD + Adam)
│   ├── autopgd.py             # Auto-PGD with adaptive step size
│   ├── multi_adam.py           # Universal noise via Adam
│   ├── multi_pca_minus.py     # Universal noise via PCA-
│   ├── multi_pca_plus.py      # Universal noise via PCA+
│   ├── uap.py                 # Universal Adversarial Perturbation
│   └── utils.py               # Preprocessing, projection utilities
│
├── scripts/                    # Bash scripts to run everything
│   ├── run_all_single_attacks.sh
│   ├── run_all_multi_attacks.sh
│   ├── run_all_edits.sh
│   ├── run_all_metrics.sh
│   └── run_pipeline.sh        # Master script: attacks → edits → metrics
│
├── dataset/                    # Put your images here
│   ├── train/                  # Training images
│   └── test/                   # Test images
│
├── run_single_attack.py        # CLI for single-image attacks
├── run_multi_attack.py         # CLI for multi-image attacks
├── apply_noise.py              # Apply a saved noise to new images
├── generate_edits.py           # Generate SD img2img edits
├── calculate_metrics.py        # Compute SSIM, PSNR, VIFp, FSIM
└── README.md
```

## Quick Start

### Install dependencies

```bash
pip install torch torchvision diffusers lightning piq tqdm pillow
```

### Using attacks in your code

```python
import torch
from diffusers import StableDiffusionPipeline
from attacks import Adam, MultiPCAMinus
from attacks.utils import process
from PIL import Image

# Load the VAE
pipe = StableDiffusionPipeline.from_pretrained("runwayml/stable-diffusion-v1-5")
vae = pipe.vae.eval()

# --- Single image attack ---
atk = Adam(vae, device="cuda")
img = process(Image.open("my_photo.png").convert("RGB"))  # returns (1, 3, 512, 512) tensor
protected = atk.attack(img, eps=32/255, num_iters=100)
# protected is a (1, 3, 512, 512) tensor, visually identical to orig but SD edits break

# Want the noise too?
protected, noise = atk.attack(img, return_noise=True, eps=32/255, num_iters=100)

# --- Multi-image attack (universal noise) ---
# Stack multiple images into a single tensor
images = torch.cat([process(Image.open(f)) for f in image_files], dim=0)

atk = MultiPCAMinus(vae, eps=32/255, num_iters=10, device="cuda")
protected = atk.attack(images, batch_size=4)

# The learned noise is stored — apply it to new images later
new_images = torch.cat([process(Image.open(f)) for f in new_files], dim=0)
protected_new = atk.apply(new_images)

# Save the noise for later
torch.save(atk.noise, "noise.pt")
```

### Running the full pipeline via CLI

```bash
# Run a single attack
python run_single_attack.py --attack adam --input-dir dataset --output-dir output/adam --device cuda

# Run a multi-image attack (trains noise on train set, applies to test set)
python run_multi_attack.py --attack multi_pca_minus --input-dir dataset --output-dir output/multi_pca_minus --noise-path output/multi_pca_minus/noise.pt

# Apply saved noise to new images
python apply_noise.py --noise-path output/multi_pca_minus/noise.pt --input-dir new_images --output-dir protected_images

# Generate SD edits on protected images
python generate_edits.py --input-dir output/adam --output-dir output_edited/adam --device cuda

# Evaluate how badly the edits were degraded
python calculate_metrics.py --nat-dir output_edited/natural --adv-dir output_edited/adam --output metrics/adam.json
```

### Run everything at once

```bash
# This runs all attacks, generates edits, and computes metrics
bash scripts/run_pipeline.sh dataset output output_edited metrics cuda
```

## Evaluation

We measure the degradation of image edits using standard image quality metrics:
- **SSIM** — structural similarity
- **PSNR** — peak signal-to-noise ratio
- **VIFp** — visual information fidelity
- **FSIM** — feature similarity

Lower metric values between the natural edits and adversarial edits = the attack worked better at degrading the editing quality.

## Citation

```bibtex
@inproceedings{singhal2025onenoise,
  title={One Noise to Fool Them All: Universal Adversarial Defenses Against Image Editing},
  author={Singhal, Shorya and Badgujar, Parth and Bhardwaj, Devansh},
  booktitle={The 5th Workshop of Adversarial Machine Learning on Computer Vision: Foundation Models + X, CVPR},
  year={2025}
}
```
