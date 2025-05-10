import os
import argparse
import torch
from PIL import Image
from tqdm import tqdm
from diffusers import StableDiffusionPipeline
from attacks import Adam, PGD, FGSM, PCAMinusPGD, PCAMinusAdam, PCAPlusPGD, PCAPlusAdam, AutoPGD
from attacks.utils import process

ATTACKS = {
    "adam": Adam,
    "pgd": PGD,
    "fgsm": FGSM,
    "pca_minus_pgd": PCAMinusPGD,
    "pca_minus_adam": PCAMinusAdam,
    "pca_plus_pgd": PCAPlusPGD,
    "pca_plus_adam": PCAPlusAdam,
    "autopgd": AutoPGD,
}

def load_vae(device):
    pipe = StableDiffusionPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5", torch_dtype=torch.float16,
        safety_checker=None, requires_safety_checker=False,
    )
    return pipe.vae.to(device).float()

def load_images(img_dir):
    imgs = []
    names = []
    for name in sorted(os.listdir(img_dir)):
        img = Image.open(os.path.join(img_dir, name)).convert("RGB")
        imgs.append(process(img))
        names.append(name)
    return torch.cat(imgs, dim=0), names

def save_images(images, names, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    for img, name in zip(images, names):
        img = img.clamp(0, 1).permute(1, 2, 0).mul(255).byte().numpy()
        Image.fromarray(img).save(os.path.join(out_dir, os.path.splitext(name)[0] + ".png"))

def run(attack_name, input_dir, output_dir, device, eps, num_iters):
    vae = load_vae(device)
    atk_cls = ATTACKS[attack_name]
    atk = atk_cls(vae, device=device)

    for split in ["train", "test"]:
        split_dir = os.path.join(input_dir, split)
        if not os.path.exists(split_dir):
            continue
        images, names = load_images(split_dir)
        print(f"[{attack_name}] Attacking {len(names)} {split} images")

        results = []
        for i in tqdm(range(len(images)), desc=f"{attack_name}/{split}"):
            img = images[i:i+1]
            out = atk.attack(img, eps=eps, num_iters=num_iters)
            results.append(out)
        results = torch.cat(results, dim=0)
        save_images(results, names, os.path.join(output_dir, split))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--attack", type=str, required=True, choices=list(ATTACKS.keys()))
    parser.add_argument("--input-dir", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--eps", type=float, default=32/255)
    parser.add_argument("--num-iters", type=int, default=100)
    args = parser.parse_args()
    run(args.attack, args.input_dir, args.output_dir, args.device, args.eps, args.num_iters)
