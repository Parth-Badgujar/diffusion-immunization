import os
import argparse
import torch
from PIL import Image
from diffusers import StableDiffusionPipeline
from attacks import MultiAdam, MultiPCAMinus, MultiPCAPlus
from attacks.utils import process

ATTACKS = {
    "multi_adam": MultiAdam,
    "multi_pca_minus": MultiPCAMinus,
    "multi_pca_plus": MultiPCAPlus,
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

def run(attack_name, input_dir, output_dir, noise_path, device, eps, num_iters, batch_size):
    vae = load_vae(device)
    atk_cls = ATTACKS[attack_name]
    atk = atk_cls(vae, eps=eps, num_iters=num_iters, device=device)

    train_dir = os.path.join(input_dir, "train")
    if os.path.exists(train_dir):
        images, names = load_images(train_dir)
        print(f"[{attack_name}] Training noise on {len(names)} train images")
        result = atk.attack(images, batch_size=batch_size)
        save_images(result, names, os.path.join(output_dir, "train"))
        torch.save(atk.noise, noise_path)
        print(f"Noise saved to {noise_path}")

    test_dir = os.path.join(input_dir, "test")
    if os.path.exists(test_dir):
        images, names = load_images(test_dir)
        print(f"[{attack_name}] Applying noise to {len(names)} test images")
        result = atk.apply(images)
        save_images(result, names, os.path.join(output_dir, "test"))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--attack", type=str, required=True, choices=list(ATTACKS.keys()))
    parser.add_argument("--input-dir", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--noise-path", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--eps", type=float, default=32/255)
    parser.add_argument("--num-iters", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    run(args.attack, args.input_dir, args.output_dir, args.noise_path, args.device, args.eps, args.num_iters, args.batch_size)
