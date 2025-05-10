import os
import argparse
import torch
from PIL import Image
from tqdm import tqdm
from attacks.utils import process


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

def run(noise_path, input_dir, output_dir):
    noise = torch.load(noise_path, map_location="cpu")
    print(f"Loaded noise: {noise.shape}")
    images, names = load_images(input_dir)
    result = torch.clamp(images + noise, 0, 1)
    save_images(result, names, output_dir)
    print(f"Saved {len(names)} images to {output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--noise-path", type=str, required=True)
    parser.add_argument("--input-dir", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    args = parser.parse_args()
    run(args.noise_path, args.input_dir, args.output_dir)
