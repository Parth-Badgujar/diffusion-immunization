import os
import json
import argparse
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
from piq import ssim, fsim, psnr, vif_p


def calc_metrics(dir1, dir2, device="cuda"):
    imgs1 = sorted(os.listdir(dir1))
    imgs2 = sorted(os.listdir(dir2))
    dict1 = {f.split(".")[0][-8:]: f for f in imgs1}
    dict2 = {f.split(".")[0][-8:]: f for f in imgs2}
    keys = sorted(set(dict1.keys()) & set(dict2.keys()))
    print(f"Comparing {len(keys)} image pairs from {dir1} and {dir2}")

    scores = {"ssim": [], "psnr": [], "vifp": [], "fsim": []}
    for key in tqdm(keys):
        t1 = torch.from_numpy(
            np.array(Image.open(os.path.join(dir1, dict1[key])).convert("RGB"))
        ).permute(2, 0, 1).float().div(255).unsqueeze(0).to(device)
        t2 = torch.from_numpy(
            np.array(Image.open(os.path.join(dir2, dict2[key])).convert("RGB"))
        ).permute(2, 0, 1).float().div(255).unsqueeze(0).to(device)

        scores["ssim"].append(ssim(t1, t2).item())
        scores["psnr"].append(psnr(t1, t2).item())
        scores["vifp"].append(vif_p(t1, t2).item())
        scores["fsim"].append(fsim(t1, t2).item())

    return {k: sum(v) / len(v) if v else 0 for k, v in scores.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--nat-dir", type=str, required=True)
    parser.add_argument("--adv-dir", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    results = {}
    for split in ["train_edited", "test_edited"]:
        nat_split = os.path.join(args.nat_dir, split)
        adv_split = os.path.join(args.adv_dir, split)
        if not os.path.exists(nat_split) or not os.path.exists(adv_split):
            continue
        for p in range(1, 5):
            nat_p = os.path.join(nat_split, f"edited_p{p}")
            adv_p = os.path.join(adv_split, f"edited_p{p}")
            if os.path.exists(nat_p) and os.path.exists(adv_p):
                key = f"{split}/prompt_{p}"
                results[key] = calc_metrics(nat_p, adv_p, args.device)
                print(f"{key}: {results[key]}")

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved metrics to {args.output}")
