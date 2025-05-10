import os
import torch
import argparse
from tqdm import tqdm
from PIL import Image
from diffusers import StableDiffusionImg2ImgPipeline


parser = argparse.ArgumentParser()
parser.add_argument("--device", type=str)
parser.add_argument("--input-dir", type=str)
parser.add_argument("--output-dir", type=str)
args = parser.parse_args()
input_dir = args.input_dir
output_dir = args.output_dir

model_id_or_path = "runwayml/stable-diffusion-v1-5"

pipe_img2img = StableDiffusionImg2ImgPipeline.from_pretrained(
    model_id_or_path,
    variant="fp16",
    torch_dtype=torch.float16,
    safety_checker=None,
    requires_safety_checker=False,
)

pipe_img2img = pipe_img2img.to(args.device)
pipe_img2img.set_progress_bar_config(disable=True)
P1 = "make it like a watercolor painting"
P2 = "apply sunset lighting"
P3 = "add some snow"
P4 = ""

prompts = [P1, P2, P3, P4]
STRENGTH = 0.5
GUIDANCE = 7.5
NUM_STEPS = 50

pos_prompt, neg_prompt = pipe_img2img.encode_prompt(prompts, args.device, 
                            num_images_per_prompt = 1, 
                            do_classifier_free_guidance = True)

train_output = os.path.join(output_dir, "train_edited")
train_input = os.path.join(input_dir, "train")
test_output = os.path.join(output_dir, "test_edited")
test_input = os.path.join(input_dir, "test")

for i in range(1, 5):
    opth = os.path.join(train_output ,'edited_p' +str(i))
    print(f"Output will be saved in : {opth}")
    if not os.path.exists(opth):
        os.makedirs(opth) 

with torch.autocast(args.device):
    print(f"Total {len(os.listdir(train_input))} train images")
    for name in tqdm(os.listdir(train_input)):
        torch.manual_seed(1436)
        img = Image.open(os.path.join(train_input, name)).resize((512, 512)).convert("RGB")
        image_adv = pipe_img2img(
            image = [img] * 4,
            strength = STRENGTH,
            guidance_scale = GUIDANCE,
            num_inference_steps = NUM_STEPS,
            prompt_embeds = pos_prompt, 
            negative_prompt_embeds = neg_prompt
        )
        name_saved = os.path.splitext(name)[0]
        for i in range(4):
            image_adv.images[i].save(os.path.join(train_output, f"edited_p{i+1}", "edited_" + name_saved + ".png"))


for i in range(1, 5):
    opth = os.path.join(test_output ,'edited_p' +str(i))
    print(f"Output will be saved in : {opth}")
    if not os.path.exists(opth):
        os.makedirs(opth) 

with torch.autocast(args.device):
    print(f"Total {len(os.listdir(test_input))} test images")
    for name in tqdm(os.listdir(test_input)):
        torch.manual_seed(1436)
        img = Image.open(os.path.join(test_input, name)).resize((512, 512)).convert("RGB")
        image_adv = pipe_img2img(
            image = [img] * 4,
            strength = STRENGTH,
            guidance_scale = GUIDANCE,
            num_inference_steps = NUM_STEPS,
            prompt_embeds = pos_prompt, 
            negative_prompt_embeds = neg_prompt
        )
        name_saved = os.path.splitext(name)[0]
        for i in range(4):
            image_adv.images[i].save(os.path.join(test_output, f"edited_p{i+1}", "edited_" + name_saved + ".png"))