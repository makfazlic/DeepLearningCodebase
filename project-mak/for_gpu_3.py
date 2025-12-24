import torch
from PIL import Image
from diffusers import AutoPipelineForImage2Image
import os

print("HF_HOME =", os.environ.get("HF_HOME"))
print("HF_HUB_CACHE =", os.environ.get("HF_HUB_CACHE"))
print("torch.cuda.is_available() ?=", torch.cuda.is_available())
print("torch.version.cuda ?=", torch.version.cuda)

init_image = Image.open("/home/mfazlic/project-mak/out2.png").convert("RGB")

pipe = AutoPipelineForImage2Image.from_pretrained(
    "runwayml/stable-diffusion-v1-5",   # <-- NOT the inpainting model
    torch_dtype=torch.float16,
    safety_checker=None,               # <-- disable black outputs
    feature_extractor=None,
).to("cuda")

# Memory helpers (important on 16GB)
pipe.enable_attention_slicing()
pipe.enable_vae_slicing()
pipe.enable_vae_tiling()

# If xformers installed:
try:
    pipe.enable_xformers_memory_efficient_attention()
except Exception:
    pass

prompt = "solid blue shirt, same person, same face, same age, photorealistic"
negative_prompt = "young, younger, de-aged, face change, different person, logo, text, nude"

generator = torch.Generator("cuda").manual_seed(42)

out = pipe(
    prompt=prompt,
    negative_prompt=negative_prompt,
    image=init_image,
    strength=0.30,            # lower helps preserve face; raise to ~0.25 if shirt doesn't change
    guidance_scale=6.0,
    num_inference_steps=30,
    generator=generator,
).images[0]

out.save("/home/mfazlic/final.png")
print("Saved /home/mfazlic/final.png")
