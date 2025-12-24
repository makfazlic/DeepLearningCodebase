# %%
import torch
from diffusers import StableDiffusionPipeline
from diffusers import AutoPipelineForText2Image

print("torch.cuda.is_available() ?=", torch.cuda.is_available())
print("torch.version.cuda ?=", torch.version.cuda)

# %%
pipe = AutoPipelineForText2Image.from_pretrained(
    "stabilityai/sd-turbo",
    torch_dtype=torch.float16
).to("cuda")

prompt = "Person reading a book in a park with a scar on the face, digital art"

image = pipe(
    prompt,
    num_inference_steps=100,
    guidance_scale=0.0
).images[0]
# %%
image.save(f"{prompt}.png")


