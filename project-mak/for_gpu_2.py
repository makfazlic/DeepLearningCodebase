from diffusers import StableDiffusionInstructPix2PixPipeline
import torch
from PIL import Image

init_image = Image.open("person.jpg").convert("RGB")
pipe = StableDiffusionInstructPix2PixPipeline.from_pretrained(
    "timbrooks/instruct-pix2pix",
    torch_dtype=torch.float16
)
pipe.to("cuda")

edited = pipe("make the pants blue", image=init_image).images[0]
edited.save("edited.png")