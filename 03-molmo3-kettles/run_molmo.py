# Molmo 3 4B (bf16, split between a 6 GB GPU and RAM) on one CC0 photo: points + depth. Saves annotated images and raw answers.
import json, sys, time
import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL = "allenai/Molmo3-4B"
OUT = sys.argv[1]
image = Image.open("kettles.jpg").convert("RGB")
PROMPTS = {
    "handles": "Point to the kettle handles and tell me how far each is from the camera.",
    "kettles": "Point to each kettle and tell me how far each is from the camera.",
    "spoon": "Point to the spoon.",
}

t0 = time.time()
processor = AutoProcessor.from_pretrained(MODEL, trust_remote_code=True)
model = AutoModelForImageTextToText.from_pretrained(
    MODEL, trust_remote_code=True, device_map="auto", dtype=torch.bfloat16, max_memory={0: "4GiB", "cpu": "16GiB"}).eval()
log = {"model": MODEL, "quant": "bf16, split GPU 4 GiB + CPU RAM (accelerate offload)", "load_s": round(time.time() - t0, 1),
       "vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2), "runs": {}}
font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 44)

for name, prompt in PROMPTS.items():
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    t = time.time()
    inputs = processor.apply_chat_template(messages, images=[image], tokenize=True).to("cuda")
    out = model.generate(**inputs, max_new_tokens=256, do_sample=False, return_dict_in_generate=True)
    ids = out.sequences[0, inputs["input_ids"].shape[1]:]
    answer = processor.decode(ids, out.grounding[0], images=[image])
    log["runs"][name] = {"prompt": prompt, "seconds": round(time.time() - t, 1), "answer": answer}
    img = image.copy(); d = ImageDraw.Draw(img)
    for el in answer.get("multi_modal", []):
        for c in el.get("coordinates", []):
            x, y = c["x"], c["y"]
            d.ellipse([x - 22, y - 22, x + 22, y + 22], fill=(255, 64, 160), outline="white", width=6)
            if c.get("depth") is not None and c["depth"] >= 0:
                label = f"{c['depth']:.2f} m"
                d.text((x + 30, y - 26), label, font=font, fill="white", stroke_width=5, stroke_fill="black")
    img.save(f"{OUT}/molmo3-{name}.png")
    print(name, json.dumps(answer)[:400], flush=True)

log["vram_peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
json.dump(log, open(f"{OUT}/molmo3-answers.json", "w"), indent=1, default=str)
print("done", log["load_s"], log["vram_peak_gb"])
