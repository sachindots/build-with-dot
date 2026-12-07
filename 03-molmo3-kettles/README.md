# Molmo 3 on one photo: point to things and guess how far away they are

Ai2's [Molmo 3](https://allenai.org/blog/molmo3) (4B, Apache-2.0) looks at a single photo, points at objects you name, and estimates their distance from the camera.

| Prompt | Answer |
|---|---|
| Point to each kettle and tell me how far each is from the camera. | front kettle 0.41 m, back kettle 0.68 m |
| Point to the kettle handles and tell me how far each is from the camera. | front handle 0.54 m, back handle 0.69 m |
| Point to the spoon. | one point on the spoon (confidence 0.997) |

The dots and labels in `outputs/*.png` are drawn by `run_molmo.py` from the model's answers (`outputs/molmo3-answers.json`). The distances are the model's estimates; there is no measured ground truth for this photo.

## Run
```bash
uv venv .venv --python 3.12
VIRTUAL_ENV=.venv uv pip install torch torchvision "transformers==5.5.3" accelerate numpy pillow
mkdir -p outputs && .venv/bin/python run_molmo.py outputs
```
First run downloads the model (19.5 GB). On a 6 GB GPU (RTX 3060 laptop) the full-precision model is split between GPU and RAM: it loads in ~23 s and each answer takes 20-80 s. On a 12 GB+ GPU it fits entirely and is much faster.

**What didn't work:** 4-bit quantization (`run_molmo_4bit_failed.py`) fits in 6 GB but returned garbage or empty answers (`outputs/4bit-failed-answers.json`). Also, transformers 5.26 crashed with this model's code; 5.5.3 (the version Ai2 tested) works.

## Photo
"Copper tea kettles (Unsplash).jpg" by Athena Lam, CC0, [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Copper_tea_kettles_(Unsplash).jpg) (1920 px version).
