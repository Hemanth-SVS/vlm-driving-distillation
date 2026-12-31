"""Side-by-side examples on unseen test frames: teacher vs. baseline student vs. distilled student.
Run from the project root. Writes results/qualitative_*.jpg and results/qualitative_examples.md"""
import os, json, torch
from PIL import Image, ImageDraw
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
from peft import PeftModel
from common import *

STUDENT = os.environ.get("STUDENT", "/content/models/Qwen2-VL-2B-Instruct")
ADAPTER = os.environ.get("ADAPTER", "submission/adapter")
N = int(os.environ.get("N_EXAMPLES", 3))

def main():
    os.makedirs("results", exist_ok=True)
    proc = AutoProcessor.from_pretrained(STUDENT, min_pixels=MIN_PIX, max_pixels=MAX_PIX)
    base = Qwen2VLForConditionalGeneration.from_pretrained(
        STUDENT, device_map={"": 0}, torch_dtype=torch.float16,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                               bnb_4bit_compute_dtype=torch.float16))
    model = PeftModel.from_pretrained(base, ADAPTER).eval()
    props = json.load(open(PROPS))
    teacher = {(o["key"], o["task"]): o["answer"] for o in torch.load(TEACHER_PT)}
    keys = [k for k, p in props.items() if p["split"] == "test"][::50][:N]

    def gen(k):
        p = props[k]; img = Image.open(p["image"]).convert("RGB")
        inp = proc(text=[chat_text(proc, build_prompt("scene", p["objects"]))], images=[img],
                   return_tensors="pt").to(model.device)
        with torch.no_grad():
            g = model.generate(**inp, max_new_tokens=80, do_sample=False)
        return proc.batch_decode(g[:, inp.input_ids.shape[1]:], skip_special_tokens=True)[0].strip()

    md = ["# Qualitative examples (test frames never seen in training)\n",
          "Green boxes: YOLO11s + ByteTrack proposals given to the model. Outputs capped at 80 new tokens.\n"]
    for k in keys:
        p = props[k]; img = Image.open(p["image"]).convert("RGB"); d = ImageDraw.Draw(img)
        for o in p["objects"]:
            d.rectangle(o["box"], outline=(0, 255, 0), width=3)
            d.text((o["box"][0] + 3, o["box"][1] + 3), f"#{o['id']}", fill=(255, 255, 0))
        img.save(f"results/qualitative_{k}.jpg")
        with model.disable_adapter():
            b = gen(k)
        s = gen(k); t = teacher[(k, "scene")]
        print(f"\n===== {k} =====\nTEACHER:   {t}\n\nBASELINE:  {b}\n\nDISTILLED: {s}")
        md += [f"## Frame {k}", f"![frame](qualitative_{k}.jpg)\n",
               f"**Teacher (7B):** {t}\n", f"**Baseline student:** {b}\n", f"**Distilled student:** {s}\n"]
    open("results/qualitative_examples.md", "w").write("\n".join(md))

if __name__ == "__main__":
    main()
