"""Step 2 (run ONCE, on Colab GPU): proxy teacher Qwen2-VL-7B (4-bit) -> answers + pooled hidden states."""
import os, json, torch
from PIL import Image
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
from common import *

TEACHER = "Qwen/Qwen2-VL-7B-Instruct"


def main():
    proc = AutoProcessor.from_pretrained(TEACHER, min_pixels=MIN_PIX, max_pixels=MAX_PIX)
    m = Qwen2VLForConditionalGeneration.from_pretrained(
        TEACHER, device_map="auto", torch_dtype=torch.float16,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                               bnb_4bit_compute_dtype=torch.float16)).eval()
    props = json.load(open(PROPS))
    out = torch.load(TEACHER_PT, weights_only=False) if os.path.exists(TEACHER_PT) else []     # checkpoint support
    done = {(o["key"], o["task"]) for o in out}
    for n, (key, p) in enumerate(list(props.items())[:int(os.environ.get("LIMIT", 10**9))]):
        img = Image.open(p["image"].replace("\\", "/")).convert("RGB")
        for task in ("scene", "query"):
            if (key, task) in done:
                continue
            text = chat_text(proc, build_prompt(task, p["objects"]))
            inp = proc(text=[text], images=[img], return_tensors="pt").to(m.device)
            plen = inp.input_ids.shape[1]
            with torch.no_grad():
                g = m.generate(**inp, max_new_tokens=80, do_sample=False)
                ans = proc.batch_decode(g[:, plen:], skip_special_tokens=True)[0].strip()
                full = proc(text=[text + ans + "<|im_end|>"], images=[img], return_tensors="pt").to(m.device)
                hs = m(**full, output_hidden_states=True).hidden_states
            out.append({"key": key, "task": task, "split": p["split"], "answer": ans,
                        "feat": pooled_feats(hs, plen).cpu().half()})
            if n < 3: print(key, task, "|", ans[:200], "|", tuple(out[-1]["feat"].shape))
        if n % 25 == 0:
            torch.save(out, TEACHER_PT)
            print(n, "frames done")
    torch.save(out, TEACHER_PT)


if __name__ == "__main__":
    main()
