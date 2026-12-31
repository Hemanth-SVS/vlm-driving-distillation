"""Step 3: feature-based distillation. 4-bit Qwen2-VL-2B student + LoRA.
Loss = CE(teacher text) + LAMBDA * MSE(proj(student hidden), teacher hidden) at 3 depths."""
import csv, os, random, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
import json
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from common import *

STUDENT = "Qwen/Qwen2-VL-2B-Instruct"
EPOCHS, ACCUM, LR, S_DIM = 3, 8, 2e-4, 1536
LAMBDA = float(os.environ.get("LAMBDA", 1.0))      # 0 => CE-only ablation
OUT = os.environ.get("OUT", "submission/adapter")
TAG = os.path.basename(OUT)
random.seed(0); torch.manual_seed(0)


def main():
    os.makedirs(OUT, exist_ok=True)
    proc = AutoProcessor.from_pretrained(STUDENT, min_pixels=MIN_PIX, max_pixels=MAX_PIX)
    base = Qwen2VLForConditionalGeneration.from_pretrained(
        STUDENT, device_map={"": 0}, torch_dtype=torch.float16,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                               bnb_4bit_compute_dtype=torch.float16))
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True)
    model = get_peft_model(base, LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.config.use_cache = False
    model.print_trainable_parameters()

    items = [o for o in torch.load(TEACHER_PT, weights_only=False) if o["split"] == "train"]
    props = json.load(open(PROPS))
    t_dim = items[0]["feat"].shape[-1]
    projs = nn.ModuleList([nn.Linear(S_DIM, t_dim) for _ in range(3)]).cuda().float()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": params, "lr": LR}, {"params": projs.parameters(), "lr": 1e-3}])
    scaler = torch.cuda.amp.GradScaler()
    log = csv.writer(open(f"{WORK}/train_log_{TAG}.csv", "w"))
    log.writerow(["epoch", "step", "ce", "mse", "total"])

    step = 0
    for ep in range(EPOCHS):
        random.shuffle(items)
        for n, it in enumerate(items):
            p = props[it["key"]]
            img = Image.open(p["image"].replace("\\", "/")).convert("RGB")
            text = chat_text(proc, build_prompt(it["task"], p["objects"]))
            plen = proc(text=[text], images=[img], return_tensors="pt").input_ids.shape[1]
            inp = proc(text=[text + it["answer"] + "<|im_end|>"], images=[img], return_tensors="pt").to("cuda")
            labels = inp.input_ids.clone(); labels[:, :plen] = -100
            with torch.autocast("cuda", dtype=torch.float16):
                out = model(**inp, labels=labels, output_hidden_states=True)
            s = pooled_feats(out.hidden_states, plen)                       # [3, 1536]
            pred = torch.stack([projs[i](s[i]) for i in range(3)])          # [3, t_dim]
            tgt = it["feat"].float().cuda()
            mse = F.mse_loss(F.layer_norm(pred, pred.shape[-1:]), F.layer_norm(tgt, tgt.shape[-1:]))
            loss = out.loss.float() + LAMBDA * mse
            scaler.scale(loss / ACCUM).backward()
            if (n + 1) % ACCUM == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
                step += 1
                log.writerow([ep, step, f"{out.loss.item():.4f}", f"{mse.item():.4f}", f"{loss.item():.4f}"])
                print(f"ep {ep} step {step} ce {out.loss.item():.3f} mse {mse.item():.3f}")

    model.save_pretrained(OUT)                            # LoRA only, ~35-40 MB (<100 MB limit)
    torch.save(projs.state_dict(), f"{WORK}/projectors_{TAG}.pt")  # training-only, not needed at inference
    print("adapter size MB:", sum(os.path.getsize(f"{OUT}/{f}")
                                  for f in os.listdir(OUT)) / 1e6)


if __name__ == "__main__":
    main()
