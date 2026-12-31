"""eval.py - fully offline. Prints efficiency, mAP, BLEU/ROUGE drop, and the final score.
Usage: python src/eval.py --student /path/to/Qwen2-VL-2B-Instruct --adapter submission/adapter --rerun_yolo"""
import os
os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["TRANSFORMERS_OFFLINE"] = "1"
import argparse, json, time, torch
from PIL import Image
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
from peft import PeftModel
from torchmetrics.detection import MeanAveragePrecision
import sacrebleu
from rouge_score import rouge_scorer
from common import *

TEACHER_GB = 72.7e9 * 2 / 1e9   # nominal Qwen2.5-VL-72B in fp16 (assumed teacher, per project spec)


def eval_text_task(model, proc, props, keys, refs, task):
    hyps, rfs, lat = [], [], []
    sc = rouge_scorer.RougeScorer(["rougeL"])
    for k in keys:
        img = Image.open(props[k]["image"].replace("\\", "/")).convert("RGB")
        text = chat_text(proc, build_prompt(task, props[k]["objects"]))
        inp = proc(text=[text], images=[img], return_tensors="pt").to(model.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            g = model.generate(**inp, max_new_tokens=80, do_sample=False)
        lat.append(time.perf_counter() - t0)
        hyps.append(proc.batch_decode(g[:, inp.input_ids.shape[1]:], skip_special_tokens=True)[0].strip())
        rfs.append(refs[k])
    bleu = sacrebleu.corpus_bleu(hyps, [rfs]).score / 100
    rouge = sum(sc.score(r_, h)["rougeL"].fmeasure for r_, h in zip(rfs, hyps)) / len(hyps)
    return bleu, rouge, sum(lat) / len(lat), hyps, rfs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True)
    ap.add_argument("--adapter", default="submission/adapter")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--rerun_yolo", action="store_true", help="re-run YOLO on the test images for mAP")
    ap.add_argument("--yolo", default="yolo11s.pt", help="local YOLO weights (needed offline)")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.10)
    ap.add_argument("--real_gt", default=f"{WORK}/real_gt_test.json", help="optional human-labelled BDD100K keyframes")
    ap.add_argument("--real_imgsz", type=int, default=1280)
    ap.add_argument("--real_conf", type=float, default=0.10)
    ap.add_argument("--eval_scene", action="store_true", help="also evaluate scene description BLEU/ROUGE")
    a = ap.parse_args()

    proc = AutoProcessor.from_pretrained(a.student, min_pixels=MIN_PIX, max_pixels=MAX_PIX)
    base = Qwen2VLForConditionalGeneration.from_pretrained(
        a.student, device_map="auto", torch_dtype=torch.float16,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                               bnb_4bit_compute_dtype=torch.float16))
    model = (base if a.adapter == "none" else PeftModel.from_pretrained(base, a.adapter)).eval()

    # ---- 1. model efficiency ----
    n_params = sum(p.numel() * (2 if p.__class__.__name__ == "Params4bit" else 1) for p in model.parameters())
    mem = model.get_memory_footprint()
    print(f"[EFFICIENCY] parameters: {n_params:,} ({n_params/1e9:.3f}B) | footprint: {mem/1e6:.1f} MB ({mem/1e9:.3f} GB)")

    props = json.load(open(PROPS))
    gt = json.load(open(GT_JSON))
    t_items = torch.load(TEACHER_PT, weights_only=False)
    teacher_q = {o["key"]: o["answer"] for o in t_items if o["task"] == "query" and o["split"] == "test"}
    teacher_s = {o["key"]: o["answer"] for o in t_items if o["task"] == "scene" and o["split"] == "test"}
    keys = [k for k, p in props.items() if p["split"] == "test"][:a.n]

    # ---- 2. detection mAP ----
    mAP = MeanAveragePrecision(box_format="xyxy")
    preds, tgts = [], []
    det = None
    if a.rerun_yolo:
        from ultralytics import YOLO
        det = YOLO(a.yolo)
    for k in keys:
        if a.rerun_yolo:
            r_ = det.predict(props[k]["image"].replace("\\", "/"), imgsz=a.imgsz, conf=a.conf,
                             classes=[2, 3, 5, 7], verbose=False)[0]
            o = [{"box": b_, "conf": c_} for b_, c_ in zip(r_.boxes.xyxy.tolist(), r_.boxes.conf.tolist())]
        else:
            o = props[k]["objects"]
        preds.append({"boxes": torch.tensor([x["box"] for x in o], dtype=torch.float32).reshape(-1, 4),
                      "scores": torch.tensor([x["conf"] for x in o]), "labels": torch.zeros(len(o), dtype=torch.long)})
        g = gt.get(k, [])
        tgts.append({"boxes": torch.tensor(g, dtype=torch.float32).reshape(-1, 4), "labels": torch.zeros(len(g), dtype=torch.long)})
    mAP.update(preds, tgts)
    r = mAP.compute()
    map_all, map50 = float(r["map"]), float(r["map_50"])
    print(f"[DETECTION] source: {'YOLO re-run' if a.rerun_yolo else 'saved proposals'} | frames: {len(keys)} | mAP@[.5:.95]: {map_all:.4f} | mAP@.5: {map50:.4f}")

    real_map, real_map50 = None, None
    if a.rerun_yolo and a.real_gt and os.path.exists(a.real_gt):
        r_gt = json.load(open(a.real_gt))
        rm = MeanAveragePrecision(box_format="xyxy")
        r_preds, r_tgts = [], []
        for item in r_gt:
            ip = item["image"].replace("\\", "/")
            if not os.path.exists(ip):
                continue
            r_ = det.predict(ip, imgsz=a.real_imgsz, conf=a.real_conf, classes=[2, 3, 5, 7], verbose=False)[0]
            r_preds.append({"boxes": r_.boxes.xyxy.cpu().float().reshape(-1, 4),
                            "scores": r_.boxes.conf.cpu().float(),
                            "labels": torch.zeros(len(r_.boxes), dtype=torch.long)})
            r_tgts.append({"boxes": torch.tensor(item["boxes"], dtype=torch.float32).reshape(-1, 4),
                           "labels": torch.zeros(len(item["boxes"]), dtype=torch.long)})
        if r_preds:
            rm.update(r_preds, r_tgts)
            rr = rm.compute()
            real_map, real_map50 = float(rr["map"]), float(rr["map_50"])
            print(f"[REAL_GT] source: BDD100K det_val (human) | frames: {len(r_preds)} | mAP@[.5:.95]: {real_map:.4f} | mAP@.5: {real_map50:.4f}")

    # ---- 3. reasoning: student vs teacher ----
    bleu, rouge, avg_lat, hyps, refs = eval_text_task(model, proc, props, keys, teacher_q, "query")
    print(f"[REASONING] Teacher self-score: BLEU 1.000 ROUGE-L 1.000 (reference)")
    print(f"[REASONING] Student vs Teacher: BLEU {bleu:.4f} ROUGE-L {rouge:.4f} | drop: BLEU {1-bleu:.4f} ROUGE-L {1-rouge:.4f}")
    print(f"[SAMPLE] teacher: {refs[0]}\n[SAMPLE] student: {hyps[0]}")

    scene_bleu, scene_rouge = None, None
    if a.eval_scene:
        scene_bleu, scene_rouge, _, _, _ = eval_text_task(model, proc, props, keys, teacher_s, "scene")
        print(f"[SCENE] Student vs Teacher: BLEU {scene_bleu:.4f} ROUGE-L {scene_rouge:.4f} | drop: BLEU {1-scene_bleu:.4f} ROUGE-L {1-scene_rouge:.4f}")

    # ---- 4. final score ----
    stu_gb = mem / 1e9
    ratio = TEACHER_GB / stu_gb
    score = ratio * (0.6 * map_all + 0.4 * bleu)
    os.makedirs("logs", exist_ok=True)
    res_obj = {
        "tag": a.tag, "det_source": "yolo_rerun" if a.rerun_yolo else "saved_proposals",
        "imgsz": a.imgsz if a.rerun_yolo else None, "conf": a.conf if a.rerun_yolo else None,
        "params_B": n_params / 1e9, "memory_GB": stu_gb, "mAP": map_all, "mAP50": map50,
        "real_gt_mAP": real_map, "real_gt_mAP50": real_map50,
        "BLEU": bleu, "ROUGE_L": rouge, "BLEU_drop": 1 - bleu, "ROUGE_drop": 1 - rouge,
        "scene_BLEU": scene_bleu, "scene_ROUGE_L": scene_rouge,
        "sec_per_query": avg_lat, "size_ratio": ratio, "final_score": score,
    }
    json.dump(res_obj, open(f"logs/results_{a.tag}.json", "w"), indent=1)
    print(f"[SCORE] teacher {TEACHER_GB:.1f} GB / student {stu_gb:.3f} GB = {ratio:.1f}x | "
          f"Final = {ratio:.1f} * (0.6*{map_all:.4f} + 0.4*{bleu:.4f}) = {score:.3f}")


if __name__ == "__main__":
    main()
