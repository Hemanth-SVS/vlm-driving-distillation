"""Generate a per-test-sample teacher/student comparison report.

The teacher answer is the evaluation reference for BLEU/ROUGE metrics.
"""
import argparse
import csv
import html
import json
import os
import time

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import sacrebleu
import torch
from PIL import Image
from peft import PeftModel
from rouge_score import rouge_scorer
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2VLForConditionalGeneration

from common import MAX_PIX, MIN_PIX, PROPS, TEACHER_PT, build_prompt, chat_text


def normalise(text):
    return " ".join(text.lower().split())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--student", required=True, help="local Qwen2-VL-2B model directory")
    parser.add_argument("--adapter", default="submission/adapter")
    parser.add_argument("--n", type=int, default=150, help="number of held-out test images to inspect")
    parser.add_argument("--tag", default="student")
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    report_dir = os.path.join(args.out_dir, f"inspection_{args.tag}")
    os.makedirs(report_dir, exist_ok=True)

    props = json.load(open(PROPS, encoding="utf-8"))
    teacher = {
        item["key"]: item["answer"]
        for item in torch.load(TEACHER_PT)
        if item["task"] == "query" and item["split"] == "test"
    }
    keys = [key for key, value in props.items() if value["split"] == "test"][:args.n]
    if not keys:
        raise RuntimeError("No held-out test samples found in proposals.json")

    processor = AutoProcessor.from_pretrained(args.student, min_pixels=MIN_PIX, max_pixels=MAX_PIX)
    base = Qwen2VLForConditionalGeneration.from_pretrained(
        args.student,
        device_map="auto",
        torch_dtype=torch.float16,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        ),
    )
    model = PeftModel.from_pretrained(base, args.adapter).eval()
    rouge = rouge_scorer.RougeScorer(["rougeL"])
    rows = []

    for position, key in enumerate(keys, start=1):
        sample = props[key]
        image = Image.open(sample["image"].replace("\\", "/")).convert("RGB")
        prompt = build_prompt("query", sample["objects"])
        chat = chat_text(processor, prompt)
        inputs = processor(text=[chat], images=[image], return_tensors="pt").to(model.device)
        started = time.perf_counter()
        with torch.no_grad():
            generated = model.generate(**inputs, max_new_tokens=80, do_sample=False)
        student = processor.batch_decode(
            generated[:, inputs.input_ids.shape[1]:], skip_special_tokens=True
        )[0].strip()
        reference = teacher[key]
        bleu = sacrebleu.sentence_bleu(student, [reference]).score / 100
        rouge_l = rouge.score(reference, student)["rougeL"].fmeasure
        rows.append(
            {
                "order": position,
                "key": key,
                "image": sample["image"],
                "student_answer": student,
                "teacher_reference": reference,
                "exact_match": normalise(student) == normalise(reference),
                "sentence_bleu": bleu,
                "rouge_l": rouge_l,
                "proposal_count": len(sample["objects"]),
                "seconds": time.perf_counter() - started,
            }
        )
        print(f"{position}/{len(keys)} {key} | BLEU {bleu:.3f} | {student}")

    csv_path = os.path.join(report_dir, "per_test_outputs.csv")
    jsonl_path = os.path.join(report_dir, "per_test_outputs.jsonl")
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    with open(jsonl_path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "samples": len(rows),
        "average_sentence_bleu": sum(row["sentence_bleu"] for row in rows) / len(rows),
        "average_rouge_l": sum(row["rouge_l"] for row in rows) / len(rows),
        "exact_matches": sum(row["exact_match"] for row in rows),
        "teacher_is_reference": True,
    }
    with open(os.path.join(report_dir, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    cards = []
    for row in rows:
        image_src = html.escape(os.path.relpath(row["image"], report_dir).replace("\\", "/"))
        cards.append(
            "<article><img src=\"%s\" alt=\"Test frame %s\"><h2>%s</h2>"
            "<p><strong>Teacher reference</strong><br>%s</p>"
            "<p><strong>Student answer</strong><br>%s</p>"
            "<p>Sentence BLEU: %.3f | ROUGE-L: %.3f | Exact match: %s | Proposals: %d</p></article>"
            % (
                image_src,
                row["key"],
                html.escape(row["key"]),
                html.escape(row["teacher_reference"]),
                html.escape(row["student_answer"]),
                row["sentence_bleu"],
                row["rouge_l"],
                "yes" if row["exact_match"] else "no",
                row["proposal_count"],
            )
        )
    report = """<!doctype html><html><head><meta charset=\"utf-8\"><title>Student output inspection</title>
<style>body{font-family:system-ui,sans-serif;margin:24px;line-height:1.45;background:#f5f7fb;color:#152033}header,article{background:#fff;border-radius:10px;padding:16px;margin-bottom:16px}article{display:grid;grid-template-columns:minmax(280px,40%%) 1fr;gap:14px}article h2,article p{grid-column:2}article img{grid-row:1 / span 4;width:100%%;height:auto;border-radius:6px}h1{margin-top:0}@media(max-width:700px){article{display:block}article img{margin-bottom:12px}}</style>
</head><body><header><h1>Teacher vs student: held-out test outputs</h1><p>Teacher text is the evaluation reference for BLEU and ROUGE-L metrics.</p><p>Samples: %d | Average sentence BLEU: %.4f | Average ROUGE-L: %.4f | Exact matches: %d</p></header>%s</body></html>""" % (
        summary["samples"], summary["average_sentence_bleu"], summary["average_rouge_l"],
        summary["exact_matches"], "\n".join(cards)
    )
    with open(os.path.join(report_dir, "per_test_report.html"), "w", encoding="utf-8") as handle:
        handle.write(report)

    print("\nSaved:")
    print(csv_path)
    print(jsonl_path)
    print(os.path.join(report_dir, "summary.json"))
    print(os.path.join(report_dir, "per_test_report.html"))


if __name__ == "__main__":
    main()
