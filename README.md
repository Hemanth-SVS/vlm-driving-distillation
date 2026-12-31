# Offline Vision-Language Distillation for Driving Scenes

Intelligent Systems Lab course project, IIT Tirupati, Team 7.

We trained a 4-bit Qwen2-VL-2B student with LoRA to match answers and intermediate features from a 4-bit Qwen2-VL-7B teacher. YOLO11s and ByteTrack generate vehicle proposals for the vision-language prompts. The student runs locally on an RTX 4050 laptop after the weights are downloaded.

## Architecture

```mermaid
flowchart TD
    A[BDD100K driving sequences] --> B[YOLO11s and ByteTrack]
    B --> C[Sampled frames and tracked boxes]
    C --> D[Qwen2-VL-7B teacher]
    D --> E[Cached answers and pooled hidden states]
    C --> F[4-bit Qwen2-VL-2B student]
    E --> G[Answer loss and feature alignment]
    F --> G
    G --> H[LoRA adapter]
    H --> I[Offline student evaluation]
```

## One recorded example

On test frame `77_20`, the query asked which vehicle was closest to the camera and where it was relative to the ego vehicle. All three outputs identified car **#1**. The base student described it as being on the left side of the image. The distilled student repeated the teacher's box coordinates **[558, 250, 694, 361]** and its description of the car as being in the ego lane.

On frame `71_20`, the distilled student and teacher both identified **#9**, but the student said the car was in the left lane while the teacher said it was in the ego lane. These are qualitative examples of agreement and disagreement. The lane descriptions were not independently annotated.

## Results

| Metric | Base student | Distilled student |
| --- | ---: | ---: |
| Spatial query BLEU vs. teacher | 0.2137 | 0.5013 |
| Spatial query ROUGE-L vs. teacher | 0.4249 | 0.6505 |
| Scene description BLEU vs. teacher | 0.1751 | 0.5036 |

The final student has 2.218B parameters, a reported model footprint of 1.495 GB, and a 36.99 MB LoRA adapter. The footprint is the model measurement reported by the evaluator. BLEU and ROUGE-L measure agreement with teacher wording.

The detector achieved **0.2875 mAP@[.5:.95]** and **0.5301 mAP@.5** on 30 human-labeled BDD100K keyframes. On a separate set of 150 sampled frames, it achieved **0.7458 pseudo-mAP@[.5:.95]** against YOLO11x boxes. These scores cover different samples and both measure the detector. The recorded course score of 63.033 uses pseudo-mAP and a nominal 72B FP16 teacher size. The executed teacher was the 7B model.

See [evaluation output](results/results_final_v2.json) and [training curve data](results/train_log_adapter_v2.csv).

## Quick start

This repository includes the source, split mapping, and recorded results. To reproduce the recorded evaluation, use the original course package to supply the LoRA adapter in `submission/adapter/`, the evaluator inputs in `work/` (including the frame folders, proposals, labels, and teacher features), and `yolo11s.pt`. Download the Qwen2-VL-2B base weights locally and install the requirements in a CUDA-capable Python environment before going offline.

```bash
python -m pip install -r requirements.txt
python src/eval.py --student "/path/to/Qwen2-VL-2B-Instruct" --adapter submission/adapter --rerun_yolo --yolo yolo11s.pt --imgsz 1280 --conf 0.10 --eval_scene --tag portfolio_check
```

The next experiment is to validate detection against human annotations for all 150 sampled frames and add a human review of the student's spatial answers.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/` | Data preparation, teacher extraction, training, and evaluation |
| `data/` | Ordered sequence split |
| `results/` | Recorded metrics and training curve |
| `docs/` | [Project guide](docs/PROJECT_GUIDE.md) |
| `.github/workflows/` | Lightweight repository checks |
