# Project guide

## Data and training

The BDD100K MOT validation archive contains JPEG sequences. The preparation script encodes them at 5 FPS for the tracker and records the sequence IDs in the split map. The ordered split keeps frames from each sequence on the same side of the train/test boundary.

YOLO11s and ByteTrack produce vehicle IDs and boxes that are included in both VLMs' prompts. The teacher cache stores generated answers and pooled answer-token hidden states at three layer depths. During training, three linear projections map the student hidden states into the teacher feature space. The objective adds feature MSE to cross-entropy on the generated teacher answer. Only the LoRA adapter is needed alongside the student base weights for inference.

## Pipeline entry points

| Script | Inputs | Outputs |
| --- | --- | --- |
| `s0_prepare.py` | Extracted MOT JPEG directory, video output directory, split CSV path | Numbered MP4 files and ordered split CSV |
| `s1_extract.py` | MP4 files and local YOLO11s weights | Sampled frames and tracked proposals |
| `s1b_pseudo_gt.py` | Test frames and YOLO11x weights | Detector-generated reference boxes |
| `s2_teacher.py` | Frames, proposals, and Qwen2-VL-7B weights | Teacher answers and hidden states |
| `s3_train.py` | Training frames, teacher cache, and Qwen2-VL-2B weights | LoRA adapter and training metrics |
| `eval.py` | Local student model, adapter, and evaluation artifacts | Language metrics, detection mAP, and model footprint |
| `inspect_outputs.py` | Local student model, adapter, and evaluation artifacts | Per-frame HTML, CSV, and JSONL |

Run the scripts from the repository root. `WORK` defaults to `work`, `VIDEO_DIR` defaults to `data/videos`, and `OUT` defaults to `submission/adapter`. Set `LAMBDA=0` for an answer-only training run.

## Evaluation boundaries

- The 150-frame language evaluation compares student outputs with cached teacher answers. Establishing correctness requires separate human review.
- The 30 human-labeled detection keyframes and the 150 pseudo-labeled frames are separate evaluations. The detector configuration was tuned on training keyframes.
- The laptop evaluation can rerun YOLO11s on sparse test images. The language prompts use saved ByteTrack proposals from the continuous sequences.
- The composite score uses a nominal 72B teacher footprint. The 7B teacher generated the actual training targets.
- The GitHub workflow checks Python syntax and the recorded evaluation JSON without downloading models. Reproducing the reported metrics requires the original evaluation artifacts and a CUDA environment.
