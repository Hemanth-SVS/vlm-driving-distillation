"""Step 1: YOLO11 + ByteTrack over every video, save sampled frames + tracked proposals (+ test GT)."""
import os, json, cv2, numpy as np
from ultralytics import YOLO
from common import *

VEH = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}   # COCO ids
GT_CATS = set(VEH.values())


def main():
    os.makedirs(f"{WORK}/frames", exist_ok=True)
    model = YOLO("yolo11s.pt")
    props, gt = {}, {}
    for vid in TRAIN_IDS + TEST_IDS:
        split = "train" if vid <= TRAIN_END else "test"
        cap = cv2.VideoCapture(f"{VIDEO_DIR}/{vid}.mp4")
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cands = list(range(0, total, STRIDE))
        pick = {cands[int(k)] for k in np.linspace(len(cands) * 0.1, len(cands) * 0.9, FRAMES_PER_VIDEO)}
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i % STRIDE == 0:   # run tracker on every annotated frame so IDs stay consistent
                r = model.track(frame, persist=True, tracker="bytetrack.yaml",
                                classes=list(VEH), conf=0.25, verbose=False)[0]
                if i in pick:
                    b = r.boxes
                    ids = b.id.int().tolist() if b.id is not None else [-1] * len(b)
                    objs = [{"id": ids[k], "cls": VEH[int(b.cls[k])], "conf": float(b.conf[k]),
                             "box": [int(x) for x in b.xyxy[k].tolist()]} for k in range(len(b))]
                    key = f"{vid}_{i}"
                    path = f"{WORK}/frames/{key}.jpg"
                    cv2.imwrite(path, frame)
                    props[key] = {"vid": vid, "frame": i, "split": split, "image": path, "objects": objs}
            i += 1
        cap.release()
        model.predictor = None   # reset tracker state between videos
        # ground truth for test frames (BDD100K MOT json: list of frames, 5fps)
        lp = f"{LABEL_DIR}/{vid}.json"
        if split == "test" and os.path.exists(lp):
            frames = json.load(open(lp))
            for key, p in props.items():
                if p["vid"] != vid:
                    continue
                idx = min(p["frame"] // STRIDE, len(frames) - 1)
                gt[key] = [[l["box2d"][k] for k in ("x1", "y1", "x2", "y2")]
                           for l in frames[idx].get("labels", [])
                           if l.get("category") in GT_CATS and "box2d" in l]
        print(f"video {vid} done ({len(props)} frames total)")
    json.dump(props, open(PROPS, "w"))
    json.dump(gt, open(GT_JSON, "w"))
    print("train/test frames:", sum(p["split"] == "train" for p in props.values()),
          sum(p["split"] == "test" for p in props.values()))


if __name__ == "__main__":
    main()
