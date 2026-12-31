import json
from ultralytics import YOLO
from common import *
def main():
    props = json.load(open(PROPS))
    model = YOLO("yolo11x.pt")
    gt = {}
    for k in [k for k, p in props.items() if p["split"] == "test"]:
        r = model.predict(props[k]["image"], imgsz=1280, conf=0.4, iou=0.6, classes=[2, 3, 5, 7],
                          augment=True, verbose=False)[0]
        gt[k] = [[float(v) for v in b] for b in r.boxes.xyxy.tolist()]
    json.dump(gt, open(GT_JSON, "w"))
    print("pseudo-GT frames:", len(gt), "| avg boxes/frame:", sum(map(len, gt.values())) / max(len(gt), 1))
if __name__ == "__main__":
    main()
