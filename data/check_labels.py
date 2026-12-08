from pathlib import Path
import random
import cv2
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("split", default="val", choices=["train", "val"])
args = parser.parse_args()


ROOT = Path("data/yolo/VisDrone")
SPLIT = args.split
OUT = ROOT / "preview" / SPLIT
OUT.mkdir(parents=True, exist_ok=True)

NAMES = ["pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle", "awning-tricycle", "bus", "motor"]

images = sorted((ROOT / "images" / SPLIT).glob("*.jpg"))
random.seed(0)
chosen = random.sample(images, 5)

for img_path in chosen:
    img = cv2.imread(str(img_path))
    h_img, w_img = img.shape[:2]

    lbl_path = ROOT / "labels" / SPLIT / (img_path.stem + ".txt")

    for line in lbl_path.read_text().splitlines():
        cls , cx, cy, bw, bh = line.split()
        cls = int(cls)
        cx, cy, bw, bh = float(cx), float(cy), float(bw), float(bh)

        x1 = int((cx-bw / 2) * w_img)
        y1 = int((cy-bh / 2) * h_img)
        x2 = int((cx+bw / 2) * w_img)
        y2 = int((cy+bh / 2) * h_img)

        cv2.rectangle(img, (x1,y1), (x2,y2), (0,255,0), 2)
        cv2.putText(img, NAMES[cls], (x1, max(y1-4, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,255), 1)

    cv2.imwrite(str(OUT / img_path.name), img)
    print(f"Saved {OUT / img_path.name}")