from pathlib import Path
from PIL import Image
from collections import Counter
import shutil
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("split", default="val", choices=["train", "val"])
args = parser.parse_args()

SPLIT = args.split
RAW = Path("data/raw") / f"VisDrone2019-DET-{SPLIT}"

OUT = Path("data/yolo/VisDrone")
NAMES = ["pedestrian", "people", "bicycle", "car", "van",
         "truck", "tricycle", "awning-tricycle", "bus", "motor"]


def convert_box(x,y,w,h,img_w,img_h):

    cx = (x + w / 2.0) / img_w
    cy = (y + h / 2.0) / img_h

    bw = w / img_w
    bh = h / img_h

    return cx,cy,bw,bh

cx, cy, bw, bh = convert_box(871, 572, 54, 92, 1920, 1080)

def convert_file(ann_path, img_w, img_h, stats):
    lines = []
    for row in ann_path.read_text().splitlines():
        if not row.strip():
            continue
        parts = row.strip().split(",")
        x, y, w, h, score, category = (int(p) for p in parts[:6])

        if score == 0:
            stats['skipped'] += 1
            continue
        
        if not 1 <= category <= 10:
            stats['skipped'] += 1
            continue

        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(img_w, x + w), min(img_h, y + h)
        if (x1, y1, x2, y2) != (x, y, x + w, y + h):
            stats["cutted the line"] += 1
        if x2 <= x1 or y2 <= y1:
            stats["skiped the empty box"] += 1
            continue

        cx, cy, bw, bh = convert_box(x1, y1, x2 - x1, y2 - y1, img_w, img_h)
        cls = category - 1  # 1-10 -> 0-9
        lines.append(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return lines

def main():
    img_dir = RAW / "images"
    ann_dir = RAW / "annotations"
    out_img = OUT / "images" / SPLIT
    out_lbl = OUT / "labels" / SPLIT
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)

    stats = Counter()
    class_counts = Counter()

    for img_path in sorted(img_dir.glob("*.jpg")):
        ann_path = ann_dir / (img_path.stem + ".txt")

        if not ann_path.exists():
            stats['no annotation'] += 1
            continue
        
        with Image.open(img_path) as im:
            img_w, img_h = im.size

        lines = convert_file(ann_path, img_w, img_h, stats)

        label_text = "\n".join(lines) + ("\n" if lines else "")
        (out_lbl / (img_path.stem + ".txt")).write_text(label_text)
        shutil.copy2(img_path, out_img / img_path.name)

        stats["photo"] += 1
        stats["written box"] += len(lines)

        for line in lines:
            class_counts[int(line.split()[0])] += 1
    
    print("Statistics")
    for key, value in stats.items():
        print(f" {key}: {value}")
    print("The number of category")
    for cls in range(10):
        print(f" {cls} {NAMES[cls]}: {class_counts[cls]}")

if __name__ == "__main__":
    main()
    







