# Step 1 notes: VisDrone data preparation (in progress)

Dates: 3-6 Dec 2026 (I started early, the plan date for Step 1 was 15 Dec).

**Goal of Step 1 (from the plan):** a reproducible training script and an mAP table, plus error analysis on the worst classes.

**Done so far:** license check, data download, annotation study, VisDrone -> YOLO conversion script, visual check of the labels.

**Not done yet:** convert the train split, choose the subset size, write `data.yaml`, train in Colab, measure mAP, error analysis.

---

## 1. Decisions

| Decision | Why |
|---|---|
| Use VisDrone-DET (Task 1, object detection in images), not MOT (Task 4) | My project detects objects in single frames. MOT is for tracking in videos and its train set is 7.53 GB |
| Start with the `val` split | It is small (70 MB), so I can test the whole pipeline fast. It is also needed later for evaluation |
| Keep raw and converted data under `data/` (ignored by git) | Only scripts go to git. I never publish the data or the converted labels |
| Keep `raw/` and `yolo/` separate | If the script has a bug, I delete `yolo/` and run again. The original is never touched |
| Read the image size from every image | Image sizes differ (1920x1080 and 1360x765 both appear). A hard-coded size would shift all boxes |
| Stay with YOLOv8n | It matches Step 0 and the plan. The Ultralytics docs now use a newer model in examples, but changing the model now would make my Step 0 check useless |

---

## 2. License (still to be confirmed)

- The official GitHub README (github.com/VisDrone/VisDrone-Dataset) has download links and a citation, but no license text.
- Third-party mirrors (Hugging Face dataset cards) say CC BY-NC-SA 3.0:
  - BY: I must credit the authors.
  - NC: no commercial use.
  - SA: if I share a modified version, I must share it under the same license.
- Some Roboflow copies say CC BY 4.0, but these were uploaded by other people, so I do not trust them.
- The summary I found with the emoji list came from a teaching repo, not from the authors.

**What this means for me:**
- Personal and education use looks fine under these terms.
- I must credit VisDrone (Tianjin University) in the README.
- I do not put the converted labels or image subsets in git (SA).
- I do not publish trained weights until I confirm the license. The status of weights trained on this data is not clear to me.

**To do:** check aiskyeye.com (the site the README links to) and write the exact terms here, with the date.

---

## 3. Data source and download

- The Google Drive links in the README failed with "too many users have viewed or downloaded this file". This is a Google quota limit, not a problem with my tool (`gdown` installed fine, and the browser failed too).
- Fix: Ultralytics keeps copies of the archives in its GitHub release assets. The base URL is stored in the package, so I read it with Python and used `wget`.
- Source note: this is an Ultralytics mirror, not the official VisDrone link. The folder structure matches the original (`VisDrone2019-DET-val/annotations` and `images`), but I did not compare the files byte by byte.
- Downloaded: `VisDrone2019-DET-val.zip`, 81,638,851 bytes (about 78 MB).
- Inside: 548 images and 548 annotation files.

Official split sizes (from the Ultralytics docs):

| Split | Images | Role |
|---|---|---|
| train | 6,471 | The model learns from it (the textbook) |
| val | 548 | Checked during training, picks `best.pt` (practice exam) |
| test-dev | 1,610 | Only at the end, once (final exam) |

Note: Ultralytics picks `best.pt` by the val score, so the val mAP can be a bit optimistic. The final unbiased number should come from test-dev.

---

## 4. The annotation format (what I learned)

Each line in an annotation file is one object, with 8 numbers separated by commas.
Example: `871,572,54,92,1,4,0,0`

| Column | Example | Meaning |
|---|---|---|
| 1 | 871 | x of the left edge (pixels) |
| 2 | 572 | y of the top edge (pixels) |
| 3 | 54 | box width |
| 4 | 92 | box height |
| 5 | 1 | score: 1 = counted, 0 = ignored |
| 6 | 4 | category |
| 7 | 0 | truncation (cut by the image border) |
| 8 | 0 | occlusion (hidden by something) |

Warning: the column names come from the data and from how Ultralytics reads it. I still need to confirm them in the official description.

Important: boxes use the top-left corner, but YOLO needs the box center. This is why the conversion is needed.

Value counts in val (from `cut | sort | uniq -c`):

Column 5 (score):

| Value | Rows |
|---|---|
| 0 | 1,410 |
| 1 | 38,759 |

Column 6 (category), and the class I give it in YOLO:

| Category | YOLO class | Name | Rows |
|---|---|---|---|
| 1 | 0 | pedestrian | 8,844 |
| 2 | 1 | people | 5,125 |
| 3 | 2 | bicycle | 1,287 |
| 4 | 3 | car | 14,064 |
| 5 | 4 | van | 1,975 |
| 6 | 5 | truck | 750 |
| 7 | 6 | tricycle | 1,045 |
| 8 | 7 | awning-tricycle | 532 |
| 9 | 8 | bus | 251 |
| 10 | 9 | motor | 4,886 |
| 0 | dropped | ignored region | 1,378 |
| 11 | dropped | others | 32 |

Rules:
- Drop rows with score 0, and rows whose category is not 1-10.
- YOLO class = category - 1. YOLO wants classes 0-9. Without the shift, `motor` (category 10) would become class 10, which does not exist for a 10-class model.
- I think "people" means people who are not standing (for example sitting), and "pedestrian" means standing or walking. This still needs to be confirmed in the official text.

---

## 5. The math

### 5.1 Image shape

OpenCV gives the shape as `(height, width, channels)`. For a Full HD image: `(1080, 1920, 3)`.
- 1080 rows (y axis), 1920 columns (x axis), 3 colors (B, G, R).
- Total numbers: 1080 x 1920 x 3 = 6,220,800.

Careful with the order:
- `cv2.imread(...).shape` gives `(height, width, 3)`.
- `PIL Image.size` gives `(width, height)`.
- Box coordinates are `(x, y)`: x goes along the width, y goes along the height. So `x` and `w` are divided by the width, and `y` and `h` by the height.

My five preview images were 1360 x 765, so their `cv2` shape is `(765, 1360, 3)`.

### 5.2 VisDrone box -> YOLO box

```
cx = (x + w/2) / W
cy = (y + h/2) / H
bw = w / W
bh = h / H
class = category - 1
```

Worked example. Row `871,572,54,92,1,4,0,0` in a 1920 x 1080 image:

```
cx = (871 + 54/2) / 1920 = 898 / 1920 = 0.467708
cy = (572 + 92/2) / 1080 = 618 / 1080 = 0.572222
bw = 54 / 1920           = 0.028125
bh = 92 / 1080           = 0.085185
class = 4 - 1 = 3  (car)
```

YOLO line: `3 0.467708 0.572222 0.028125 0.085185`

All four numbers are between 0 and 1, so the label does not depend on the image size.

### 5.3 The bug: dividing twice

If I divide `cx` by the width a second time: 0.467708 / 1920 = 0.000244. The box would sit in the top-left corner and no error would appear. This is why the script has `assert` lines that test `convert_box` against numbers I calculated by hand.

### 5.4 The reverse conversion (used in `check_labels.py`)

```
x1 = (cx - bw/2) * W        y1 = (cy - bh/2) * H
x2 = (cx + bw/2) * W        y2 = (cy + bh/2) * H
```

Check with the same example:
- cx x W = 0.467708 x 1920 = 898, half width = 0.028125 / 2 x 1920 = 27, so x1 = 871 and x2 = 925.
- cy x H = 0.572222 x 1080 = 618, half height = 0.085185 / 2 x 1080 = 46, so y1 = 572 and y2 = 664.

`int()` cuts the decimals and the labels are rounded to 6 digits, so I can see 870 instead of 871. A difference of 1 pixel is normal.

### 5.5 Counting checks

- Rows kept + rows dropped: 38,759 + 1,410 = 40,169.
- Sum of all column 6 counts: 1,378 + 8,844 + 5,125 + 1,287 + 14,064 + 1,975 + 750 + 1,045 + 532 + 251 + 4,886 + 32 = 40,169. It matches.
- Rows with score 0: 1,410. Rows with category 0 or 11: 1,378 + 32 = 1,410. My script dropped 1,410 rows in total. If two sets both have 1,410 rows and their union also has 1,410 rows, they are the same rows. So score 0 means category 0 or 11.
- 38,759 boxes also matches the number in the Ultralytics docs.
- Val has about 38,759 / 548 = 70.7 boxes per image. The scenes are crowded.

### 5.6 What resizing does to small objects

A plain resize to 640 x 640 changes each axis by a different factor.
- For a 1920 x 1080 image: x factor = 640 / 1920 = 1/3, y factor = 640 / 1080 = 0.593.
- The 54 x 92 box becomes 54 / 3 = 18 px wide and 92 x 0.593 = 54.5 px tall.
- For a 1360 x 765 image: x factor = 0.471, y factor = 0.837. A pedestrian that is about 10 x 20 px becomes about 5 x 17 px.

Risk: at 640 the smallest objects get very small. I will test larger sizes (for example 960) in Step 1 and Step 2, and compare mAP against latency.

### 5.7 FPS and latency

`FPS = 1000 / latency (ms)` when frames are processed one after another.
- 40 ms per frame -> 25 FPS.
- A camera at 30 FPS gives me 1000 / 30 = 33.3 ms per frame. If processing is slower, the system falls behind.

FPS means frames per second (a speed metric). FPV means First Person View (flying a drone through its camera). They are different things. In this project I measure FPS.

---

## 6. The Python files and what each one does

| File | Used in | Purpose |
|---|---|---|
| `export/check_onnx.py` | Step 0 | Loads `models/best.onnx` with ONNX Runtime, prepares one image, runs the model and prints the output shape `(1, 84, 8400)`. It proves the chain Colab -> WSL2 -> ONNX Runtime works. It does not check that the boxes are correct |
| `data/visdrone_to_yolo.py` | Step 1 | Converts VisDrone annotations to YOLO labels, filters bad rows, copies the images, prints statistics |
| `data/check_labels.py` | Step 1 | Takes 5 random images, draws the converted boxes on them (reverse conversion) and saves them in `preview/`. Counts cannot show if boxes sit in the right place. My eyes can |

Data flow:

```
data/raw/VisDrone2019-DET-val  --visdrone_to_yolo.py-->  data/yolo/VisDrone/{images,labels}/val
data/yolo/VisDrone             --check_labels.py------->  data/yolo/VisDrone/preview/*.jpg
models/best.onnx               --check_onnx.py--------->  prints (1, 84, 8400)
```

How `visdrone_to_yolo.py` is built (three nested levels):

| Function | Runs | Job |
|---|---|---|
| `main()` | once per image (548 times) | Reads the image size, calls `convert_file`, writes the label file, copies the image, prints statistics |
| `convert_file()` | once per line in an annotation file | Drops rows (score 0, category not 1-10), clips boxes to the image, calls `convert_box` |
| `convert_box()` | once per box | The math from 5.2. It is tested with `assert` against numbers I calculated by hand |

Small one-line Python commands (`python -c "..."`) are not files. I used them to read the Ultralytics URL and to print an image shape.

---

## 7. Problems and bugs

Two kinds of problems. The silent ones are the dangerous ones.

**Loud (an error message appears):**

| Problem | Cause | Fix |
|---|---|---|
| `ImportError: cannot import name 'IMAGE'` | Python is case sensitive. The name is `Image` | `from PIL import Image` |
| `NameError: NAMES` / `names[cls]` | `NAMES` was not defined. VS Code had added `from tkinter.font import names` by itself | Delete that import, define `NAMES = [...]` |
| `convert_file` got 4 arguments but takes 3 | I forgot the `stats` parameter | `def convert_file(ann_path, img_w, img_h, stats):` |
| `FileNotFoundError` for a label file in `check_labels.py` | Labels were not where the script looked | Re-ran the conversion with the correct folder name `labels` |

**Silent (no error, wrong result):**

| Problem | Effect | Fix |
|---|---|---|
| `RAW = data/row/...-train` (typo `row`, wrong split `train`) | 0 images processed, no error | `Path("data/raw") / f"VisDrone2019-DET-{SPLIT}"` |
| `cx /= img_w` after `cx` was already divided | Boxes collapse near the top-left corner | Remove the two extra lines |
| `"lables"` instead of `"labels"` | Labels are in a folder that Ultralytics will not read | Fix the name, `rm -r data/yolo`, run again |
| `assert` lines deleted | Nothing catches the double division | Put the asserts back |

Lessons:
1. One bug hides another. The wrong `RAW` path meant `convert_file` never ran, so I never saw the missing `stats` argument.
2. The same silent-error pattern as in Step 0 (BGR vs RGB, `/255`): the output looks fine but is wrong. Counts are not enough. I need a test with a known answer and a visual check.
3. Before running a script, check every typed path and folder name with `ls`.

---

## 8. Results so far

Output of `visdrone_to_yolo.py` on val:

```
skipped: 1410
photo: 548
written box: 38759
```

Boxes per class match the table in section 4 (for example `car`: 14,064, `pedestrian`: 8,844, `motor`: 4,886).
No box needed clipping at the image border, and no empty box appeared in val. This may be different in train.

Visual check (5 random val images, seed 0):
- Boxes sit on cars, vans, trucks, pedestrians and motorcycle riders.
- No systematic shift. Errors like x/y mix-up, center vs corner, width/height swap or double division would be easy to see, and none appeared.
- I cannot judge a difference of 1-2 pixels at this size.
- A few very small objects and partly visible cars have no box. VisDrone marks some regions as ignored, so this is probably a property of the data, not a bug.
- The far end of some roads has dozens of objects only 5-10 px in size. This is the small-object problem I need to measure.

---

## 9. Commands I used (with the meaning)

**Moving around and setup**

```bash
cd ~/uav-detection                 # go to the project root (~ = home folder)
source .venv/bin/activate          # turn on the Python environment, prompt shows (.venv)
mkdir -p notes data/raw            # make folders, -p = no error if they exist
code notes/step1.md                # open (or create) a file in VS Code
ls -lh                             # list files with sizes, -l = one per line, -h = readable sizes
ls DIR | wc -l                     # count files: ls lists, wc -l counts lines
```

**Downloading and unpacking**

```bash
pip install gdown                  # tool for Google Drive downloads (failed because of the Google quota)
gdown <file-id>                    # download a Google Drive file by its id
python -c "from ultralytics.utils import ASSETS_URL; print(ASSETS_URL)"   # run one line of Python
BASE=$(python -c "...")            # $( ) saves the output of a command into a variable
echo "$BASE"                       # print the variable
wget "$BASE/VisDrone2019-DET-val.zip"   # download a file from a URL
sudo apt install -y unzip          # install a program (-y = answer yes to questions)
unzip -l FILE.zip | head -20       # list what is inside a zip without opening it, show the first 20 lines
unzip -q FILE.zip                  # unpack, -q = quiet
```

**Looking inside the annotation files**

```bash
head -5 FILE.txt                                           # first 5 lines
cut -d, -f5 DIR/*.txt | sort | uniq -c                     # take column 5 (split by comma), sort, count each value
cut -d, -f6 DIR/*.txt | sort | uniq -c                     # same for column 6
cut -d, -f5,6 DIR/*.txt | sort | uniq -c                   # optional: columns 5 and 6 together (not run yet)
```

Note: `cut` counts columns from 1, Python counts from 0. Column 6 in `cut` is `row[5]` in Python.

**Running the scripts and checking**

```bash
python data/visdrone_to_yolo.py     # convert val to YOLO format
python data/check_labels.py         # draw boxes on 5 random images
rm -r data/yolo                     # delete the generated output (the raw data stays)
grep -n "lables" data/visdrone_to_yolo.py   # find a word in a file, show line numbers
ls data/yolo/VisDrone               # check folder names
explorer.exe .                      # open the current WSL folder in Windows Explorer
python -c "import cv2; print(cv2.imread('PATH').shape)"   # print an image shape
```

**Git**

```bash
git status                          # what changed; data/raw and data/yolo must not appear
git add FILES                       # choose files for the next commit
git commit -m "message"             # save a snapshot
git push                            # send to GitHub
```

**Shell things to remember**
- `|` (pipe) sends the output of one command into the next.
- `*.txt` means every file ending with .txt.
- `$( )` captures a command's output.
- Use single quotes when text contains `!`, because bash treats `!` in double quotes as history expansion.
- Always run scripts from the project root, because the paths are relative.

---

## 10. What I still do not understand

(Fill in with my own words. Do not leave the last line empty.)

- Math:
- Code:
- Tools:

---

## 11. Open items and next steps

1. Confirm the license on aiskyeye.com and write the exact terms in section 2.
2. Confirm the annotation columns and the meaning of "people" in the official description.
3. Make `visdrone_to_yolo.py` take the split from the command line (`python data/visdrone_to_yolo.py train`).
4. Download the train split, convert it, check it with `check_labels.py`.
5. Choose the subset size and write down why. This depends on the hours I can work each week (still to calculate).
6. Write `data.yaml` (data path and the 10 class names).
7. Colab notebook: clone the repo, get the data, convert, train YOLOv8n at `imgsz=640`, save checkpoints to Drive, write down the hyperparameters and the seed.
8. Measure mAP@0.5 and mAP@0.5:0.95 (choose which one goes in the CV), AP per class.
9. Error analysis: the 2-3 worst classes, 20-30 failure images, group the reasons (small objects, occlusion, similar classes).
10. Compare 640 with a larger image size, because of the small-object problem.
11. Do not publish weights until the license is clear.

---

## 12. Step 1 decision log (so far)

- **Decided:** use VisDrone-DET only; start with val; keep data out of git; read the image size per image; stay with YOLOv8n.
- **Measured:** conversion counts (548 images, 38,759 boxes, 1,410 dropped rows) all match my hand calculations and the Ultralytics docs.
- **Checked visually:** 5 val images, no systematic box shift.
- **Changed:** my first conversion script had 6 bugs (4 silent). I found them by comparing counts and by an `assert` test, not by luck.
- **Next:** the train split, the subset size, `data.yaml`, the Colab run.