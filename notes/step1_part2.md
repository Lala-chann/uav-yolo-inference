# Step 1 notes, part 2

## 1. Converting the train split

I changed `visdrone_to_yolo.py` so that it takes the split from the command line:

```python
parser = argparse.ArgumentParser()
parser.add_argument("split", nargs="?", default="val", choices=["train", "val"])
args = parser.parse_args()

SPLIT = args.split
RAW = Path("data/raw") / f"VisDrone2019-DET-{SPLIT}"
```
- Run: `python data/visdrone_to_yolo.py train` (and `... val`).

I downloaded the train zip with the same `BASE` + `wget` method as before.

Results for train:

| Item | Train | Val (same as before) |
|---|---|---|
| Images | 6,471 | 548 |
| Boxes written | 343,204 | 38,759 |
| Rows skipped | 10,345 | 1,410 |
| Empty box skipped | 1 | 0 |
| Boxes cut at the image border | 0 | 0 |
| Boxes per image (average) | 53.0 | 70.7 |

Total rows in train = 343,204 + 10,345 + 1 = 353,550.

Boxes per class, with the share of all boxes:

| Class | Train boxes | Train share | Val boxes | Val share |
|---|---|---|---|---|
| pedestrian | 79,337 | 23.1% | 8,844 | 22.8% |
| people | 27,059 | 7.9% | 5,125 | 13.2% |
| bicycle | 10,480 | 3.1% | 1,287 | 3.3% |
| car | 144,866 | 42.2% | 14,064 | 36.3% |
| van | 24,956 | 7.3% | 1,975 | 5.1% |
| truck | 12,875 | 3.8% | 750 | 1.9% |
| tricycle | 4,812 | 1.4% | 1,045 | 2.7% |
| awning-tricycle | 3,246 | 0.9% | 532 | 1.4% |
| bus | 5,926 | 1.7% | 251 | 0.6% |
| motor | 29,647 | 8.6% | 4,886 | 12.6% |

What I learned:
- Before starting to train, I recheck some photos. as I guessed, the most well trained object was `car` and the smallest class is `awning-tricycle`
- 

---

## 2. Setting up Colab

Colab is a temporary computer. When the session ends, `/content` is erased. So I run this setup block in every new session:

1. GPU check: `!nvidia-smi`
2. Clone the repo: `!git clone https://github.com/Lala-chann/uav-yolo-inference.git`, then `%cd uav-yolo-inference`
3. `!pip install -q ultralytics`, and read `ASSETS_URL` from `ultralytics.utils`
4. Download and unzip `VisDrone2019-DET-val.zip` and `...-train.zip` with `wget` and `unzip` (the Drive links have a quota problem, but this source works)
5. Run `python data/visdrone_to_yolo.py val` and `... train`
6. Compare the numbers with my laptop. They were identical.
7. Mount Google Drive for the results: `drive.mount('/content/drive')`

Notes:
- The repo name on GitHub is `uav-yolo-inference`. My laptop folder is `uav-detection`. In Colab the folder is `/content/uav-yolo-inference`.
- Do not use `requirements.txt` in Colab. It came from my laptop (Python 3.14) and may not fit Colab's Python.
- GPU in Colab: `Tesla T4, 15,360 MiB memory`. Idle: 0 MiB used. After training, the notebook process still held about 394 MiB. To free the memory, restart the session (but then `/content` is erased, so save results to Drive first).
- The GPU is only for training. All speed measurements for the project must be done on my laptop CPU. The `Speed` line in the Colab log (for example 1.2 ms inference) is GPU time. I must not put it in the results table.

---

## 3. `data.yaml` and the 500-image subset

`training/data.yaml` tells Ultralytics where the data is and what the classes are. It is a plain text file (key: value), not Python code.

```yaml
path: /content/uav-yolo-inference/data/yolo/VisDrone
train: images/train
val: images/val
names:
  0: pedestrian
  1: people
  2: bicycle
  3: car
  4: van
  5: truck
  6: tricycle
  7: awning-tricycle
  8: bus
  9: motor
```

- `path` starts with `/content` because it is the Colab path.
- Ultralytics finds the label of an image by changing `/images/` to `/labels/` and `.jpg` to `.txt` in the path. So the folder names must be exactly `images` and `labels`.
- The order and the number of the class names must match the label numbers.

The 500-image test:
- `training/make_subset.py 500` picks 500 random train images (`seed=0`) and writes their paths in `training/train_subset_500.txt`.
- A small Colab step copies `data.yaml` to `data_subset.yaml` and changes only the `train:` line to point to that list. `val` stays complete (548 images).
- I added these two lines to `.gitignore`, because the paths depend on the computer: `training/train_subset_*.txt` and `training/data_subset.yaml`.
- The purpose was a smoke test: a small, cheap run to check that paths, classes and the GPU work, and to measure how long one epoch takes. It was not for getting a good model.

---

## 4. All training runs

All runs: model `yolov8n.pt` (starting weights trained on COCO), `batch=16`, `seed=0`, Tesla T4, evaluated on the full val split (548 images). The numbers are from `best.pt`, unless I say otherwise.

| Run | Train images | Epochs | Image size | Time | mAP50 | mAP50-95 | Ultralytics |
|---|---|---|---|---|---|---|---|
| Smoke test | 500 | 2 | 640 | 0.011 h | 0.072 | 0.037 | not noted |
| Full, short | 6,471 | 5 | 640 | 0.192 h | 0.232 | 0.127 | not noted |
| Baseline | 6,471 | 30 | 640 | 1.170 h | 0.302 | 0.168 | 8.4.234 |
| Control, 1 epoch | 6,471 | 1 | 640 | 0.037 h | 0.147 | 0.0764 | 8.4.244 |
| Test, 1 epoch | 6,471 | 1 | 960 | 220 s | 0.214 | 0.116 | not noted |

Other details:
- Software for the baseline: Python 3.13.18, torch 2.14.1+cu130, Ultralytics 8.4.234.
- Results of the baseline are on Drive: `/content/drive/MyDrive/uav-yolo-inference-runs/full_30ep/` (with `weights/best.pt` and `weights/last.pt`, about 6.2 MiB each).
- Time per epoch on full train is about 2.2 minutes (about 130 s training and 7-9 s validation).


The training call for the baseline:

```python
from ultralytics import YOLO

model = YOLO("yolov8n.pt")
results = model.train(
    data="training/data.yaml",
    epochs=30,
    imgsz=640,
    batch=16,
    seed=0,
    project="/content/drive/MyDrive/uav-yolo-inference-runs",
    name="full_30ep",
)
```

Why 30 epochs: after 5 epochs the model was still getting better (mAP50 0.148, 0.181, 0.208, 0.219, 0.231). I chose 30 as a time budget (about 1.2 hours), not as a magic number.

### Baseline per-class results (val, `best.pt`)

| Class | Val boxes | P | R | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| all | 38,759 | 0.427 | 0.312 | 0.302 | 0.168 |
| pedestrian | 8,844 | 0.402 | 0.340 | 0.305 | 0.123 |
| people | 5,125 | 0.461 | 0.239 | 0.243 | 0.0805 |
| bicycle | 1,287 | 0.254 | 0.0909 | 0.0773 | 0.030 |
| car | 14,064 | 0.573 | 0.750 | 0.719 | 0.469 |
| van | 1,975 | 0.462 | 0.323 | 0.345 | 0.229 |
| truck | 750 | 0.428 | 0.279 | 0.275 | 0.180 |
| tricycle | 1,045 | 0.427 | 0.203 | 0.219 | 0.112 |
| awning-tricycle | 532 | 0.268 | 0.128 | 0.107 | 0.064 |
| bus | 251 | 0.568 | 0.394 | 0.409 | 0.272 |
| motor | 4,886 | 0.429 | 0.372 | 0.322 | 0.123 |

Model size: the VisDrone model has 3,134,894 parameters and 8.6 GFLOPs (73 layers in the "fused" summary). The Step 0 model (80 COCO classes) had 3,157,200 parameters, 129 layers and 8.9 GFLOPs. The small difference comes from the last layer, which now has 10 classes instead of 80.

---

## 5. How to read the training output

Each epoch has two lines.

Training line: `GPU_mem`, `box_loss`, `cls_loss`, `dfl_loss`, `Instances`, `Size`.
- Loss is the model's error on the training images. Smaller is better. `box_loss` is the error in the box position, `cls_loss` is the error in the class, `dfl_loss` is the error in the box edges.
- `Instances` is the number of objects in the last batch only.
- `405/405` is the number of steps: 6,471 images / 16 per batch = 404.4, rounded up to 405.

Validation line: `P`, `R`, `mAP50`, `mAP50-95`.
- P (precision): of the boxes the model drew, how many were right.
- R (recall): of the real objects, how many the model found.
- mAP50: average precision over classes, where a box counts as right if IoU is at least 0.5.
- mAP50-95: the same, but averaged over stricter IoU limits from 0.5 to 0.95. It is always lower than mAP50.

Files in the run folder:

| File | What it is |
|---|---|
| `weights/best.pt` | best epoch (chosen on val results) |
| `weights/last.pt` | last epoch (used to continue an interrupted run) |
| `args.yaml` | all settings of the run (best record for repeating it) |
| `results.csv` | numbers for every epoch |
| `results.png` | curves of the same numbers |
| `BoxPR_curve.png` | precision-recall curve for each class |
| `BoxP_curve.png`, `BoxR_curve.png`, `BoxF1_curve.png` | precision, recall and F1 against the confidence limit |
| `confusion_matrix.png` and `confusion_matrix_normalized.png` | which classes get mixed up |
| `labels.jpg` | statistics of the training labels (class counts, box sizes) |
| `train_batch*.jpg` | training pictures with labels (many are 4 pictures joined, "mosaic") |
| `val_batch*_labels.jpg` and `val_batch*_pred.jpg` | the same val pictures with real labels, and with model predictions |

### What the curves showed (`results.png`)
- All train and val losses go down. The val loss goes down too, so there is no sign of overfitting.
- The train `box_loss` falls suddenly at epoch 21. The log says "Closing dataloader mosaic" there. I think the training pictures become easier, so the loss falls. The val loss has no such step. (To verify in the docs.)
- mAP50-95 still rises a little between epoch 20 and 30. mAP50 slows down but is not flat. So I cannot say that more epochs will not help.

### What the confusion matrix showed (normalized, columns are the real class)
- Many objects are missed. The `background` row (real objects the model did not find): pedestrian 0.43, people 0.41, bicycle 0.47, motor 0.28, car 0.15.
- `car` takes the wrong answers of other classes: 0.58 of real vans, 0.38 of awning-tricycles, 0.33 of trucks, 0.20 of tricycles are called `car`.
- 0.19 of real `people` are called `pedestrian`, but only 0.04 of real `pedestrian` are called `people`.
- Other mix-ups: bicycle to motor 0.20, tricycle to motor 0.22.
- The matrix uses one fixed confidence limit (I think 0.25, to verify), so the diagonal does not equal the recall in the table. For example, for `car` the diagonal is 0.83 and the table says 0.75.

### What the val batch pictures showed
- On crowded street pictures the model is sure about cars (0.7-0.9) but not about pedestrians, people and motors (often 0.3-0.4).
- Some riders are labeled `motor` in the real labels, and the model says `pedestrian`. This fits the confusion matrix.
- Only 16 pictures were shown, from 3 video sequences, so this is not a full picture.

### Three ideas (not proven yet)
1. Small objects are missed (pedestrian, people, bicycle, motor). Test: larger image size.
2. Similar classes are pulled to `car` because `car` is the biggest class. Test: look at the failures, maybe use class weights later.
3. `pedestrian`, `people` and `motor` are mixed because the difference is small in small images and the labels are not always clear.

---

## 6. Do train and val share video sequences?

Idea: the first 7 characters of an image name (for example `0000001`) may be a video sequence number. If so, train and val could contain frames of the same video.

Commands:

```bash
ls data/yolo/VisDrone/images/train | cut -c1-7 | sort -u > /tmp/train_ids.txt
ls data/yolo/VisDrone/images/val   | cut -c1-7 | sort -u > /tmp/val_ids.txt
wc -l /tmp/train_ids.txt /tmp/val_ids.txt
comm -12 /tmp/train_ids.txt /tmp/val_ids.txt | wc -l
comm -12 /tmp/train_ids.txt /tmp/val_ids.txt > /tmp/shared_ids.txt
ls data/yolo/VisDrone/images/val | cut -c1-7 | grep -c -x -F -f /tmp/shared_ids.txt
```

Results:
- 208 different numbers in train, 76 in val.
- 24 numbers are in both.
- Those 24 numbers cover 28 of the 548 val images (5.1%).

What it means: I assume the number is the video sequence (I did not confirm it in the official description). A small part of val (5.1%) may look like train images, so the val score may be a little too high. I did not change the official split. I will write this as a limitation. The main question of the project (how much accuracy we lose after quantization) is less affected, because both models are tested on the same val images. This is my reasoning, not a proof.

---

## 7. Image size: 640 vs 960

Why test it: the confusion matrix shows many missed small objects. A larger image gives small objects more pixels. The price is more computing.

For 1360 x 765 images, a 10 x 20 pixel person becomes about 5 x 9 pixels at 640 and about 7 x 14 pixels at 960 (my estimate, with the aspect ratio kept).

Candidate count at different sizes (cells at strides 8, 16, 32):
- 640: 80x80 + 40x40 + 20x20 = 6,400 + 1,600 + 400 = 8,400
- 960: 120x120 + 60x60 + 30x30 = 14,400 + 3,600 + 900 = 18,900

First I did the 960 run for 1 epoch. Its mAP was higher than epoch 1 of the 30-epoch run, but this comparison is not fair, because the learning schedule can differ. So I ran a control: 640, 1 epoch, same seed, batch and data.

The control gave 0.147 / 0.0764, almost exactly the same as epoch 1 of the 30-epoch run (0.147 / 0.0763). So the 1-epoch runs can be compared.

| mAP50 per class | 640, 1 epoch | 960, 1 epoch | Change |
|---|---|---|---|
| all | 0.147 | 0.214 | +0.067 |
| pedestrian | 0.168 | 0.267 | +0.099 |
| people | 0.100 | 0.181 | +0.081 |
| bicycle | 0.0114 | 0.038 | +0.027 |
| car | 0.571 | 0.685 | +0.114 |
| van | 0.119 | 0.210 | +0.091 |
| truck | 0.0909 | 0.155 | +0.064 |
| tricycle | 0.0597 | 0.0885 | +0.029 |
| awning-tricycle | 0.0303 | 0.0524 | +0.022 |
| bus | 0.167 | 0.214 | +0.047 |
| motor | 0.151 | 0.250 | +0.099 |

mAP50-95: 0.0764 at 640, 0.116 at 960.

All 10 classes improved. The change in percent is large for small classes (people +81%, motor +66%, pedestrian +59%), but also for van (+76%) and truck (+70%), which are not small. Classes with a low start also change a lot in percent. So this supports the idea but does not prove it.

Warnings:
- One seed and one epoch is weak proof. A 30-epoch run is needed.
- At 960 the validation also uses 960 pictures, so the model gets more pixels at test time too. That is also what would happen in real use.
- The cost: more pixels means more computing. I must measure the CPU time in Step 2.

Plan: run 960 for 30 epochs (about 1.9 hours, my estimate). Not done yet.

---

## 8. Commands used in part 2

```bash
# check the range and the counts of the labels
cat data/yolo/VisDrone/labels/train/*.txt | awk '...' # see section 2
ls data/yolo/VisDrone/images/train | wc -l

# find shared sequence ids (section 7)
cut -c1-7          # keep the first 7 characters of each line
sort -u            # sort and remove repeated lines
comm -12 A B       # lines that are in both files A and B
grep -c -x -F -f FILE   # count the lines that match a list (-c count, -x whole line, -F plain text, -f list from a file)

# subset list
python training/make_subset.py 500

# images
python data/check_labels.py train
explorer.exe .     # open the current WSL folder in Windows Explorer

# git
git pull           # get the newest commits (also used in Colab)
```

In Colab (a `!` runs a shell command, `%cd` changes the working folder):

```
!nvidia-smi
!git clone https://github.com/Lala-chann/uav-yolo-inference.git
%cd uav-yolo-inference
!pip install -q ultralytics
!wget -q "{ASSETS_URL}/VisDrone2019-DET-train.zip"
!unzip -q VisDrone2019-DET-train.zip
!head -3 training/train_subset_500.txt
!wc -l training/train_subset_500.txt
!cat /content/drive/MyDrive/uav-yolo-inference-runs/timing_960_1ep/results.csv
```
---

## 16. My handwritten notes, translated in English

### 5 Dec 2026: My questions before I fully finish Step 1

**1. Why do we use an `.onnx` file? Could we use another file type instead?**

As we know, `.onnx` is a universal standard that is used to move AI models easily between different software and to make them faster. With ONNX Runtime it adapts to different processors (Nvidia Jetson GPU, Intel CPU, ARM). This makes the model use less energy and gives a higher FPS.

Other files besides `.onnx`:
1. `.engine` / `.plan` ⇒ only for Nvidia devices.
2. OpenVINO `.xml` + `.bin` ⇒ for Intel processors.
3. `.pt` / `.torchscript` ⇒ belongs to PyTorch. It is very heavy. It uses a lot of RAM and is a problem for real-time flights.

★ Remember for our project: in Colab we saved the model as a `.pt` file and then converted it to ONNX format (`yolo export model=models/best.pt format=onnx`). After that, inference is done with ONNX Runtime.

Added later: "less energy and higher FPS" does not come by itself. In this project I only measure time (latency and FPS) on my CPU, and I do not measure energy.

**2. What is an Inference Session?**

```python
session = ort.InferenceSession("models/best.onnx")
input_name = session.get_inputs()[0].name
```

In AI, the life of a model has two main stages.
1. Training: the stage where the model is taught by showing it thousands of pictures and saying "this box is a car".
2. Inference (getting results / predictions): showing an already trained model one frame from the drone camera and asking "what do you see in this?" So the process where the model works in real time and finds objects is called inference.

★ In our project, "Real-time object detection" means detecting objects without any delay. "Optimized inference system" means adapting the AI model to our own CPU and running it fast.

**3. Why did we choose 640x640, and not 640x650 or 1920x1080?**

The pictures from drone cameras are 1920x1080 (Full HD) or 4K. But YOLO accepts fixed-size images. Imagine we made the pictures 320x320: then it would run fast with a high FPS [unclear]. If we used 1280x1280, it would be very accurate, but the drone's camera would freeze. 640x640 is the golden middle for both speed and accuracy.

When the model analyzes the picture at 640x640, it divides the picture into cells that are made smaller by 8, 16 and 32 times. This is to catch objects both close (big) and far (small).

1) 640 / 8 = 80 → 80x80 = 6400 cells
2) 640 / 16 = 40 → 40x40 = 1600 cells
3) 640 / 32 = 20 → 20x20 = 400 cells
Together: 8400

Convolutional Neural Networks (CNN), and especially the YOLO architecture, have a rule that comes from their structure. It comes from downsampling / stride = 2. For example:
1 = 640 / 2 = 320x320 (lines and edges are found)
2 = 640 / 4 = 160x160 (simple shapes are found)
3 = 640 / 8 = 80x80 (small objects)
4 = 640 / 16 = 40x40 (medium objects)
5 = 640 / 32 = 20x20 (big objects)

The reason /2 and /4 are not used is that the neural network does not yet fully know what the object is. It only sees color and lines.


**5. Can't we keep the loaded image in BGR format?**

```python
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
```

If we keep the image in BGR and give it to the model, no error will happen, because the colors come as they are. But because the model was trained on RGB, if we show it BGR the accuracy of the result will drop sharply.


**6. What did we change with the transpose function?**

```python
img = np.transpose(img, (2, 0, 1))
```

When OpenCV reads a picture, it stores it with the size (640, 640, 3). But because ONNX is based on PyTorch, it wants first the color (R, G, B), then the height, then the width. (2, 0, 1) swaps the places of the indexes so that the data fits the PyTorch format.

Note: hardware (GPU - CPU) architecture: modern processors, and especially GPUs (NVIDIA CUDA cores), are specially designed to do float32 (FP32) matrix multiplications billions of times per second.
- FP32: standard precision (the most accurate, but heavy for us).
- FP16: half precision (the speed goes up about 2 times, and almost no accuracy is lost).


**7. What is uint8, and why do we plan float32 in Step 0 and int8 in Step 3?**

The computer keeps everything as 0 and 1. If 8 bits are one byte, then 2^8 = 256. Now the meaning of uint8:
- u ⇒ no sign (no minus)
- int ⇒ integer
- 8 ⇒ 8 bits

So it only keeps whole numbers, like 0-255. If a minus sign is needed, int8 (-125 ~ 127) numbers are kept.

Summary:
1) In Step 0 float32 is needed, because the model was trained and calculates with decimal numbers.
2) In Step 3, going to int / uint will give speed and size, but because of rounding there may be a drop.

**8. Why do we use the VisDrone dataset instead of COCO?**

Our project is a UAV (drone) project. So objects must be seen from the sky. COCO is made of pictures taken from the ground at the level of a human eye. Also, Ultralytics YOLOv8 supports the VisDrone dataset directly.

Other datasets for UAV projects:
1) UAV Benchmark ⇒ foggy and windy weather conditions
2) DOTA ⇒ high-quality satellite and aerial pictures, and so on


**9. With which code do we find the size of the picture?**

```python
for img_path in chosen:
    img = cv2.imread(str(img_path))
    h_img, w_img = img.shape[:2]
```

The reason we write `[:2]` is that we throw away the 3rd value, the color channels.

**10. How did the change from VisDrone format to YOLO format happen?**

There is a difference between the original coordinate format of the VisDrone dataset and the coordinate format that the YOLO model needs. In VisDrone's own label files the position of the object is written starting from the top-left corner, but the YOLO model needs the center point. For this reason a mathematical conversion is needed before writing the data for YOLO.

**11. What is quantization?**

A quantization script is used to make AI and machine learning models smaller and to make them run faster. It lowers the precision of the numbers inside an AI model (weights / parameters), so they take less place in memory.

The reason for using it is saving memory. For example, a model that normally needs a 16 GB video card can run on a normal laptop with 6 GB if it uses 4-bit quantization. The computer's processor (CPU or GPU) calculates simple numbers faster.

★ In our project there is no GPU, so we do the whole process on the CPU. But real-time object detection (RTOD) must also run on the CPU. That is why we save memory with the quantization script.

Example: the numbers [-1.0, 0.0, 0.5, 2.0]

1) S = (Xmax - Xmin) / (Qmax - Qmin). S is the scale factor. It shows how much a number will be squeezed.
- Xmax = 2.0, Xmin = -1.0
- Qmax = 255, Qmin = 0 (uint8)
- S = (2.0 - (-1.0)) / (255 - 0) = 3.0 / 255 ≈ 0.01176

2) Z = round(Qmin - Xmin / S). It turns the zero point into a whole real number in the system.
- Qmin = 0, Xmin = -1.0, S = 0.01176
- Z = round(0 - (-1.0) / 0.01176) = round(85.03) = 85

3) Q = round(Xi / S + Z). It turns each original number X into a whole number.
- Xi = [-1.0, 0.0, 0.5, 2.0], S = 0.01176, Z = 85
- -1.0 → round(-1.0 / 0.01176 + 85) = 0
- 0.0 → round(0 / 0.01176 + 85) = 85
- ...

**12. Why is there /content in the path in the data.yaml file?**

`/content` is mainly the working folder of the Google Colab environment. In the Colab terminal or in a notebook the paths start with `/content`. `data.yaml` is for telling the YOLO model where the dataset is and what the names of the classes are. So you can think of it as a map:
1) to find the place of the images
2) to know which classes the labels belong to

✓ It is a configuration file.


**13. What is IoU in mAP?**

IoU, in computer vision, is a mathematical measure of `how correctly the model finds objects`. For a given label, it measures on a scale of 0 to 1 how correct the model's box is [a few words unclear].

IoU = Intersection / Union

Example:
- Area of the real square = 10 cells
- Area of the square drawn by the AI = 10 cells
- Area of the overlap = 6 cells
- Union = (10 + 10) - 6 = 14
- IoU = 6 / 14 ≈ 0.43

What the result says:
- IoU = 0: the squares do not overlap at all.
- IoU = 0.5 (50%): half of it overlaps.
- IoU = 1.0 (100%): a perfect result, as exact as the truth.

So what is the link with mAP? If the square drawn by the AI overlaps the real square by at least 0.5, it accepts it as a correct answer. After that, all correct and wrong answers are collected and the mAP score is calculated.

**14. What are epoch and batch?**

- Batch (16): to avoid loading the computer's memory, the data is processed in small packages of 16.
- Epoch (30): with these small packages, all the pictures are read again and again, exactly 30 times in total. This makes the model learn.