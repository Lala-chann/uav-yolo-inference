# Step 0 notes: environment smoke test

Date: 1 Dec 2026. Goal: prove the whole chain works once, end to end, before investing in Step 1.

**Chain tested:** Colab training -> `best.pt` -> WSL2 -> ONNX export -> ONNX Runtime inference.

**Result:** the chain works. `check_onnx.py` printed `(1, 84, 8400)`.

---

## 1. Environment (what I have)

| Item | Value |
|---|---|
| OS | Windows 11 + WSL2 (Ubuntu, codename `resolute`) |
| Python (in WSL2 venv) | 3.14.4 |
| onnxruntime | 1.32.0 |
| openvino | 2026.4.1 |
| ultralytics / torch | fill in: `pip list \| grep -E "ultralytics\|torch"` |
| Hardware | Intel Core 7 240H, 16 GB RAM, no NVIDIA GPU |
| Training | Google Colab (GPU), never on this laptop |

Firstly I checked WSL version on my laptop: `wsl -l -v` in PowerShell. The result was `VERSION` with `2`.

---

## 2. What I did, in order

1. Created the project folder in WSL2 and ran `git init`.
2. Installed venv support: `sudo apt install -y python3-venv python3-pip`.
3. Created and activated the venv: `python3 -m venv .venv`, `source .venv/bin/activate`. Prompt shows `(.venv)`.
4. Installed packages: `pip install onnxruntime openvino numpy opencv-python`, then `pip freeze > requirements.txt`.
5. Verified: `python -c "import onnxruntime, openvino; ..."` printed versions without errors.
6. Created the repo structure and `.gitignore`, made the first commit, created the GitHub repo, pushed.
7. In Colab: `pip install ultralytics`, trained `yolov8n.pt` on `coco8` for 1 epoch (`imgsz=640`).
8. Downloaded `runs/detect/train/weights/best.pt` (NOT `yolov8n.pt`, that is only the starting model). Put it in `models/`.
9. Installed `ultralytics` and `onnx` in the WSL2 venv. Worked on Python 3.14.
10. Exported from the project root: `yolo export model=models/best.pt format=onnx`. Output: `models/best.onnx` (13 MB; `best.pt` is 6.3 MB).
11. Wrote `export/check_onnx.py`, ran it from the project root, got `(1, 84, 8400)`.

---

## 3. Repo structure and why each part exists

- `data/`: scripts that download and convert the dataset (VisDrone to YOLO format). The data itself is never committed.
- `training/`: Colab notebooks and training configs.
- `export/`: ONNX conversion and quantization scripts, plus `check_onnx.py`.
- `inference_cpp/`: C++ inference module (CMake). Step 3.
- `sim/`: PX4/ArduPilot SITL and the simple controller. Step 4.
- `benchmarks/`: latency, FPS, mAP result tables.
- `models/`: `.pt` and `.onnx` files. Ignored by git.
- `notes/`: step notes like this one.
- `README.md`: problem, method, results, limitations, how to run.
- `requirements.txt`: pinned package versions for reproducibility.


---

## 4. What `check_onnx.py` does, and why (the part to remember)

```
InferenceSession -> read image -> resize -> BGR->RGB -> float32 -> /255 -> transpose -> expand_dims -> run -> print shape
```

- **`ort.InferenceSession(...)`**: an `.onnx` file is only a description (graph + weights). The session loads it, optimizes the graph, picks the backend (CPU), and gives me a callable object. Create it once, call `run` many times. In benchmarks, session creation must NOT be counted in latency. (C++ equivalent: `Ort::Session`.)
- **Resize to 640x640**: the model was trained with `imgsz=640` and the size is fixed in the exported graph. The network downsamples by strides 8, 16, 32, so the input must be divisible by 32. The number 8400 comes from this: 80x80 + 40x40 + 20x20 = 6400 + 1600 + 400.
- **BGR -> RGB**: OpenCV reads channels as B,G,R. The model was trained on R,G,B. The model does not know channel order, it just applies filters. A mix-up gives no error, only silently worse accuracy.
- **Divide by 255**: the model was trained on pixel values in 0-1. Feeding 0-255 gives meaningless output (again, no error).
- **`transpose(2,0,1)`**: OpenCV gives `(H, W, 3)` (pixel by pixel). The model expects `(C, H, W)` (channel by channel). Convention inherited from PyTorch.
- **`expand_dims(axis=0)`**: adds the batch dimension. The model always expects `(N, C, H, W)`, here N = 1.

### What the output `(1, 84, 8400)` means

- `1` = batch size
- `84` = 4 box values (`cx, cy, w, h`, in 640x640 pixel space) + 80 class scores (COCO). YOLOv8 has no separate objectness score.
- `8400` = number of candidate predictions

This is NOT a list of detections yet.
