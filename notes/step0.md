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

Check WSL version: `wsl -l -v` in PowerShell. `VERSION` must be `2`.
(`-l` = list distros, `-v` = verbose: shows state and version. `docker-desktop` is Docker's internal distro, ignore it.)

**Rule:** keep the repo inside WSL2's own filesystem (`/home/mmmam/uav-detection`), NOT under `/mnt/c/...`.
Reason: `/mnt/c` is a slow bridge to Windows. It slows C++ builds and can distort latency measurements.
Open files from Windows via `\\wsl$\Ubuntu\home\mmmam`.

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

`.gitignore` content:

```
.venv/
*.pt
*.onnx
data/*
!data/*.py
!data/.gitkeep
__pycache__/
```

Why `data/*` and not `data/`: ignoring the whole folder would also ignore the scripts inside it.
`*.pt` / `*.onnx` are ignored because they are large binaries (share weights via GitHub Releases if needed).
Git does not track empty folders, so `.gitkeep` files hold them in place.

---

## 4. Problems I hit and how I fixed them

| Problem | Cause | Fix |
|---|---|---|
| `Invalid operation intall` | Typo (`install`) and missing `sudo` on the second command after `&&` | `sudo apt update && sudo apt install -y ...` |
| Git author showed a hostname-based identity | `git config --global user.name/user.email` was never set correctly (name held the email, email was empty) | Set both properly, then `git commit --amend --reset-author --no-edit` before pushing |
| Email typo in commit (`mamd` instead of `mmad`) | Typed it wrong | Compare against GitHub -> Settings -> Emails. A wrong email means commits do not link to my profile |
| `-bash: !data/: event not found` | `!` triggers bash history expansion, even inside double quotes | Use single quotes or a heredoc with `'EOF'` |
| `git push`: "Password authentication is not supported" | GitHub rejects account passwords for Git. Needs a token or GitHub CLI. Also I once typed the token into the Username field | Fixed the authentication (record which method: ______). Never paste a token into chat, README, or code |
| `NO_SUCHFILE models/best.onnx` | Ran the script from inside `export/`, so the relative path pointed to `export/models/` | Always run from the project root: `cd ~/uav-detection && python export/check_onnx.py`. Better: build paths from `Path(__file__).resolve().parent.parent` |
| VS Code yellow squiggles under imports | VS Code used the global Python, not `.venv` | Ctrl+Shift+P -> Python: Select Interpreter -> `.venv`. Cosmetic only, the terminal with `(.venv)` was fine |
| Typo in a path: `model/` vs `models/` | Missing `s` | Check `ls` before blaming the code |

---

## 5. What `check_onnx.py` does, and why (the part to remember)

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

This is NOT a list of detections yet. Most candidates are junk and many are duplicates of the same object. Turning them into detections needs a score threshold and NMS (Step 2).

With VisDrone (10 classes) the shape will become `(1, 14, N)`. Never hard-code `84`.

---

## 6. Where the math is

- **My code:** elementary operations only. Bilinear interpolation (resize), linear scaling `y = x/255`, index permutation (transpose).
- **Inside the model:** convolution (a filter sliding over the image doing multiply-and-add, a special case of matrix multiplication), SiLU activation (the non-linearity), detection head over three scales.
- **After the model (Step 2):** sigmoid (raw score to 0-1), IoU (intersection area / union area), NMS.
- **Quantization (Step 3):** linear mapping FP32 -> INT8, `q = round(x/s) + z`.
- **Calculus (derivatives, gradients)** was used only during training (backpropagation, gradient descent). Inference is just a forward pass with frozen weights, so it is linear algebra, not calculus.

---

## 7. What this step proves and what it does NOT prove

**Proves:**
- Colab training works, the weights transfer to WSL2, and ONNX export works.
- ONNX Runtime loads the model and accepts my preprocessing format.
- OpenVINO imports without errors.
- The repo is on GitHub.

**Does NOT prove (important):**
- That the boxes are correct. The output shape would be `(1, 84, 8400)` even if preprocessing were wrong (e.g. no `/255`). Only the values would be garbage.
- Anything about accuracy. The model was trained on `coco8` for 1 epoch, so it is effectively the pretrained COCO model.
- OpenVINO inference itself (only the import was tested).

**Sanity test for Step 2:** on `bus.jpg`, after threshold + NMS, the model should find the bus and several people. If it does not, preprocessing is wrong.

---

## 8. Open risks and decisions for the next steps

1. **Resize vs letterbox.** I used a plain `cv2.resize` (stretches the image). Ultralytics uses letterbox (keeps aspect ratio, pads with gray). It does not matter for the shape check, but it will change box coordinates and mAP. Python and C++ preprocessing must be identical in Step 3.
2. **`imgsz=640` may be too small for VisDrone.** Objects are tiny (distant people, bikes). Higher resolution (960/1280) may improve mAP but costs latency. Measure it in Step 1 and Step 2; this is exactly the accuracy-vs-latency trade-off the project is about.
3. **VisDrone license.** The attribution (BY) requirement came from a Google search. Verify it on the official dataset page before using the data. Attribute VisDrone (Tianjin University) in the README.
4. **Ultralytics license is AGPL-3.0.** Fine for portfolio/education, restrictive for commercial use. Mention it in README limitations.
5. **Python 3.14 is very new.** It worked so far, but if a package fails later (OpenVINO tools, C++ bindings), a Python 3.12 venv is the fallback.
6. **OpenVINO runs on CPU only in this setup.** No Intel iGPU/NPU acceleration is assumed under WSL2.
7. **Colab can disconnect and wipe files.** Download `best.pt` immediately after training and keep notebooks in the repo.

---

## 9. Quick command cheat sheet

```bash
# every session
cd ~/uav-detection
source .venv/bin/activate          # prompt must show (.venv)

# run scripts from the project root, never from inside export/
python export/check_onnx.py

# export a trained model
yolo export model=models/best.pt format=onnx

# git
git status
git add <files>
git commit -m "message"
git push
git log --format='%an <%ae>'       # check author identity on all commits
```

---

## 10. Step 0 decision log

- **Decided:** repo lives in WSL2's filesystem; models stay out of git; CPU-only benchmarking.
- **Measured:** nothing quantitative yet, only that the chain runs and the output shape is `(1, 84, 8400)`.
- **Changed from the original plan:** added a `check_onnx.py` chain test (the plan only said "train 1 epoch"), and moved the OpenVINO import check into Step 0.
- **Next:** Step 1. Verify the VisDrone license, prepare a subset, convert to YOLO format, fine-tune, measure mAP, and analyse errors on the worst classes. Keep a 1-2 week buffer for exams.
