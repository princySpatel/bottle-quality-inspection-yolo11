# Bottle Quality Inspection using YOLO11

Detects bottles in a video, classifies each as **good** or **deformed**, tracks every bottle with ByteTrack, and counts each bottle once. Includes a Streamlit web UI and a CSV report.


## Credits

- Idea inspired by [Bottle-Quality-Inspection-YOLOv11](https://github.com/Abdelaziz-elfarjaoui/Bottle-Quality-Inspection-YOLOv11) by Abdelaziz El Fargaoui. This repository is my own re-implementation: I retrained the model, ran my own experiments and wrote my own counting logic.
- Dataset: Roboflow Universe, *Bottle Quality Inspection* (workspace `mr-abdou`), licence CC BY 4.0.
- Ultralytics YOLO11 (includes the ByteTrack implementation), OpenCV, Streamlit.
- Third-party components keep their own licences.

## What is new compared with the reference project

- Trained and compared 14 configurations: augmentation, 7 optimizers, cosine LR, weight decay, layer freezing, batch size and model size.
- Counting uses a **majority vote** of the class over all frames of a track, a **minimum-frames filter**, an **edge filter** (cut-off bottles are not counted) and duplicate-box merging.
- Confidence threshold chosen from the F1 curve.
- Streamlit UI with Start/Stop, progress bar and CSV export.

## Results (mAP50-95)

| Run | Validation | Test |
|---|---|---|
| Baseline (SGD, no augmentation) | 0.716 | 0.760 |
| SGD + full augmentation | 0.828 | 0.857 |
| Adam + augmentation | 0.865 | 0.875 |
| NAdam + augmentation (best) | 0.866 | 0.887 |

Full table: `results_comparison.csv`. Chart: `comparison.png`.

## Project files

| File | Purpose |
|---|---|
| `bottle_inspection.ipynb` | Training, experiments, comparison, inspection |
| `counting.py` | Counter (voting, filters), drawing, dashboard |
| `app.py` | Streamlit interface |
| `config.py` | Image size used by the app |


## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

For a GPU, install the CUDA build of PyTorch from https://pytorch.org/get-started/locally/ first.

1. Download the dataset from Roboflow (YOLOv11 format) and unzip it into `dataset/`.
2. Add a video to `videos/`.
3. Run the notebook to train, or use the included model (below).

## Run the UI

```bash
streamlit run app.py
```

The app lists every `best.pt` it finds under `runs/`. The final model is included at `runs/detect/runs/exp/final/weights/best.pt`.

## Limitations

- Tiny dataset (81 images); the 8-image test set is not conclusive.
- Test images look very similar to the training images, so scores are probably optimistic.
- One training run per setting; optimizers were not individually tuned.
- Tracking can still give one bottle two IDs, which would double count it.

## Screenshot

![Streamlit inspection interface](Screenshot1.png)
![Streamlit inspection interface](Screenshot2.png)

