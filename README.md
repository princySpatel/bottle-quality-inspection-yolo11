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

## Extension: Testing Synthetic Defect Generation (Repli5)

After posting this project, I was contacted by Elliot Sparrow from [Repli5](https://www.repli5.com/), 
a platform that generates synthetic defects (scratches, stains, etc.) on clean product photos 
for training data. He suggested trying it on the bottle images, so I ran a small trial.

I generated 23 synthetic images (11 scratches, 12 stains) from clean bottles in the dataset, 
held out 6 as an unseen test set, and trained a 4-class YOLO11n model (`deformed_bottle`, 
`good_bottle`, `scratch`, `stain`) on top of the existing 57 training images — 74 total.

**Results:**

| Task | mAP50-95 |
|---|---|
| Original good/deformed detection (unchanged) | 0.900 (baseline: 0.887) |
| Scratch detection (new, 3 test images) | 0.000 |
| Stain detection (new, 3 test images) | 0.335 (mAP50) |

No regression on the original task after adding the two new classes. The new classes 
showed limited learning, consistent with the very small number of training examples 
(8-9 per class) — the generated scratches looked convincing right away, and the stains 
improved once the generation prompt was adjusted for softer, diffuse edges instead of 
sharp lines.

See `repli5_experiment/` for the notebook and dataset-preparation script used for this trial.

## Screenshot

![Streamlit inspection interface](Screenshot1.png)
![Streamlit inspection interface](Screenshot2.png)

