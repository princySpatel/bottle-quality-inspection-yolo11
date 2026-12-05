"""
Turn Repli5 "Defect Generation" exports into a YOLO dataset, split them into
train/test, and build a combined training folder (original bottles + new
defect images) ready to train a 4-class model:

    0 deformed_bottle   (unchanged, from the original dataset)
    1 good_bottle       (unchanged, from the original dataset)
    2 scratch           (new, from Repli5)
    3 stain             (new, from Repli5)

How it works
------------
Each Repli5 batch export (the unzipped folder you downloaded) looks like:
    dataset/rgb_out/<name>.png      the image with the defect pasted in
    dataset/bbox_2d/<name>.txt      "x_center y_center width height" (normalized, NO class id)
    dataset/coco_json/<name>.json   per-image COCO file; its "categories" name tells us scratch/stain

This script reads the category name from coco_json, maps it to a class id
with CLASS_MAP, and writes a proper YOLO label "class x y w h" next to a
copy of the image.

Edit the settings below, then run:
    python prepare_defect_dataset.py
"""
import json
import random
import shutil
from pathlib import Path

# ---- settings: edit these ----
REPLI5_RAW_ROOT = Path("repli5_raw")     
ORIGINAL_DATASET = Path("../dataset")   # the dataset used for the main project
OUT_DIR = Path("dataset_defect")          # standalone scratch/stain-only dataset (train/test)
COMBINED_DIR = Path("dataset_combined")   # original train + new defect train, for the 4-class model

CLASS_MAP = {"scratch": 2, "stain": 3}   # must match data_combined.yaml below
TEST_PER_CLASS = 3                        # held-out test images per defect class
SEED = 0


def load_items(batch_dir):
    """Return a list of (image_path, label_line, class_name) for one Repli5 batch."""
    batch_dir = Path(batch_dir)
    items = []
    for bbox_file in sorted((batch_dir / "dataset" / "bbox_2d").glob("*.txt")):
        stem = bbox_file.stem
        img_file = batch_dir / "dataset" / "rgb_out" / f"{stem}.png"
        json_file = batch_dir / "dataset" / "coco_json" / f"{stem}.json"
        if not img_file.exists() or not json_file.exists():
            print(f"  [skip] missing image or json for {stem}")
            continue

        coco = json.loads(json_file.read_text())
        cat_by_id = {c["id"]: c["name"] for c in coco["categories"]}
        ann = coco["annotations"][0]            # one defect per image, as exported
        cls_name = cat_by_id[ann["category_id"]]
        if cls_name not in CLASS_MAP:
            print(f"  [skip] unknown class '{cls_name}' for {stem}")
            continue

        line = bbox_file.read_text().strip()     # "xc yc w h" (already normalized)
        xc, yc, w, h = line.split()
        yolo_line = f"{CLASS_MAP[cls_name]} {xc} {yc} {w} {h}"
        items.append((img_file, yolo_line, cls_name))
    return items


def write_split(items, images_dir, labels_dir):
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    for img_path, yolo_line, _ in items:
        dst_img = images_dir / (img_path.stem + ".jpg")
        # convert to jpg for consistency with the rest of the pipeline
        import cv2
        frame = cv2.imread(str(img_path))
        cv2.imwrite(str(dst_img), frame)
        (labels_dir / (img_path.stem + ".txt")).write_text(yolo_line + "\n")


def copy_tree(src_images, src_labels, dst_images, dst_labels):
    dst_images.mkdir(parents=True, exist_ok=True)
    dst_labels.mkdir(parents=True, exist_ok=True)
    n = 0
    for img in Path(src_images).glob("*"):
        if img.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        shutil.copy2(img, dst_images / img.name)
        lbl = Path(src_labels) / (img.stem + ".txt")
        if lbl.exists():
            shutil.copy2(lbl, dst_labels / lbl.name)
        n += 1
    return n


def find_batches(root):
    """Auto-discover every Repli5 export folder under `root`, however it was unzipped.

    A batch folder is recognised by containing a 'dataset/bbox_2d' subfolder
    somewhere underneath it, so this works whether you unzipped flat, nested,
    or renamed the top folder.
    """
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(
            f"'{root}' does not exist. Create it and put your unzipped Repli5 "
            f"batch folders inside it (any nesting is fine)."
        )
    batches = sorted({p.parent.parent for p in root.rglob("bbox_2d") if p.is_dir()})
    return batches


def main():
    random.seed(SEED)

    batches = find_batches(REPLI5_RAW_ROOT)
    if not batches:
        print(f"No Repli5 batches found under '{REPLI5_RAW_ROOT}'.")
        print("Checked every subfolder for a 'dataset/bbox_2d' folder and found none.")
        print("Fix: unzip your Repli5 downloads somewhere inside this folder, e.g.")
        print(f"  {REPLI5_RAW_ROOT}/Batch_.../dataset/bbox_2d/...")
        return
    print(f"Found {len(batches)} batch folder(s):")
    for b in batches:
        print(" -", b)

    # 1. load every image from every batch, grouped by class
    by_class = {name: [] for name in CLASS_MAP}
    for batch in batches:
        print(f"\nReading {batch} ...")
        found = load_items(batch)
        print(f"  {len(found)} labelled image(s) read from this batch")
        for item in found:
            by_class[item[2]].append(item)

    for name, items in by_class.items():
        print(f"{name}: {len(items)} images found")

    # 2. split each class into train / test (shuffle so test is not just "the last ones")
    train_items, test_items = [], []
    for name, items in by_class.items():
        items = items[:]
        random.shuffle(items)
        n_test = min(TEST_PER_CLASS, max(0, len(items) - 1))   # always leave at least 1 for train
        test_items += items[:n_test]
        train_items += items[n_test:]
        print(f"{name}: {len(items) - n_test} train / {n_test} test")

    # 3. write the standalone defect dataset (for evaluating scratch/stain detection on its own)
    write_split(train_items, OUT_DIR / "train" / "images", OUT_DIR / "train" / "labels")
    write_split(test_items, OUT_DIR / "test" / "images", OUT_DIR / "test" / "labels")
    print(f"\nWrote {len(train_items)} train / {len(test_items)} test images to {OUT_DIR}/")

    # 4. build the combined training folder: original train (classes 0,1) + new defect train (classes 2,3)
    n_orig = copy_tree(
        ORIGINAL_DATASET / "train" / "images", ORIGINAL_DATASET / "train" / "labels",
        COMBINED_DIR / "train" / "images", COMBINED_DIR / "train" / "labels",
    )
    n_new = copy_tree(
        OUT_DIR / "train" / "images", OUT_DIR / "train" / "labels",
        COMBINED_DIR / "train" / "images", COMBINED_DIR / "train" / "labels",
    )
    print(f"Combined training set: {n_orig} original + {n_new} new defect images "
          f"-> {COMBINED_DIR}/train/")

    # 5. valid set: reuse the original validation images as-is (classes 0,1 only,
    #    since we have no held-out validation images for scratch/stain)
    copy_tree(
        ORIGINAL_DATASET / "valid" / "images", ORIGINAL_DATASET / "valid" / "labels",
        COMBINED_DIR / "valid" / "images", COMBINED_DIR / "valid" / "labels",
    )

    # 6. data_combined.yaml for training the 4-class model
    yaml_text = f"""path: {COMBINED_DIR.resolve().as_posix()}
train: train/images
val: valid/images

nc: 4
names: ['deformed_bottle', 'good_bottle', 'scratch', 'stain']
"""
    (COMBINED_DIR / "data_combined.yaml").write_text(yaml_text)
    print(f"\nWrote {COMBINED_DIR}/data_combined.yaml")
    print("\nDone. Next: train on data_combined.yaml, then evaluate on "
          f"{OUT_DIR}/test (scratch/stain) and the original dataset/test (bottles).")


if __name__ == "__main__":
    main()
