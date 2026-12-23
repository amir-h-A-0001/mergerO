# YOLO26 Dataset Manager

A CustomTkinter desktop app for inspecting YOLO datasets, remapping/merging classes, moving samples, down-sampling, and exporting augmented datasets.

## Folder Setup

Place your YOLO datasets inside a root folder (default: `./datasets`). Each dataset folder should contain a `data.yaml` file and YOLO split folders:

```text
datasets/
+-- dataset_a/
|   +-- data.yaml
|   +-- train/images/  train/labels/
|   +-- val/images/    val/labels/
|   +-- test/images/   test/labels/
+-- dataset_b/
    +-- data.yaml
    +-- train/images/  train/labels/
    +-- val/images/    val/labels/
    +-- test/images/   test/labels/
```

The app recognizes both `dataset/<split>/{images,labels}` and `dataset/{images,labels}/<split>` layouts. Merges (single-sample or batch), down-sample exports, resplits, and augmentations keep a single consistent format based on the current dataset's layout and write matching `data.yaml` paths.

## Install & Run

```bash
pip install -e .
python run_gui.py
# or
python -m yolo_manager.gui
# or, after installing the package
yolo-ds-manager
```

Use `--datasets-root <folder>` with any launch command to open a different dataset library:

```bash
python run_gui.py --datasets-root ./my_datasets
```

## Quick Guide

1. **Pick a datasets folder:** Click **Folder** on the left to choose your datasets directory, or **Refresh** to reload.
2. **Create a dataset:** Click **+ New** and enter `name,class1,class2,...` (for example, `merged_ds,car,person`).
3. **Inspect & clean:** Use the middle panel to view per-split class stats, filter samples (including `-1: no-label` for images without labels), step through bounding-box previews, rename/remap classes, resplit ratios, or delete bad samples.
4. **Map & transfer classes:** On the right panel, select a **Target** dataset, check source classes to include, wire class edges in the mapper (draggable split), set per-class counts and default `train`/`val`/`test` ratios, then click **Add All Chosen Classes (Ratio Split)**. Click **Class Ratios...** to give every source class its own `train`/`val`/`test` ratio (for example, val/test `0` for a dominant class) with a live placement preview. Source images without labels appear as `-1: no-label` in the stats table, sample filter, mapper (main and pop-out), and per-class ratio dialog so they can be transferred/kept unlabeled. You can also map a class to `no-label` to strip/remove those labels.
5. **Move a single sample:** Use **Move Sample** to transfer the current image using the active mapping (with target override/conflict review when needed).
6. **Down-sample / export:** Use the down-sample tools to preview and apply deterministic per-class/per-split/global reduction (in-place or exported as a new dataset).
7. **Augment:** Click **Export...** to configure augmentation copies, resize/letterbox options, and transform probabilities, then export a new dataset.
8. **Undo:** Recent mutations (moves/transfers/deletes/in-place down-samples) can be undone with the **Undo** button or `Ctrl+Z` when the recorded files still match.

## Notes

- Supported split layouts: `<dataset>/<split>/{images,labels}` and `<dataset>/{images,labels}/<split>`.
- `data.yaml` uses relative split paths only (no `path` entry), so datasets stay portable and work directly with Ultralytics from any folder.
- `no-label` (`-1`) is both a mapping target to remove/omit mapped objects and a source pseudo-class for images with no label boxes; it is never written as a YOLO class in `data.yaml` or label files.