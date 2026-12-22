# YOLO26 Dataset Manager

A CustomTkinter desktop app for inspecting YOLO datasets, remapping/merging classes, moving samples, down-sampling, and exporting augmented datasets.

## Folder Setup

Place your YOLO datasets inside a root folder (default: `./datasets`). Each dataset folder should contain a `data.yaml` file and YOLO split folders:

```text
datasets/
+-- dataset_a/
¦   +-- data.yaml
¦   +-- train/images/  train/labels/
¦   +-- val/images/    val/labels/
¦   +-- test/images/   test/labels/
+-- dataset_b/
    +-- data.yaml
    +-- train/images/  train/labels/
    +-- val/images/    val/labels/
    +-- test/images/   test/labels/
```

The app also recognizes common legacy layouts when loading datasets.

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
3. **Inspect & clean:** Use the middle panel to view per-split class stats, filter samples, step through bounding-box previews, rename/remap classes, resplit ratios, or delete bad samples.
4. **Map & transfer classes:** On the right panel, select a **Target** dataset, check source classes to include, wire class edges in the mapper (draggable split), set per-class counts and `train`/`val`/`test` ratios, then click **Add All Chosen Classes (Ratio Split)**. You can also map a class to `no-label` to strip/remove those labels.
5. **Move a single sample:** Use **Move Sample** to transfer the current image using the active mapping (with target override/conflict review when needed).
6. **Down-sample / export:** Use the down-sample tools to preview and apply deterministic per-class/per-split/global reduction (in-place or exported as a new dataset).
7. **Augment:** Click **Export...** to configure augmentation copies, resize/letterbox options, and transform probabilities, then export a new dataset.
8. **Undo:** Recent mutations (moves/transfers/deletes/in-place down-samples) can be undone with the **Undo** button or `Ctrl+Z` when the recorded files still match.

## Notes

- Canonical dataset layout is `<dataset>/<split>/{images,labels}`.
- `no-label` is a mapping target used to remove/omit mapped objects; it is not written as a YOLO class in `data.yaml`.