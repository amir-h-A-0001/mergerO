# YOLO26 Dataset Manager

A simple project to ease merging of YOLO datasets, complete with a CustomTkinter desktop GUI for inspecting class counts, remapping labels, resplitting `train`/`val`/`test`, and exporting augmented datasets.

## Folder Setup

Place your YOLO datasets inside a root folder (default: `./datasets`). Each dataset folder should contain a `data.yaml` file and `images/` + `labels/` splits:

```text
datasets/
├── dataset_a/
│   ├── data.yaml
│   ├── images/{train,val,test}/
│   └── labels/{train,val,test}/
└── dataset_b/
    ├── data.yaml
    ├── images/{train,val,test}/
    └── labels/{train,val,test}/
```

## Install & Run

```bash
pip install -e .
python gui_ctk.py
# or
python -m yolo_manager.gui
# or, after installing the package
yolo-ds-manager
```

Use `--datasets-root <folder>` with any launch command to open a different dataset library:

```bash
python gui_ctk.py --datasets-root ./my_datasets
```

## Quick Guide

1. **Pick a datasets folder:** Click **Folder** on the left to choose your datasets directory, or **Refresh** to reload.
2. **Create a dataset:** Click **+ New** and enter `name,class1,class2,...` (for example, `merged_ds,car,person`).
3. **Inspect & clean:** Use the middle panel to view per-split class stats, filter samples, step through bounding-box previews, rename/remap classes, resplit ratios, or delete bad samples.
4. **Merge / transfer classes:** On the right panel, select a **Target** dataset, check the source classes to include, wire class edges on the mapper, set per-class counts and `train`/`val`/`test` ratios, and click **Add All Chosen Classes (Ratio Split)**.
5. **Export & augment:** Click **Export...** to open the augmentation window. Set the output name, splits, copies per image, optional resize/letterbox mode, padding color, and transform probabilities (or load a preset/JSON), then export a new dataset.