# YOLO26 Dataset Manager

A simple project to ease merging of YOLO datasets, complete with a CustomTkinter desktop GUI for inspecting class counts, remapping labels, resplitting `train`/`val`/`test`, and exporting augmented datasets.

## Folder Setup

Place your YOLO datasets inside a root folder (default: `./datasets`). Each dataset folder should contain a `data.yaml` file and split folders (`train/`, `val/`, `test/`), each with `images/` and `labels/`:

```text
datasets/
├── dataset_a/
│   ├── data.yaml
│   ├── train/
│   │   ├── images/
│   │   └── labels/
│   ├── val/
│   │   ├── images/
│   │   └── labels/
│   └── test/
│       ├── images/
│       └── labels/
└── dataset_b/
    ├── data.yaml
    ├── train/
    │   ├── images/
    │   └── labels/
    ├── val/
    │   ├── images/
    │   └── labels/
    └── test/
        ├── images/
        └── labels/

```

## Install & Run

```bash
pip install customtkinter pillow pyyaml
python gui_ctk.py
```

## Quick Guide

1. **Pick a datasets folder:** Click **Folder** on the left to choose your datasets directory, or **Refresh** to reload.
2. **Create a dataset:** Click **+ New** and enter `name,class1,class2,...` (for example, `merged_ds,car,person`).
3. **Inspect & clean:** Use the middle panel to view per-split class stats, filter samples, step through bounding-box previews, rename/remap classes, resplit ratios, or delete bad samples.
4. **Merge / transfer classes:** On the right panel, select a **Target** dataset, check the source classes to include, wire class edges on the mapper, set per-class counts and `train`/`val`/`test` ratios, and click **Add All Chosen Classes (Ratio Split)**.
5. **Export & augment:** Click **Export...** to open the augmentation window. Set the output name, splits, copies per image, optional resize/letterbox mode, padding color, and transform probabilities (or load a preset/JSON), then export a new dataset.
