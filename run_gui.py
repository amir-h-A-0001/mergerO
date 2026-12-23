"""Compatibility wrapper for the YOLO26 Dataset Manager GUI.

The implementation now lives in :mod:`yolo_manager.gui`.  Launch the app with
``python run_gui.py`` or ``python -m yolo_manager.gui``.
"""

from __future__ import annotations

from yolo_manager.augmentation import (
    AUGMENTATION_REGISTRY,
    AugmentationPipelineConfig,
    BoxFilterConfig,
    TransformSpec,
    augment_dataset,
    get_preset_config,
)
from yolo_manager.discovery import SPLITS
from yolo_manager.models import (
    NO_LABEL_ID,
    NO_LABEL_NAME,
    NO_LABEL_OPTION,
    DatasetInfo,
    LabelLine,
    SampleRecord,
    SplitName,
    class_choices,
    format_class_choice,
    is_no_label,
    parse_class_choice,
)
from yolo_manager.transfer import (
    TransferConflict,
    allocate_counts,
    build_single_conflict,
    build_transfer_items,
    execute_transfer,
    find_conflicts,
    normalize_ratios,
    transfer_single_sample,
)

from yolo_manager.gui.helpers import _write_yaml_names
from yolo_manager.gui.export_window import spec_default_p
from yolo_manager.gui import (
    BLUE_BORDER,
    BLUE_HOVER,
    BLUE_PRIMARY,
    BLUE_SOFT,
    BLUE_SOFT_HOVER,
    SURFACE,
    TEXT_MUTED,
    AugmentationWindowOptions,
    ClassSplitRatiosDialog,
    ClassTransferMapperCanvas,
    ConflictChoiceDialog,
    ConflictReviewDialog,
    DownsampleDialog,
    ExportAugmentWindow,
    MoveSampleDialog,
    SplitRatioBar,
    StatCard,
    ToolTip,
    TransformSettingsDialog,
    Yolo26ManagerApp,
    class_color_hex,
    main,
    tip,
    transfer_with_mapping_ratios,
)

# Compatibility aliases for helpers that used to live directly in the legacy gui_ctk.py wrapper.
_normalize_ratios = normalize_ratios
_allocate_counts = allocate_counts

__all__ = [
    "AUGMENTATION_REGISTRY",
    "AugmentationPipelineConfig",
    "BoxFilterConfig",
    "TransformSpec",
    "augment_dataset",
    "get_preset_config",
    "SPLITS",
    "DatasetInfo",
    "LabelLine",
    "SampleRecord",
    "SplitName",
    "NO_LABEL_ID",
    "NO_LABEL_NAME",
    "NO_LABEL_OPTION",
    "is_no_label",
    "parse_class_choice",
    "format_class_choice",
    "class_choices",
    "TransferConflict",
    "build_single_conflict",
    "build_transfer_items",
    "execute_transfer",
    "find_conflicts",
    "normalize_ratios",
    "_normalize_ratios",
    "_allocate_counts",
    "_write_yaml_names",
    "spec_default_p",
    "transfer_single_sample",
    "Yolo26ManagerApp",
    "main",
    "AugmentationWindowOptions",
    "ExportAugmentWindow",
    "TransformSettingsDialog",
    "ClassTransferMapperCanvas",
    "ClassSplitRatiosDialog",
    "ConflictChoiceDialog",
    "ConflictReviewDialog",
    "MoveSampleDialog",
    "DownsampleDialog",
    "StatCard",
    "SplitRatioBar",
    "transfer_with_mapping_ratios",
    "class_color_hex",
    "ToolTip",
    "tip",
    "BLUE_PRIMARY",
    "BLUE_HOVER",
    "BLUE_SOFT",
    "BLUE_SOFT_HOVER",
    "BLUE_BORDER",
    "TEXT_MUTED",
    "SURFACE",
]


if __name__ == "__main__":
    raise SystemExit(main())
