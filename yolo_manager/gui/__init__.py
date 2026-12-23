"""CustomTkinter GUI for the YOLO26 Dataset Manager."""

from yolo_manager.models import (
    NO_LABEL_ID,
    NO_LABEL_NAME,
    NO_LABEL_OPTION,
    class_choices,
    format_class_choice,
    is_no_label,
    parse_class_choice,
)

from .app import Yolo26ManagerApp, main
from .dialogs import (
    ClassSplitRatiosDialog,
    ConflictChoiceDialog,
    ConflictReviewDialog,
    DownsampleDialog,
    MoveSampleDialog,
)
from .export_window import AugmentationWindowOptions, ExportAugmentWindow, TransformSettingsDialog
from .helpers import transfer_with_mapping_ratios
from .mapper import ClassTransferMapperCanvas
from .theme import (
    BLUE_BORDER,
    BLUE_HOVER,
    BLUE_PRIMARY,
    BLUE_SOFT,
    BLUE_SOFT_HOVER,
    SURFACE,
    TEXT_MUTED,
    ToolTip,
    class_color_hex,
    tip,
)
from .widgets import SplitRatioBar, StatCard

__all__ = [
    "NO_LABEL_ID",
    "NO_LABEL_NAME",
    "NO_LABEL_OPTION",
    "is_no_label",
    "parse_class_choice",
    "format_class_choice",
    "class_choices",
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
