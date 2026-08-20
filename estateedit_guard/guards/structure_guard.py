import numpy as np
from PIL import Image
from estateedit_guard.config import GuardThresholds
from estateedit_guard.guards.metrics import depth_consistency, edge_shift_px, outside_mask_mae
from estateedit_guard.image_ops import mask_coverage
from estateedit_guard.schemas import Decision, GuardMetrics, GuardReport


class StructureGuard:
    def __init__(self, thresholds: GuardThresholds):
        self.t = thresholds

    def evaluate(
        self,
        source: Image.Image,
        edited: Image.Image,
        mask: Image.Image,
        *,
        source_depth: np.ndarray | None = None,
        edited_depth: np.ndarray | None = None,
    ) -> GuardReport:
        coverage = mask_coverage(mask)
        mae = outside_mask_mae(source, edited, mask)
        shift = edge_shift_px(source, edited, mask)
        dscore = None
        if source_depth is not None and edited_depth is not None:
            dscore = depth_consistency(source_depth, edited_depth, mask)

        metrics = GuardMetrics(
            mask_coverage=coverage,
            outside_mask_mae=mae,
            edge_shift_px=shift,
            depth_consistency=dscore,
        )

        if coverage < self.t.min_mask_coverage:
            return GuardReport(decision=Decision.BLOCK, metrics=metrics, reasons=["Edit mask is empty."])
        if coverage > self.t.max_mask_coverage:
            return GuardReport(decision=Decision.BLOCK, metrics=metrics, reasons=["Edit mask is too large for a localized edit."])

        reasons = []
        if mae > self.t.max_outside_mask_mae:
            reasons.append(f"Out-of-mask drift {mae:.4f} exceeds hard limit.")
        if shift > self.t.max_edge_shift_px:
            reasons.append(f"Protected-edge shift {shift:.1f}px exceeds hard limit.")
        if dscore is not None and dscore < self.t.min_depth_consistency:
            reasons.append(f"Depth consistency {dscore:.3f} is below hard limit.")
        if reasons:
            return GuardReport(decision=Decision.BLOCK, metrics=metrics, reasons=reasons)

        if mae > self.t.review_outside_mask_mae:
            reasons.append("Out-of-mask drift is in review zone.")
        if shift > self.t.review_edge_shift_px:
            reasons.append("Protected-edge movement is in review zone.")
        if dscore is not None and dscore < self.t.review_depth_consistency:
            reasons.append("Depth consistency is in review zone.")

        decision = Decision.REVIEW if reasons else Decision.PASS
        return GuardReport(
            decision=decision,
            metrics=metrics,
            reasons=reasons or ["All enabled structure checks passed."],
        )
