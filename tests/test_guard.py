import numpy as np
from PIL import Image, ImageDraw
from estateedit_guard.config import GuardThresholds
from estateedit_guard.guards.metrics import depth_consistency, edge_shift_px, outside_mask_mae
from estateedit_guard.guards.structure_guard import StructureGuard
from estateedit_guard.schemas import Decision


def room():
    img = Image.new("RGB", (256, 192), "white")
    d = ImageDraw.Draw(img)
    d.rectangle((30, 20, 105, 95), outline="black", width=4)  # protected window
    d.line((0, 140, 255, 140), fill="black", width=4)         # floor boundary
    d.rectangle((130, 100, 200, 145), fill="gray")           # chair
    return img


def chair_mask():
    m = Image.new("L", (256, 192), 0)
    ImageDraw.Draw(m).rectangle((120, 90, 210, 155), fill=255)
    return m


def test_local_edit_has_low_outside_drift():
    src = room(); out = src.copy()
    ImageDraw.Draw(out).rectangle((130, 100, 200, 145), fill="white")
    assert outside_mask_mae(src, out, chair_mask()) < 0.01


def test_moved_window_is_detected():
    src = room(); out = room(); d = ImageDraw.Draw(out)
    d.rectangle((30, 20, 105, 95), fill="white")
    d.rectangle((45, 20, 120, 95), outline="black", width=4)
    assert edge_shift_px(src, out, chair_mask()) > 3.0


def test_depth_identity():
    depth = np.linspace(0.1, 1.0, 192 * 256, dtype=np.float32).reshape(192, 256)
    assert depth_consistency(depth, depth.copy(), chair_mask()) > 0.999


def test_architectural_change_blocks():
    src = room(); out = room(); d = ImageDraw.Draw(out)
    d.rectangle((30, 20, 105, 95), fill="white")
    d.rectangle((50, 20, 125, 95), outline="black", width=4)
    guard = StructureGuard(GuardThresholds(max_edge_shift_px=4.0))
    assert guard.evaluate(src, out, chair_mask()).decision == Decision.BLOCK
