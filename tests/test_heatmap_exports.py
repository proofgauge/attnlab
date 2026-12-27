"""Read the exported cells independently of the attention implementation."""

import json

import numpy as np
import pytest
from PIL import Image, ImageFilter

from attnlab import analyze, renderer
from attnlab.cli import main
from attnlab.studio import get_result, parse_params

BLOCKED = (9, 10, 17)


@pytest.mark.parametrize("glow", [0, 1.2])
def test_hidden_values_do_not_change_the_scale_or_receive_glow(glow):
    mask = np.tri(4, dtype=bool)
    weights = np.arange(1, 17, dtype=float).reshape(4, 4)
    weights[~mask] = 0
    clean = np.asarray(renderer.heat(weights, gamma=.5, mask=mask, glow=glow))
    weights[~mask] = 1e6
    weights.flags.writeable = False
    changed = np.asarray(renderer.heat(weights, gamma=.5, mask=mask, glow=glow))
    np.testing.assert_array_equal(clean, changed)
    assert np.all(changed[~mask] == BLOCKED)
    assert np.all(changed[-1, -1] >= (255, 236, 170))


def test_fully_hidden_frame_is_flat():
    image = renderer.heat(np.eye(8), mask=np.zeros((8, 8), bool), glow=2)
    assert np.all(np.asarray(image) == BLOCKED)


def test_window_png_cells_and_studio_telemetry_match(tmp_path):
    image, report = tmp_path / "window.png", tmp_path / "window.json"
    query = {"preset": ["sliding-window-sink"], "seq_len": ["32"], "heads": ["2"], "window": ["3"]}
    assert main([
        "render", "--preset", query["preset"][0], "--seq-len", "32", "--heads", "2",
        "--window", "3", "--out", str(image), "--json", str(report),
    ]) == 0
    data = json.loads(report.read_bytes())
    studio = get_result(parse_params(query))
    assert data == studio.telemetry()
    row, key = np.indices((32, 32))
    allowed = (key <= row) & ((key < 4) | (row - key < 3))
    assert data["allowed_pairs"] == allowed.sum() == 203
    assert data["causal_pairs"] == (key <= row).sum() == 528

    # Rebuild the earlier color treatment on visible cells, then restore the mask.
    weights = studio.data["weights"].mean(axis=0)
    rgb = renderer.colormap((weights / weights.max()) ** .45)
    rgb[~allowed] = BLOCKED
    base = Image.fromarray(rgb)
    blur = base.filter(ImageFilter.GaussianBlur(1))
    added = np.clip(rgb.astype(int) + np.asarray(blur), 0, 255).astype(np.uint8)
    expected = np.array(Image.blend(base, Image.fromarray(added), .55))
    expected[~allowed] = BLOCKED
    with Image.open(image) as frame:
        assert frame.size == (960, 540)
        assert frame.tobytes() == renderer.compose_panel(studio).tobytes()
        # The 332-pixel square starts at x=34 and y=46 (header) + 26.
        matrix = frame.crop((34, 72, 366, 404))
        reference = Image.fromarray(expected).resize(matrix.size, Image.Resampling.NEAREST)
        assert matrix.tobytes() == reference.tobytes()


def test_partial_reveal_does_not_mutate_the_matrix(monkeypatch):
    sample = analyze("causal-gpt-heads", seq_len=16, heads=1)
    original = sample.data["weights"].copy()
    captured = []
    monkeypatch.setattr(renderer, "paste_fit", lambda canvas, image, box: captured.append(np.asarray(image)))
    renderer._heads_panel(sample, (480, 220), progress=.5)
    visible = np.tri(16, dtype=bool)
    visible[8:] = False
    assert np.all(captured[0][~visible] == BLOCKED)
    np.testing.assert_array_equal(original, sample.data["weights"])


@pytest.mark.parametrize("command", ["analyze", "render"])
def test_json_destination_cannot_replace_an_existing_image(tmp_path, command):
    previous, next_image = tmp_path / "slide.PNG", tmp_path / "next.png"
    Image.new("RGB", (8, 8), "blue").save(previous)
    original = previous.read_bytes()
    output = ["--out", str(next_image)] if command == "render" else []
    with pytest.raises(SystemExit) as failure:
        main([command, "--seq-len", "16", "--heads", "1", "--json", str(previous), *output])
    assert failure.value.code == 2
    assert previous.read_bytes() == original and not next_image.exists()
