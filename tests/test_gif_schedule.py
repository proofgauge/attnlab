"""Read delays from the actual GIF, including timings for merged frames."""

from pathlib import Path

import pytest
from PIL import Image, ImageSequence

from attnlab import renderer


@pytest.fixture
def panels(monkeypatch):
    calls = []

    def draw(*a, **kw):
        calls.append(None)
        return Image.new("RGB", (16, 10), (len(calls) % 256, 51, 120))

    monkeypatch.setattr(renderer, "compose_panel", draw)
    monkeypatch.setattr(renderer, "analyze", lambda *args: None)
    return calls


@pytest.mark.parametrize(
    ("fps", "seconds"), [(24, 1.0), (30, 1.5), (60, 1.0), (7, 1.25), (10, 0.1)]
)
def test_cumulative_timing(tmp_path, panels, fps, seconds):
    path = tmp_path / "loop.gif"
    assert renderer.render_demo_gif(path, width=16, height=10, fps=fps, seconds=seconds) == path
    expected = round(seconds * 100) * 10
    time = 0
    with Image.open(path) as image:
        assert image.n_frames == len(panels) == round(fps * seconds)
        for i, frame in enumerate(ImageSequence.Iterator(image), start=1):
            assert frame.info["duration"] >= 10
            time += frame.info["duration"]
            assert abs(time - expected * i / len(panels)) <= 5.0001
    assert time == expected


@pytest.mark.parametrize(
    ("fps", "seconds"), [(0, 1.0), (101, 1.0), (24, 0.0), (12, float("nan")), (10, float("inf"))]
)
def test_invalid_clock_leaves_previous_gif(tmp_path, panels, fps, seconds):
    path = tmp_path / "previous.gif"
    path.write_bytes(b"protected")
    with pytest.raises(ValueError):
        renderer.render_demo_gif(path, width=16, height=10, fps=fps, seconds=seconds)
    assert panels == []
    assert path.read_bytes() == b"protected"


def test_interrupted_gif(tmp_path, panels, monkeypatch):
    path = tmp_path / "existing.gif"
    path.write_bytes(b"old")

    def stop(self, dest, **kw):
        Path(dest).write_bytes(b"partial")
        raise KeyboardInterrupt

    monkeypatch.setattr(Image.Image, "save", stop)
    with pytest.raises(KeyboardInterrupt):
        renderer.render_demo_gif(path, width=16, height=10, fps=5, seconds=1)
    assert path.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [path]
