"""CLI checks for interrupted renders and conflicting output paths."""

import json
import os
from pathlib import Path

import pytest
from PIL import Image

from attnlab import cli
from attnlab._delivery import staged


@pytest.fixture
def command(monkeypatch):
    class Data:
        def telemetry(self):
            return {"valid": True}

    def frame(*a, **kw):
        img = Image.new("RGB", (19, 7), (33, 44, 55))
        return img, Data()

    monkeypatch.setattr(cli, "render_frame", frame)
    return cli.main


def args(picture, report):
    return ["render", "--out", str(picture), "--json", str(report)]


def test_separate_folders_and_repeat(command, tmp_path):
    pic = tmp_path / "case A" / "図 [1].png"
    meta = tmp_path / "data" / "result.json"
    for _ in range(2):
        assert command(args(pic, meta)) == 0
        with Image.open(pic) as image:
            assert image.getpixel((1, 2)) == (33, 44, 55)
        assert json.loads(meta.read_text(encoding="utf-8"))
    assert [pic] == list(pic.parent.iterdir())
    assert [meta] == list(meta.parent.iterdir())


@pytest.mark.parametrize("kind", ["same", "hardlink", "symlink", "directory", "nested", "broken"])
def test_invalid_pairs_rejected_before_drawing(kind, tmp_path, monkeypatch):
    pic = tmp_path / "a.png"
    meta = tmp_path / "b.json"
    if kind == "nested":
        meta = pic / "x.json"
    else:
        pic.write_bytes(b"old")
    if kind == "same":
        meta = pic
    elif kind == "hardlink":
        os.link(pic, meta)
    elif kind in ("symlink", "broken"):
        try:
            meta.symlink_to(pic if kind == "symlink" else tmp_path / "unset")
        except OSError:
            pytest.skip("Symbolic links unavailable")
    elif kind == "directory":
        meta.mkdir()
    monkeypatch.setattr(
        cli, "render_frame", lambda *a, **k: pytest.fail("invalid paths reached rendering")
    )
    with pytest.raises(SystemExit, match="2"):
        cli.main(args(pic, meta))
    if kind == "nested":
        assert not pic.exists()
    else:
        assert pic.read_bytes() == b"old"


@pytest.mark.parametrize("fail_on", ["image", "report"])
def test_unfinished_pair(command, tmp_path, monkeypatch, fail_on, capsys):
    pic = tmp_path / "a.png"
    meta = tmp_path / "a.json"
    pic.write_bytes(b"old image")
    meta.write_bytes(b"old data")

    def stop(path, *a, **k):
        Path(path).write_bytes(b"half-written")
        raise OSError("no space left")

    if fail_on == "image":
        monkeypatch.setattr(Image.Image, "save", lambda self, path, **kw: stop(path))
    else:
        monkeypatch.setattr(Path, "write_text", stop)
    with pytest.raises(SystemExit, match="2"):
        command(args(pic, meta))
    result = capsys.readouterr()
    assert not result.out and "no space left" in result.err
    assert pic.read_bytes() == b"old image"
    assert meta.read_bytes() == b"old data"
    assert set(tmp_path.iterdir()) == {pic, meta}


@pytest.mark.parametrize("existing", [True, False])
@pytest.mark.parametrize("stop", [OSError, KeyboardInterrupt])
def test_second_replace_failure_restores_first(tmp_path, monkeypatch, existing, stop):
    out, meta = tmp_path / "a.png", tmp_path / "b.json"
    if existing:
        out.write_bytes(b"approved")
    meta.write_bytes(b"data")
    move = Path.replace

    def deny(path, dest):
        if dest == meta:
            assert out.read_bytes() == b"new"
            raise stop("interrupted")
        return move(path, dest)

    monkeypatch.setattr(Path, "replace", deny)
    with pytest.raises(stop, match="interrupted"), staged(out, meta) as files:
        files[out].write_bytes(b"new")
        files[meta].write_bytes(b"newdata")
    if existing:
        assert out.read_bytes() == b"approved"
    else:
        assert not out.exists()
    assert meta.read_bytes() == b"data"
    assert set(tmp_path.iterdir()) == ({out, meta} if existing else {meta})


def test_failed_restore_keeps_copy(tmp_path, monkeypatch):
    out, meta = tmp_path / "a.png", tmp_path / "b.json"
    out.write_bytes(b"approved")
    meta.write_bytes(b"data")
    move = Path.replace

    def fail(path, dest):
        if dest == meta or path.name == "previous":
            raise PermissionError("locked")
        return move(path, dest)

    monkeypatch.setattr(Path, "replace", fail)
    with pytest.raises(OSError, match="Recovery copy") as failure, staged(out, meta) as files:
        files[out].write_bytes(b"new")
        files[meta].write_bytes(b"other")
    backup = Path(str(failure.value).split("Recovery copy: ")[1])
    assert backup.read_bytes() == b"approved"
    assert meta.read_bytes() == b"data"


@pytest.mark.parametrize("invalid", ["empty", "missing", "changed"])
def test_incomplete_or_stale_output(tmp_path, invalid):
    out = tmp_path / "still.png"
    out.write_bytes(b"first")
    with pytest.raises(OSError), staged(out) as files:
        if invalid == "empty":
            files[out].touch()
        if invalid == "changed":
            files[out].write_bytes(b"new")
            out.write_bytes(b"newer result")
    assert out.read_bytes() == (b"newer result" if invalid == "changed" else b"first")
    assert list(tmp_path.iterdir()) == [out]


def test_image_only(command, tmp_path):
    out = tmp_path / "still.png"
    assert command(["render", "--out", str(out)]) == 0
    with Image.open(out) as image:
        assert image.size == (19, 7)
    assert list(tmp_path.iterdir()) == [out]
