"""Stage a render and optional report on their destination filesystems."""

from __future__ import annotations

import shutil
import stat
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


def _state(path: Path) -> tuple[int, ...] | None:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"Choose a regular output file, not a link or directory: {path}")
    return info.st_dev, info.st_ino, info.st_mtime_ns, info.st_size, info.st_mode


def _check_pair(a: Path, b: Path) -> None:
    first, second = a.resolve(), b.resolve()
    if (
        first == second
        or first in second.parents
        or second in first.parents
        or (a.exists() and b.exists() and a.samefile(b))
    ):
        raise ValueError("--out and --json need separate files")


@contextmanager
def staged(out: Path, report: Path | None = None) -> Iterator[dict[Path, Path]]:
    """Publish the report last. Keep a recovery copy if restoring the image fails."""
    targets = [out]
    if report is not None:
        _check_pair(out, report)
        targets.append(report)
    before = {path: _state(path) for path in targets}
    pending = {}
    folders = []
    keep = None
    try:
        for target in targets:
            target.parent.mkdir(parents=True, exist_ok=True)
            folder = Path(tempfile.mkdtemp(dir=target.parent, prefix=".attnlab-"))
            folders.append(folder)
            pending[target] = folder / ("new" + target.suffix)
        yield pending
        for target, prepared in pending.items():
            if prepared.is_symlink() or not prepared.is_file() or not prepared.stat().st_size:
                raise OSError(f"No output produced for {target}")
            if _state(target) != before[target]:
                raise OSError(f"Output changed while rendering: {target}")
            original = before[target]
            if original is not None:
                prepared.chmod(original[-1] & 0o777)
        backup = folders[0] / "previous"
        if report is not None and before[out] is not None:
            shutil.copy2(out, backup)
        if _state(out) != before[out]:
            raise OSError(f"Output changed while rendering: {out}")
        expected = _state(pending[out])
        pending[out].replace(out)
        if report is None:
            return
        try:
            if _state(report) != before[report]:
                raise OSError(f"Output changed while rendering: {report}")
            pending[report].replace(report)
        except BaseException:
            try:
                if _state(out) != expected:
                    raise OSError(f"Another writer changed {out}")
                if before[out] is None:
                    out.unlink()
                else:
                    backup.replace(out)
            except (ValueError, OSError) as recovery_error:
                if backup.exists():
                    keep = backup.parent
                    raise OSError(
                        f"Could not restore {out}. Recovery copy: {backup}"
                    ) from recovery_error
                raise
            raise
    finally:
        for folder in folders:
            if folder != keep:
                shutil.rmtree(folder, ignore_errors=True)
