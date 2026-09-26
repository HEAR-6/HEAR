"""Reuse immutable input audio without copying bytes; publish links atomically."""
import os
import shutil
import tempfile
from pathlib import Path

def reuse_audio(src, dst):
    src = Path(src).resolve(strict=True)
    dst = Path(dst).absolute()
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and os.path.samefile(src, dst):
        return 'existing'
    fd, name = tempfile.mkstemp(prefix='.' + dst.name + '.', dir=dst.parent)
    os.close(fd)
    temp = Path(name)
    temp.unlink()
    try:
        try:
            temp.symlink_to(src)
            mode = 'symlink'
        except OSError:
            try:
                os.link(src, temp)
                mode = 'hardlink'
            except OSError:
                # Platforms that prohibit links retain a portable explicit fallback.
                shutil.copy2(src, temp)
                mode = 'copy'
        os.replace(temp, dst)
        return mode
    finally:
        if temp.is_symlink() or temp.exists():
            temp.unlink()
