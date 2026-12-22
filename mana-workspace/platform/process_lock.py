"""One scheduler owns each workspace database."""

from contextlib import contextmanager
import os


@contextmanager
def exclusive_directory(root):
    handle = (root / "service.lock").open("a+b")
    try:
        if os.name == "nt":
            import msvcrt

            handle.seek(0, 2)
            if not handle.tell():
                handle.write(b"0")
                handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        handle.close()
        raise RuntimeError(
            "Another workspace process owns this data directory"
        ) from exc
    try:
        yield
    finally:
        handle.close()
