"""Atomic checkpoint text writes with bounded retries for transient file locks."""

import itertools
import os
import time
from pathlib import Path


def install():
    if getattr(Path, "_checkpoint_io_retry", False):
        return
    write = Path.write_text
    replace = Path.replace
    counter = itertools.count()

    def replace_retry(self, *args, **kwargs):
        for attempt in range(20):
            try:
                return replace(self, *args, **kwargs)
            except OSError:
                if attempt == 19:
                    raise
                time.sleep(0.05 * (attempt + 1))

    def atomic_write(self, *args, **kwargs):
        temporary = self.with_name(self.name + f".{os.getpid()}.{next(counter)}.writing")
        for attempt in range(20):
            try:
                length = write(temporary, *args, **kwargs)
                replace_retry(temporary, self)
                return length
            except OSError:
                if attempt == 19:
                    raise
                time.sleep(0.05 * (attempt + 1))

    setattr(Path, "write_text", atomic_write)
    setattr(Path, "replace", replace_retry)
    setattr(Path, "_checkpoint_io_retry", True)
