"""First-party progress helpers with stdout as the explicit output stream."""

import sys

from tqdm.auto import tqdm as _tqdm


def progress(iterable=None, *args, **kwargs):
    kwargs.setdefault("file", sys.stdout)
    return _tqdm(iterable, *args, **kwargs)


def progress_range(*args, **kwargs):
    return progress(range(*args), **kwargs)
