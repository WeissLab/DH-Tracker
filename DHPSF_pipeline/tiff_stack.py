"""Read the first TIFF series as one sequence of grayscale camera frames."""
from operator import index as integer_index
import threading
import weakref

import numpy as np
import tifffile


def stack_shape(series):
    """Normalize singleton acquisition axes while preserving both sensor dimensions."""
    axes = [(axis, int(size)) for axis, size in zip(series.axes, series.shape)
            if size != 1 or axis in 'YX']
    labels = ''.join(axis for axis, _ in axes)
    if labels not in ('YX', 'TYX', 'ZYX', 'IYX', 'QYX') or series.keyframe.photometric not in (
        tifffile.PHOTOMETRIC.MINISBLACK, tifffile.PHOTOMETRIC.MINISWHITE
    ):
        raise ValueError(f'Expected one grayscale movie or calibration stack, got TIFF axes {series.axes} '
                         f'and shape {series.shape}. Select one channel and a single time or z sequence.')
    height, width = axes[-2][1], axes[-1][1]
    return (axes[0][1] if len(axes) == 3 else 1), height, width


class _PagedStack:
    def __init__(self, tif, series, shape):
        self.shape, self.dtype = shape, series.dtype
        self.pages = series.pages
        self.frames_per_page, remainder = divmod(series.keyframe.size, shape[1]*shape[2])
        if remainder or len(self.pages)*self.frames_per_page != shape[0]:
            raise ValueError(f'TIFF page count does not match the declared stack shape {shape}')
        self.lock = threading.Lock()
        self.close = weakref.finalize(self, tif.close)

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, index):
        i = integer_index(index)
        if i < 0:
            i += len(self)
        if not 0 <= i < len(self):
            raise IndexError(index)
        page_index, plane = divmod(i, self.frames_per_page)
        with self.lock:
            page = self.pages[page_index]
            if page is None:
                raise ValueError(f'Frame {i+1} is missing from the TIFF series')
            return page.asarray().reshape(-1, *self.shape[1:])[plane]


def open_stack(path):
    """Return a read-only memory map or a per-page reader with shape (frames, height, width)."""
    tif = tifffile.TiffFile(path)
    try:
        series = tif.series[0]
        shape = stack_shape(series)
        if series.dataoffset is None:
            return _PagedStack(tif, series, shape)
        mapped = tif.filehandle.memmap_array(series.dtype.newbyteorder(tif.byteorder), shape,
                                              series.dataoffset, mode='r')
    except BaseException:
        tif.close()
        raise
    tif.close()
    return mapped
