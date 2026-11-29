"""Lossless uint8 pixel caches; metadata and actions stay in the source HDF5."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time

import h5py
import hdf5plugin  # noqa: F401
import numpy as np

from .io import write_json

DEFAULT_CACHE_ROOT = '.cache/lind-jepa/pixels'


def source_identity(path):
    path = Path(path).resolve()
    stat = path.stat()
    return dict(path=str(path), size=stat.st_size, mtime_ns=stat.st_mtime_ns)


def find_cache(source, root):
    meta = Path(root) / (Path(source).name + '.pixels.json')
    if not meta.exists():
        return None
    record = json.loads(meta.read_text())
    path = meta.parent / record['file']
    if (record['schema_version'] != 1 or record['source'] != source_identity(source)
            or record['format'] != 'npy' or record['dtype'] != 'uint8'):
        raise ValueError(f'Pixel cache does not match the source archive: {meta}')
    if not path.is_file() or path.stat().st_size != record['file_bytes']:
        raise ValueError(f'Pixel cache is missing or incomplete: {path}')
    pixels = np.load(path, mmap_mode='r', allow_pickle=False)
    if list(pixels.shape) != record['shape'] or pixels.dtype != np.uint8:
        raise ValueError(f'Pixel cache header differs from its manifest: {path}')
    with h5py.File(source, 'r') as archive:
        original = archive['pixels']
        if original.shape != pixels.shape or original.dtype != pixels.dtype:
            raise ValueError(f'Pixel cache shape/dtype differs from archive: {path}')
        for index in (0, len(pixels) // 2, len(pixels) - 1):
            if not np.array_equal(pixels[index], original[index]):
                raise ValueError(f'Pixel cache sample differs from archive: {path}, frame {index}')
    return dict(record, path=str(path.resolve()))


def build_cache(source, root=DEFAULT_CACHE_ROOT):
    """Build once under a process lock; publish the manifest after pixel bytes."""
    source, root = Path(source).resolve(), Path(root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    meta = root / (source.name + '.pixels.json')
    target = root / (source.name + '.pixels.npy')
    with (root / (source.name + '.pixels.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        existing = find_cache(source, root)
        if existing is not None:
            return existing
        if target.exists():
            raise FileExistsError(f'Uncommitted pixel cache exists: {target}')
        identity = source_identity(source)
        temporary = target.with_name(target.name + f'.{os.getpid()}.tmp')
        start, last_report = time.monotonic(), 0.0
        hasher = hashlib.sha256()
        try:
            with h5py.File(source, 'r') as archive:
                pixels = archive['pixels']
                if pixels.dtype != np.uint8 or pixels.ndim != 4 or pixels.shape[-1] != 3:
                    raise ValueError('Expected uint8 RGB pixels with shape (frames, height, width, 3)')
                shape = pixels.shape
                output = np.lib.format.open_memmap(temporary, mode='w+', dtype=np.uint8, shape=shape)
                try:
                    block_size = pixels.chunks[0] if pixels.chunks else 100
                    for begin in range(0, len(pixels), block_size):
                        block = pixels[begin:begin + block_size]
                        output[begin:begin + len(block)] = block
                        hasher.update(block.tobytes())
                        now = time.monotonic()
                        if now - last_report >= 30 or begin + len(block) == len(pixels):
                            print(json.dumps(dict(cache=source.name, frames=begin + len(block),
                                total_frames=len(pixels), seconds=now - start)), flush=True)
                            last_report = now
                    output.flush()
                finally:
                    del output
            if source_identity(source) != identity:
                raise ValueError('Source archive changed while building its pixel cache')
            with temporary.open('rb') as handle:
                os.fsync(handle.fileno())
            record = dict(schema_version=1, source=identity, file=target.name,
                file_bytes=temporary.stat().st_size, format='npy', shape=list(shape),
                dtype='uint8', pixels_sha256=hasher.hexdigest(), chunk_frames=None)
            os.replace(temporary, target)
            write_json(meta, record)
        finally:
            temporary.unlink(missing_ok=True)
        return dict(record, path=str(target))


def run(args):
    from .config import resolve
    return {env: build_cache(resolve(env, data_root=args.data_root)['data_path'], args.cache_root)
            for env in args.env}
