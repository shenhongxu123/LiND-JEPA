"""Persistent worker pools with deterministic epoch permutations and resume."""
import itertools

import torch
from torch.utils.data import BatchSampler, DataLoader, RandomSampler


class EpochBatches:
    def __init__(self, dataset, batch_size, seed):
        self.dataset, self.batch_size, self.seed = dataset, batch_size, seed
        self.set_epoch(0)

    def set_epoch(self, epoch, offset=0):
        if not 0 <= offset <= len(self.dataset) // self.batch_size:
            raise ValueError('Resume batch position is outside the epoch')
        self.epoch, self.offset = epoch, offset

    def __len__(self):
        return len(self.dataset) // self.batch_size - self.offset

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch * 1000003)
        # Reproduce the original iterator's base-seed draw before RandomSampler.
        # Persistent DataLoader iterators do not make this draw on later epochs.
        torch.empty((), dtype=torch.int64).random_(generator=generator)
        batches = BatchSampler(RandomSampler(self.dataset, generator=generator),
                               self.batch_size, drop_last=True)
        return itertools.islice(iter(batches), self.offset, None)


class TrainingLoaders:
    """Keep one training and one validation DataLoader alive for the whole run."""
    def __init__(self, train, val, batch_size, seed, **kwargs):
        self.seed = seed
        self.batches = EpochBatches(train, batch_size, seed)
        self.train = DataLoader(train, batch_sampler=self.batches,
                                generator=torch.Generator(), **kwargs)
        self.val = DataLoader(val, batch_size=batch_size, shuffle=False,
                              generator=torch.Generator(), **kwargs)

    def training(self, epoch, offset=0):
        self.batches.set_epoch(epoch, offset)
        self.train.generator.manual_seed(self.seed + epoch * 1000003)
        return self.train

    def validation(self, epoch):
        self.val.generator.manual_seed(self.seed + epoch)
        return self.val

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        for loader in (self.train, self.val):
            iterator = getattr(loader, '_iterator', None)
            if iterator is not None:
                iterator._shutdown_workers()
                loader._iterator = None
