"""The SF baseline's HDF5 windows, normalization and task sampling."""
import bisect
import hashlib
import os
from pathlib import Path
import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.transforms import v2 as T
from torchvision.transforms.v2 import functional as VF
from .cache import build_cache
from .io import digest

class Windows(Dataset):
    def __init__(self,path,*,history=3,frameskip=5,img_size=224,max_episodes=None,normalization_rows=None,
                 cache_root=None):
        self.path=Path(path).resolve()
        self.frameskip,self.frames=frameskip,history+1
        self._file=None;self._pixels=None;self._pid=None
        with h5py.File(self.path,'r') as f:
            all_lengths=f['ep_len'][:].astype(np.int64)
            all_offsets=f['ep_offset'][:].astype(np.int64)
            raw=f['action'][:].astype(np.float32)
            samples=[0,len(all_lengths)//2,len(all_lengths)-1]
            pixel_hashes=[hashlib.sha256(f['pixels'][int(all_offsets[i])].tobytes()).hexdigest() for i in samples]
            self.manifest=dict(episodes=len(all_lengths),raw_rows=int(all_lengths.sum()),source_bytes=self.path.stat().st_size,
                lengths_sha256=hashlib.sha256(all_lengths.tobytes()).hexdigest(),
                offsets_sha256=hashlib.sha256(all_offsets.tobytes()).hexdigest(),
                actions_sha256=hashlib.sha256(raw.tobytes()).hexdigest(),sampled_pixels_sha256=pixel_hashes,
                verification='metadata_all_actions_and_three_sampled_pixels_not_full_pixel_archive')
        finite=np.isfinite(raw).all(-1)
        fit_finite=finite if normalization_rows is None else finite & np.asarray(normalization_rows,dtype=bool)
        values=raw[fit_finite].astype(np.float64)
        if len(values)<2:raise ValueError('Insufficient finite actions')
        self.mean=values.mean(0).astype(np.float32)
        std=values.std(0,ddof=0)
        self.std=np.where(std>1e-8,std,1.0).astype(np.float32)
        self.action_dim=raw.shape[-1]
        terminals=all_offsets+all_lengths-1
        # Statistics see finite terminals; supervised targets retain transition validity.
        valid=finite.copy();valid[terminals]=False
        self.actions=torch.from_numpy((raw-self.mean)/self.std)
        self.valid=torch.from_numpy(valid)
        self.lengths=all_lengths[:max_episodes] if max_episodes is not None else all_lengths
        self.offsets=all_offsets[:len(self.lengths)]
        self.counts=np.maximum(self.lengths-self.frames*frameskip+1,0)
        self.cumulative=self.counts.cumsum()
        if not len(self.cumulative) or self.cumulative[-1]<2:raise ValueError('No complete windows')
        self.manifest.update(used_episodes=len(self.lengths),max_episodes=max_episodes,frameskip=frameskip,
                             sample_frames=self.frames,total_windows=len(self))
        self.manifest['dataset_sha256']=digest({k:v for k,v in self.manifest.items()
            if k not in ['used_episodes','max_episodes','frameskip','sample_frames','total_windows']})
        self.normalization=dict(protocol='raw_archive_finite_population_v2',mean=self.mean.tolist(),std=self.std.tolist(),
            ddof=0,finite_row_count=int(finite.sum()),finite_terminal_count=int(finite[terminals].sum()),
            terminal_included=True,action_alignment='aligned',action_block_order='microstep-major',
            dataset_sha256=self.manifest['dataset_sha256'])
        self.normalization['sha256']=digest(self.normalization)
        self.transform=T.Compose([T.ToImage(),T.ToDtype(torch.float32,scale=True),
            T.Normalize(mean=[.485,.456,.406],std=[.229,.224,.225]),T.Resize(img_size)])
        self.raw_transform=T.ToImage()
        self.cache=build_cache(self.path,cache_root) if cache_root is not None else None

    def __len__(self):return int(self.cumulative[-1])

    def __getstate__(self):return {**self.__dict__,'_file':None,'_pixels':None,'_pid':None}

    def __getitem__(self,index):
        ep=bisect.bisect_right(self.cumulative,index)
        local=index-(int(self.cumulative[ep-1]) if ep else 0)
        start=int(self.offsets[ep])+local
        if self._pid!=os.getpid():
            if self._file is not None:self._file.close()
            if self.cache is not None:
                self._pixels=np.load(self.cache['path'],mmap_mode='r',allow_pickle=False)
            else:
                self._file=h5py.File(self.path,'r',rdcc_nbytes=16*1024**2)
                self._pixels=self._file['pixels']
            self._pid=os.getpid()
        end=start+self.frames*self.frameskip
        if self.cache is not None:
            # Select only the required frames from a read-only mmap.
            pixels=np.array(self._pixels[start:start+(self.frames-1)*self.frameskip+1:self.frameskip],copy=True)
        else:
            pixels=self._pixels[start:start+(self.frames-1)*self.frameskip+1][::self.frameskip]
        pixels=torch.from_numpy(np.asarray(pixels)).permute(0,3,1,2)
        actions=self.actions[start:end].clone().reshape(self.frames,-1)
        mask=self.valid[start:end].reshape(self.frames,self.frameskip).all(-1)
        return dict(pixels=pixels,action=actions,action_valid_mask=mask)

    def split(self,seed,ratio=.9):
        # Identical indices for all models, independent of their initialization RNG.
        train,val=torch.utils.data.random_split(self,[ratio,1-ratio],
            generator=torch.Generator().manual_seed(seed))
        fingerprints={name:hashlib.sha256(np.asarray(ds.indices,np.int64).tobytes()).hexdigest()
                      for name,ds in [('train_indices_sha256',train),('val_indices_sha256',val)]}
        return train,val,dict(**self.manifest,train_windows=len(train),val_windows=len(val),
            split='overlapping_windows_not_episode_heldout',split_seed=seed,**fingerprints)


def preprocess_pixels(pixels, img_size):
    """Float32 scale, normalize, resize on the tensor's device, before autocast."""
    with torch.autocast(device_type=pixels.device.type,enabled=False):
        pixels=VF.to_dtype(pixels,torch.float32,scale=True)
        pixels=VF.normalize(pixels,mean=[.485,.456,.406],std=[.229,.224,.225])
        return VF.resize(pixels,size=[img_size],antialias=True)


def prepare_batch(batch, device, img_size):
    values={key:value.to(device,non_blocking=True) for key,value in batch.items()}
    if values['pixels'].dtype != torch.uint8:
        raise ValueError('DataLoader must transport raw uint8 pixels')
    values['pixels']=preprocess_pixels(values['pixels'],img_size)
    return values

def fixed_pairs(path,count=50,goal_offset=25,seed=42):
    with h5py.File(path,'r') as f:
        lengths=f['ep_len'][:].astype(np.int64);offsets=f['ep_offset'][:].astype(np.int64)
    counts=np.maximum(lengths-goal_offset,0);cum=counts.cumsum()
    if len(cum)==0 or cum[-1]<count:raise ValueError('Not enough unique tasks')
    index=np.sort(np.random.default_rng(seed).choice(int(cum[-1]),count,replace=False))
    episodes=np.searchsorted(cum,index,side='right')
    starts=index-np.r_[0,cum[:-1]][episodes]
    order=np.argsort(offsets[episodes]+starts)
    pairs=list(map(list,zip(episodes[order].tolist(),starts[order].tolist())))
    return dict(environment_archive=str(Path(path).resolve()),seed=seed,goal_offset_steps=goal_offset,
        sampling='sf_uniform_valid',pairs=pairs,pairs_sha256=digest(pairs),
        episode_lengths_sha256=hashlib.sha256(lengths.tobytes()).hexdigest(),
        episode_offsets_sha256=hashlib.sha256(offsets.tobytes()).hexdigest())

def validate_pairs(record,path,count,goal_offset,seed):
    expected=fixed_pairs(path,count,goal_offset,seed)
    for key in ['seed','goal_offset_steps','sampling','pairs','pairs_sha256',
                'episode_lengths_sha256','episode_offsets_sha256']:
        if record.get(key)!=expected[key]:raise ValueError(f'Task manifest differs at {key}')
    return record

class Normalizer:
    def __init__(self,stats):
        self.mean_=np.asarray(stats['mean'],np.float32)
        self.scale_=np.asarray(stats['std'],np.float32)
    def transform(self,x):return (np.asarray(x)-self.mean_)/self.scale_
    def inverse_transform(self,x):return np.asarray(x)*self.scale_+self.mean_
