"""Reference versions, runtime provenance and original simulator adaptations."""
import functools
import importlib.metadata as md
import importlib.util
import os
from pathlib import Path
import platform
import sys
from .config import load_yaml, CONFIG_DIR
from .io import digest, file_digest

def bootstrap():
    for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:
        os.environ.setdefault(key,os.environ.get('LIND_JEPA_CPU_THREADS','4'))
    os.environ.setdefault('MUJOCO_GL','egl')
    os.environ.setdefault('PYOPENGL_PLATFORM',os.environ['MUJOCO_GL'])

def versions():
    names=['torch','torchvision','transformers','numpy','h5py','hdf5plugin','stable-worldmodel',
           'mujoco','dm-control','gymnasium','ogbench','pygame','pymunk','shapely',
           'pillow','opencv-python-headless']
    out={}
    for name in names:
        try:out[name]=md.version(name)
        except md.PackageNotFoundError:out[name]=None
    import torch
    out.update(python=platform.python_version(),torch_build=torch.__version__,torch_cuda=torch.version.cuda)
    return out

def snapshot():
    out=dict(python_executable=sys.executable,versions=versions())
    sources={}
    for module in ['stable_worldmodel','dm_control','mujoco','ogbench']:
        spec=importlib.util.find_spec(module)
        if spec is None:continue
        root=Path(spec.origin).parent
        files=sorted(root.rglob('*.py'))
        if module=='mujoco':files+=sorted(root.glob('libmujoco.so*'))
        sources[module]=digest({str(p.relative_to(root)):file_digest(p) for p in files})
    out['package_source_sha256']=sources
    # Root paths are diagnostic, not part of the portable identity.
    out['sha256']=digest(dict(versions=out['versions'],package_source_sha256=sources))
    return out

def validate(*,simulator=False,strict=False):
    actual=versions();expected=load_yaml(CONFIG_DIR/'reference_versions.yaml')
    errors=[]
    if '.'.join(actual['python'].split('.')[:2])!=expected['python_major_minor']:
        errors.append(f"Python {actual['python']}; expected {expected['python_major_minor']}")
    required = set(expected) if strict else {'torch','torchvision','transformers','numpy','h5py','hdf5plugin','pillow'}
    if simulator:
        required.update(['stable-worldmodel','mujoco','dm-control','gymnasium','ogbench','pygame','pymunk','shapely','opencv-python-headless'])
    for name,value in expected.items():
        if name=='python_major_minor' or name not in required:continue
        found=actual.get(name)
        # CPU and CUDA wheels share the same implementation release. Exact
        # build identity is still captured in checkpoints and strict doctor.
        if not strict and name in ('torch','torchvision') and found is not None:
            found=found.split('+')[0]
            value=value.split('+')[0]
        if found!=value:errors.append(f'{name}={actual.get(name)}; expected {value}')
    if errors:raise RuntimeError('Unified environment mismatch: '+ '; '.join(errors))
    if simulator:
        import mujoco,dm_control
        if mujoco.__version__!=expected['mujoco']:raise RuntimeError('Imported MuJoCo differs from distribution metadata')
        return dict(**snapshot(),mujoco_module=str(Path(mujoco.__file__).resolve()),
            dm_control_module=str(Path(dm_control.__file__).resolve()),mujoco_gl=os.environ.get('MUJOCO_GL'))
    return snapshot()

def prepare_simulation(env):
    record=validate(simulator=True)
    if env=='cube':
        from . import cube_reset
        cube_reset.install()
        record['cube_reset_seed_protocol']=cube_reset.PROTOCOL
        record['cube_reset_adapter_sha256']=file_digest(Path(cube_reset.__file__))
    record['reacher_grid_mapping']='not_applicable'
    if env=='reacher':
        from stable_worldmodel.envs.dmcontrol.reacher import ReacherDMControlWrapper as R
        original=R.compile_model
        if not getattr(original,'_release_checker',False):
            @functools.wraps(original)
            def compile_model(self,*args,**kw):
                original(self,*args,**kw)
                model=self.env.physics.model;idx=model.name2id('grid','material')
                model.mat_texuniform[idx]=True
                model.mat_texrepeat[idx]=(1.,1.)
            compile_model._release_checker=True
            R.compile_model=compile_model
        record.update(reacher_grid_mapping='legacy_native',reacher_grid_texuniform=True)
    return record

def close_world(world):
    """OGBench's base close is a no-op; release EGL before interpreter teardown."""
    try:
        for wrapper in world.envs.envs:
            env=wrapper.unwrapped
            renderer=getattr(env,'_renderer',None)
            if renderer is not None:
                renderer.close()
                env._renderer=None
    finally:
        world.close()
