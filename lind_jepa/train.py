import json
import math
import os
from pathlib import Path
import random
import time
import numpy as np
import torch
from .config import resolve
from .data import Windows,prepare_batch
from .loaders import TrainingLoaders
from .io import digest,file_digest,source_fingerprint,write_json
from .models import build_model as build
from .objective import TrainingModule as Objective
from .runtime import snapshot,validate

from .checkpoint import FORMAT, read_checkpoint


def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)

def rng_state():
    return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state() if torch.cuda.is_initialized() else None)

def restore_rng(state):
    random.setstate(state['python']);np.random.set_state(state['numpy']);torch.set_rng_state(state['torch'])
    if state['cuda'] is not None and torch.cuda.is_available():torch.cuda.set_rng_state(state['cuda'])

def make_scheduler(optimizer,total,warmup_fraction):
    warm=max(1,int(total*warmup_fraction))
    def scale(step):
        if step<warm:return step/warm
        return .5*(1+math.cos(math.pi*min(1.,(step-warm)/max(1,total-warm))))
    return torch.optim.lr_scheduler.LambdaLR(optimizer,scale)

def atomic_checkpoint(path,payload):
    path=Path(path);temp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    torch.save(payload,temp);os.replace(temp,path)

def run(args):
    validate()
    cfg=resolve(args.env, seed=args.seed, data_root=args.data_root)
    if args.workers is not None:cfg['training']['num_workers']=args.workers
    t=cfg['training'];torch.set_num_threads(t['cpu_threads'])
    seed_all(args.seed)
    device=torch.device(args.device)
    if device.type=='cuda':torch.cuda.set_device(device)
    dataset=Windows(cfg['data_path'],history=t['history_size'],frameskip=t['frameskip'],
                    img_size=t['img_size'],max_episodes=args.max_episodes,cache_root=t['pixel_cache_root'])
    train,val,manifest=dataset.split(args.seed,t['train_split'])
    batch=t['batch_size'];steps_per_epoch=len(train)//batch
    if steps_per_epoch<1:raise ValueError('No full training batch')
    total_steps=steps_per_epoch*t['epochs']
    cfg['action_dim']=dataset.action_dim
    cfg['data_manifest']=manifest;cfg['normalization']=dataset.normalization
    cfg['training']['steps_per_epoch']=steps_per_epoch
    cfg['training']['total_optimizer_steps']=total_steps
    smoke=(args.max_steps is not None or args.max_episodes is not None or args.val_batches is not None)
    cfg['execution_scope']='smoke' if smoke else 'formal'
    out=Path(args.output or Path.cwd()/'runs'/cfg['environment']/f'seed{args.seed}').resolve()
    if out.exists() and (out/'config.json').exists() and not args.resume:
        raise FileExistsError(f'Preserving run {out}; use --resume or a new --output')
    out.mkdir(parents=True,exist_ok=True)
    env=snapshot();code_sha=source_fingerprint()
    config_sha=digest(cfg)
    model=build(cfg,dataset.action_dim).to(device)
    objective=Objective(model,cfg).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=t['lr'],weight_decay=t['weight_decay'])
    sched=make_scheduler(opt,total_steps,t['warmup_fraction'])
    step,epoch_start,batch_start=0,0,0
    if args.resume:
        ck=read_checkpoint(args.resume, require_complete=False)
        if ck.get('format')!=FORMAT or ck['config_sha256']!=config_sha:
            raise ValueError('Resume config/data/normalization differs')
        model.load_state_dict(ck['model'],strict=True);objective.sigreg.load_state_dict(ck['sigreg'])
        opt.load_state_dict(ck['optimizer']);sched.load_state_dict(ck['scheduler'])
        for state in opt.state.values():
            for k,v in state.items():
                if torch.is_tensor(v):state[k]=v.to(device)
        step=ck['training']['steps'];epoch_start=ck['training']['epoch'];batch_start=ck['training']['batch_in_epoch']
        if args.max_steps is not None and args.max_steps<=step:
            raise ValueError('--max-steps must exceed the restored optimizer step')
        restore_rng(ck['rng'])
        if ck['training']['complete']:return dict(output=str(out),already_complete=True,steps=step)
    write_json(out/'config.json',cfg);write_json(out/'data_manifest.json',manifest)
    write_json(out/'normalization.json',dataset.normalization);write_json(out/'runtime.json',env)
    write_json(out/'pixel_cache.json',dataset.cache)
    write_json(out/'provenance.json',dict(source_sha256=code_sha,config_sha256=config_sha,
        training_protocol_sha256=cfg['protocol_sha256'],parameters=sum(p.numel() for p in model.parameters()),
        linear_trainable_parameters=sum(p.numel() for p in model.linear_dynamics.parameters()),
        nonlinear_transformer_hidden_dim=model.nonlinear_predictor.hidden_dim,
        nonlinear_transformer_core_parameters=sum(p.numel() for p in model.nonlinear_predictor.predictor.transformer.layers.parameters())
            +sum(p.numel() for p in model.nonlinear_predictor.predictor.transformer.norm.parameters()),
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad)))
    workers=t['num_workers']
    loader_kwargs=dict(num_workers=workers,pin_memory=device.type=='cuda')
    if workers:loader_kwargs.update(multiprocessing_context=t['multiprocessing_context'],
        prefetch_factor=t['prefetch_factor'],persistent_workers=t['persistent_workers'])
    def save(epoch,batch_idx,complete):
        payload=dict(format=FORMAT,config=cfg,config_sha256=config_sha,source_sha256=code_sha,
            runtime=env,action_dim=dataset.action_dim,normalization=dataset.normalization,model=model.state_dict(),
            sigreg=objective.sigreg.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),rng=rng_state(),
            training=dict(steps=step,total_steps=total_steps,epoch=epoch,batch_in_epoch=batch_idx,complete=complete,
                          formal=not smoke, processed_windows=step*batch,
                          prediction_targets=step*batch*t['history_size']))
        atomic_checkpoint(out/'last.pt',payload)
        write_json(out/'status.json',dict(**payload['training'],checkpoint=str(out/'last.pt'),
                   checkpoint_sha256=file_digest(out/'last.pt')))
    start=time.monotonic()
    with TrainingLoaders(train,val,batch,args.seed,**loader_kwargs) as loaders:
        for epoch in range(epoch_start,t['epochs']):
            offset=batch_start if epoch==epoch_start else 0
            loader=loaders.training(epoch,offset)
            model.train();objective.train()
            for batch_idx,values in enumerate(loader,start=offset):
                values=prepare_batch(values,device,t['img_size'])
                if device.type=='cuda':
                    torch.cuda.synchronize(device);torch.cuda.reset_peak_memory_stats(device)
                step_start=time.monotonic()
                opt.zero_grad(set_to_none=True)
                lr=opt.param_groups[0]['lr']
                with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=t['precision']=='bf16'):
                    loss,metrics=objective(values,'train',step,total_steps)
                if not torch.isfinite(loss):raise FloatingPointError(f'Nonfinite loss at {step}')
                loss.backward()
                grad=torch.nn.utils.clip_grad_norm_(model.parameters(),t['gradient_clip'],error_if_nonfinite=True)
                opt.step();sched.step();step+=1
                if device.type=='cuda':torch.cuda.synchronize(device)
                row=dict(step=step,epoch=epoch+1,batch_in_epoch=batch_idx+1,lr_used=lr,
                         loss=float(loss.detach()),gradient_norm=float(grad),seconds=time.monotonic()-start,
                         metrics={k:float(v.detach()) for k,v in metrics.items()})
                row.update(step_seconds=time.monotonic()-step_start,
                    peak_gpu_memory_bytes=torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None)
                with (out/'train.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
                if step==1 or step%100==0:print(json.dumps({k:row[k] for k in ['step','epoch','loss','lr_used']}),flush=True)
                if (args.max_steps is not None and step>=args.max_steps):
                    finished=batch_idx+1==steps_per_epoch
                    save(epoch+1 if finished else epoch,0 if finished else batch_idx+1,step==total_steps)
                    return dict(output=str(out),steps=step,complete=step==total_steps,scope=cfg['execution_scope'])
                if step%args.save_every==0:save(epoch,batch_idx+1,False)
            # Validation does not perturb the subsequent training random stream.
            saved_rng=rng_state();model.eval();objective.eval();totals=[];prediction_totals=[]
            with torch.no_grad():
                vloader=loaders.validation(epoch)
                for i,values in enumerate(vloader):
                    if args.val_batches is not None and i>=args.val_batches:break
                    values=prepare_batch(values,device,t['img_size'])
                    with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=t['precision']=='bf16'):
                        loss,metrics=objective(values,'val',step,total_steps)
                    totals.append((float(loss),len(values['pixels'])))
                    if 'pred_loss' in metrics:
                        prediction_totals.append((float(metrics['pred_loss']),len(values['pixels'])))
            restore_rng(saved_rng)
            if totals:
                validation=dict(epoch=epoch+1,loss=sum(v*n for v,n in totals)/sum(n for _,n in totals),batches=len(totals))
                if prediction_totals:
                    validation['prediction_mse']=sum(v*n for v,n in prediction_totals)/sum(n for _,n in prediction_totals)
                with (out/'validation.jsonl').open('a') as f:
                    f.write(json.dumps(validation,allow_nan=False)+'\n')
            save(epoch+1,0,step==total_steps)
            batch_start=0
    return dict(output=str(out),steps=step,complete=True,scope=cfg['execution_scope'])
