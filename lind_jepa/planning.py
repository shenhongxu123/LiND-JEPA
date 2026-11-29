"""Original CEM evaluation with the SF baseline's future-action alignment."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
import time
import numpy as np
import torch
from torch import nn
from .config import CONFIG_DIR, load_yaml, resolve
from .data import Windows, Normalizer, fixed_pairs, validate_pairs, preprocess_pixels
from .io import digest, file_digest, source_fingerprint, write_json
from .runtime import prepare_simulation, close_world
from .checkpoint import load_checkpoint
from .train import seed_all


class PlanningCost(nn.Module):
    def __init__(self, model, cfg):
        super().__init__()
        self.base_model, self.cfg = model, cfg

    @torch.no_grad()
    def get_cost(self, info, candidates):
        model = self.base_model
        device = next(model.parameters()).device
        x = candidates.to(device)
        b, s, t, d = x.shape
        pixels = info['pixels'][:, 0].to(device)
        if pixels.dtype == torch.uint8:
            pixels = preprocess_pixels(pixels, self.cfg['training']['img_size'])
        h = pixels.shape[1]
        past = info.get('action_history', info.get('action'))
        if h == 1:
            past = x.new_zeros(b, s, 0, d)
        elif past is None or past.shape != (b, s, h - 1, d):
            raise ValueError('H observed frames require H-1 executed action blocks')
        else:
            past = past.to(device)
        z = model.encode({'pixels': pixels})['emb']
        z = z[:, None].expand(b, s, h, -1).reshape(b * s, h, -1).clone()
        actions = torch.cat([past, x], 2).reshape(b * s, h - 1 + t, d)
        cap = self.cfg['training']['history_size']
        for k in range(t):
            a = actions[:, max(0, h + k - cap):h + k]
            pred = model.predict(z[:, -cap:], a, model.action_encoder(a))
            z = torch.cat([z, pred[:, -1:]], 1)
        goal_pixels = info['goal'][:, 0].to(device)
        if goal_pixels.dtype == torch.uint8:
            goal_pixels = preprocess_pixels(goal_pixels, self.cfg['training']['img_size'])
        goal = model.encode({'pixels': goal_pixels})['emb'][:, -1]
        last = z[:, -1].reshape(b, s, -1)
        return (last - goal[:, None]).square().sum(-1)


def plain(value):
    if torch.is_tensor(value):
        return value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value


def evaluation_parameters(config, *, goal_offset_steps=None, eval_budget=None, smoke=False):
    """Resolve distance and rollout budget without changing checkpoint configuration."""
    parameters = deepcopy(config['evaluation'])
    overrides = {}
    if goal_offset_steps is not None:
        if isinstance(goal_offset_steps, bool) or not isinstance(goal_offset_steps, int) or goal_offset_steps < 1:
            raise ValueError('goal_offset_steps must be a positive integer')
        parameters['goal_offset_steps'] = goal_offset_steps
        overrides['goal_offset_steps'] = goal_offset_steps
    if eval_budget is None and parameters['goal_offset_steps'] == 100:
        eval_budget = 200
    if eval_budget is not None:
        if isinstance(eval_budget, bool) or not isinstance(eval_budget, int) or eval_budget < 1:
            raise ValueError('eval_budget must be a positive integer')
        parameters['eval_budget'] = eval_budget
        overrides['eval_budget'] = eval_budget
    if smoke:
        parameters.update(num_eval=2, num_samples=8, topk=3, n_steps=2)
    return parameters, overrides


def evaluation_contract(environment):
    contract = load_yaml(CONFIG_DIR / f'planning_{environment}.yaml')
    if environment == 'cube':
        return contract, dict(protocol='cube_native_position_4cm', cube_position_tolerance=0.04)
    return contract, dict(protocol='native_environment')


def run(args):
    import stable_worldmodel as swm
    from stable_worldmodel.solver import CEMSolver
    if torch.device(args.device).type == 'cuda':
        torch.cuda.set_device(args.device)
    out = Path(args.output or Path(args.checkpoint).parent / 'planning').resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f'Preserving evaluation {out}; choose a new output')
    write_json(out / 'status.json', dict(status='RUNNING'))
    world = dataset = None
    try:
        frozen = out / 'checkpoint.pt'
        shutil.copyfile(args.checkpoint, frozen)
        model, ck = load_checkpoint(frozen, args.device, require_complete=not args.allow_partial)
        cfg = ck['config']
        if not (ck['training']['formal'] and ck['training']['complete']) and not (args.smoke and args.allow_partial):
            raise ValueError('Partial/smoke weights require --smoke --allow-partial')
        runtime = prepare_simulation(cfg['environment'])
        p, overrides = evaluation_parameters(cfg, goal_offset_steps=args.goal_offset_steps,
                                              eval_budget=args.eval_budget, smoke=args.smoke)
        data_path = (resolve(cfg['environment'], data_root=args.data_root)['data_path']
                     if args.data_root else cfg['data_path'])
        archive = Windows(data_path, history=cfg['training']['history_size'],
                          frameskip=cfg['training']['frameskip'], img_size=cfg['training']['img_size'])
        if archive.manifest['dataset_sha256'] != cfg['data_manifest']['dataset_sha256']:
            raise ValueError('Evaluation archive differs from training archive')
        if archive.normalization != ck['normalization']:
            raise ValueError('Evaluation action statistics differ from training statistics')
        full_count = cfg['evaluation']['num_eval']
        full = fixed_pairs(data_path, full_count, p['goal_offset_steps'], p['seed'])
        if args.tasks:
            full = validate_pairs(json.loads(Path(args.tasks).read_text()), data_path,
                                  full_count, p['goal_offset_steps'], p['seed'])
        tasks = deepcopy(full)
        tasks['pairs'] = full['pairs'][:p['num_eval']]
        tasks['pairs_sha256'] = digest(tasks['pairs'])
        seed_all(p['seed'])
        torch.set_num_threads(cfg['training']['cpu_threads'])
        model.eval().requires_grad_(False)
        solver = CEMSolver(model=PlanningCost(model, cfg), batch_size=p['batch_size'],
                           num_samples=p['num_samples'], n_steps=p['n_steps'], topk=p['topk'],
                           var_scale=p['var_scale'], device=args.device, seed=p['seed'])
        native, success_criterion = evaluation_contract(cfg['environment'])
        world = swm.World(**native['world'], num_envs=len(tasks['pairs']),
                          max_episode_steps=2 * p['eval_budget'], image_shape=(224, 224))
        plan = {k: p[k] for k in ('horizon', 'receding_horizon', 'history_len', 'action_block')}
        policy = swm.policy.WorldModelPolicy(solver=solver, config=swm.PlanConfig(**plan),
                    process={'action': Normalizer(ck['normalization'])},
                    transform={'pixels': archive.raw_transform, 'goal': archive.raw_transform})
        world.set_policy(policy)
        dataset = swm.data.HDF5Dataset(path=data_path, keys_to_cache=['action'])
        write_json(out / 'tasks.json', tasks)
        write_json(out / 'runtime.json', runtime)
        episodes, starts = zip(*tasks['pairs'])
        start = time.monotonic()
        metrics = world.evaluate(dataset=dataset, episodes_idx=list(episodes), start_steps=list(starts),
                    goal_offset=p['goal_offset_steps'], eval_budget=p['eval_budget'],
                    reset_mode=p['reset_mode'], callables=native['callables'],
                    video=out / 'video' if args.video else None)
        successes = np.asarray(metrics['episode_successes'], dtype=bool)
        result = dict(scope='smoke' if args.smoke else 'formal',
                      success_count=int(successes.sum()), num_eval=len(successes),
                      success_rate=float(successes.mean() * 100), metrics=plain(metrics),
                      checkpoint_sha256=file_digest(frozen), source_sha256=source_fingerprint(),
                      config_sha256=ck['config_sha256'], evaluation=p,
                      checkpoint_format=ck['format'],
                      training_source_sha256=ck['source_sha256'],
                      training_runtime_sha256=ck['runtime']['sha256'],
                      evaluation_runtime_sha256=runtime['sha256'],
                      training_evaluation=deepcopy(cfg['evaluation']), evaluation_overrides=overrides,
                      evaluation_adapter_sha256=file_digest(Path(__file__)),
                      success_criterion=success_criterion,
                      seconds=time.monotonic() - start)
        write_json(out / 'success.json', result)
        write_json(out / 'status.json', dict(status='COMPLETE'))
        return result
    except Exception as exc:
        write_json(out / 'status.json', dict(status='FAILED', message=str(exc)))
        raise
    finally:
        if world is not None:
            close_world(world)
        if dataset is not None and dataset.h5_file is not None:
            dataset.h5_file.close()
