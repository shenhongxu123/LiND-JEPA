"""CLI with runtime setup before torch and simulator imports."""
from .runtime import bootstrap
bootstrap()
import argparse
import json
from .config import ENVS, resolve


def parser():
    p = argparse.ArgumentParser(description='LiNDJEPA training and original CEM evaluation')
    sub = p.add_subparsers(dest='command', required=True)
    doctor = sub.add_parser('doctor', help='Check reference package versions')
    doctor.add_argument('--simulator', action='store_true')
    doctor.add_argument('--strict', action='store_true')
    def model_args(q):
        q.add_argument('--env', choices=ENVS, required=True)
        q.add_argument('--seed', type=int, default=0)
        q.add_argument('--data-root')
    model_args(sub.add_parser('config', help='Print the resolved configuration'))
    t = sub.add_parser('train', help='Train from scratch or resume a LiNDJEPA checkpoint')
    model_args(t)
    t.add_argument('--device', default='cuda')
    t.add_argument('--output')
    t.add_argument('--resume')
    t.add_argument('--workers', type=int)
    t.add_argument('--save-every', type=int, default=1000)
    t.add_argument('--max-steps', type=int)
    t.add_argument('--max-episodes', type=int)
    t.add_argument('--val-batches', type=int)
    cache = sub.add_parser('cache', help='Build or verify lossless NVMe pixel caches')
    cache.add_argument('--env', choices=ENVS, nargs='+', default=list(ENVS))
    cache.add_argument('--data-root')
    cache.add_argument('--cache-root', default='.cache/lind-jepa/pixels')
    check = sub.add_parser('inspect-checkpoint', help='Strictly load a current LiND-JEPA checkpoint on CPU')
    check.add_argument('--checkpoint', required=True)
    q = sub.add_parser('plan', help='Evaluate with the original CEM solver')
    q.add_argument('--checkpoint', required=True)
    q.add_argument('--device', default='cuda')
    q.add_argument('--output')
    q.add_argument('--data-root')
    q.add_argument('--tasks')
    q.add_argument('--goal-offset', dest='goal_offset_steps', type=int,
                   help='Override evaluation goal distance without changing checkpoint configuration')
    q.add_argument('--eval-budget', type=int,
                   help='Rollout step budget; defaults to 200 for goal offset 100, otherwise checkpoint setting')
    q.add_argument('--smoke', action='store_true')
    q.add_argument('--allow-partial', action='store_true')
    q.add_argument('--video', action='store_true')
    return p


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    for name in ('save_every', 'max_steps', 'max_episodes', 'val_batches', 'goal_offset_steps', 'eval_budget'):
        value = getattr(args, name, None)
        if value is not None and value < 1:
            p.error(f'--{name.replace("_", "-")} must be positive')
    if getattr(args, 'workers', None) is not None and args.workers < 0:
        p.error('--workers must be nonnegative')
    if args.command == 'config':
        result = resolve(args.env, seed=args.seed, data_root=args.data_root)
    elif args.command == 'inspect-checkpoint':
        from .checkpoint import inspect_checkpoint
        result = inspect_checkpoint(args.checkpoint)
    elif args.command == 'doctor':
        from .runtime import validate
        result = validate(simulator=args.simulator, strict=args.strict)
    elif args.command == 'train':
        from .train import run
        result = run(args)
    elif args.command == 'cache':
        from .cache import run
        result = run(args)
    else:
        from .planning import run
        result = run(args)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
