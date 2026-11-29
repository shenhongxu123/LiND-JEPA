"""Strict loading of current LiND-JEPA checkpoints."""
import torch
from .io import digest
from .models import build_model

FORMAT = 'lind_jepa_checkpoint'


def read_checkpoint(path, *, require_complete=True):
    """Load trusted local PyTorch training archives, including RNG/optimizer metadata."""
    ck = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
    if ck.get('format') != FORMAT:
        raise ValueError(f'Unsupported checkpoint format; expected {FORMAT}. Retrain with the current code.')
    if ck['config'].get('schema') != 'lind_jepa':
        raise ValueError('Unsupported configuration schema; expected lind_jepa')
    if digest(ck['config']) != ck['config_sha256']:
        raise ValueError('Checkpoint configuration digest differs')
    training = ck['training']
    if training['complete'] and training['steps'] != training['total_steps']:
        raise ValueError('Complete checkpoint does not contain the full training schedule')
    if require_complete and not training['complete']:
        raise ValueError('Partial checkpoint requires require_complete=False')
    return ck


def load_checkpoint(path, device='cpu', *, require_complete=True):
    ck = read_checkpoint(path, require_complete=require_complete)
    model = build_model(ck['config'], ck['action_dim'])
    model.load_state_dict(ck['model'], strict=True)
    return model.to(device), ck


def inspect_checkpoint(path):
    model, ck = load_checkpoint(path, require_complete=False)
    return dict(format=ck['format'], environment=ck['config']['environment'],
                linear_dim=model.linear_dim, nonlinear_dim=model.latent_dim-model.linear_dim,
                transformer_hidden_dim=model.nonlinear_predictor.hidden_dim,
                prediction_head_input_dim=model.nonlinear_predictor.pred_proj.net[0].in_features,
                action_dim=ck['action_dim'], training=ck['training'],
                strict_state_dict=True, parameters=sum(p.numel() for p in model.parameters()))
