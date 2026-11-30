"""Self-describing local checkpoints, independent of original repositories."""
from pathlib import Path
import hashlib, json, platform, sys
from importlib.metadata import version
import torch
from pgr.data.contracts import SCHEMA_VERSION, Normalization
from pgr.models.factory import create_model

ROOT = Path(__file__).resolve().parents[3]


def parameter_digest(model):
    """Deterministic tensor-only initialization audit, independent of file format."""
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        tensor = value.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str((tensor.dtype, tuple(tensor.shape))).encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def environment():
    return dict(
        python=sys.version,
        platform=platform.platform(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        cuda_available=torch.cuda.is_available(),
        packages={name: version(name) for name in ["numpy", "scipy", "torch-geometric"]},
        threads=torch.get_num_threads(),
    )


def code_state():
    files = {}
    for folder in ["src", "scripts", "configs"]:
        for p in sorted((ROOT / folder).rglob("*")):
            if p.is_file() and p.suffix in (".py", ".json"):
                files[str(p.relative_to(ROOT))] = hashlib.sha256(p.read_bytes()).hexdigest()
    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    return dict(
        version="0.1.0",
        working_tree="local generated files; no commit created",
        sha256=digest,
        files=files,
    )


def save(path, model, normalization, config, optimizer=None, step=0):
    normalization.validate()
    if (normalization.input_schema not in ('contact_prediction_v1', 'finray_sofa_surface_v1')
            or getattr(model, 'input_schema', None) != normalization.input_schema
            or model.model_config.get('object_pooling') not in ('split_spatial_contact_v1', 'spatial_pose_v1')):
        raise ValueError('Checkpoint requires a supported split GRIP or SOFA schema')
    payload = dict(schema=SCHEMA_VERSION, model_config=model.model_config,
        output_mode=model.output_mode, normalization=[x.detach().cpu() for x in normalization.values],
        input_schema=normalization.input_schema, model_state=model.state_dict(),
        resolved_config=config, step=step, code=code_state(),
        optimizer_state=optimizer.state_dict() if optimizer else None)
    torch.save(payload, path)


def load(path, device='cpu'):
    payload = torch.load(path, map_location=device)
    config = payload['model_config']
    if payload['schema'] != SCHEMA_VERSION or payload.get('input_schema') not in ('contact_prediction_v1', 'finray_sofa_surface_v1'):
        raise ValueError('Unsupported PGR checkpoint schema')
    if payload['output_mode'] != config.get('output_mode', 'incremental'):
        raise ValueError('Output mode mismatch')
    dtype = next(iter(payload['model_state'].values())).dtype
    norm = Normalization(payload['normalization'], payload['input_schema']).to(device, dtype)
    model = create_model(config, norm).to(device=device, dtype=dtype)
    model.load_state_dict(payload['model_state'])
    model.eval()
    return model, norm, payload
