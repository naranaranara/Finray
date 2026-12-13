"""Self-describing local checkpoints, independent of original repositories."""
from pathlib import Path
import hashlib, json
import torch
from pgr.data.contracts import Normalization, SCHEMA_VERSION
from pgr.data.protocol import read, write
from pgr.data.sofa import file_hash
from pgr.models.factory import model_for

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


def code_state():
    files = {}
    for folder in ["src", "configs"]:
        for p in sorted((ROOT / folder).rglob("*")):
            if p.is_file() and p.suffix in (".py", ".json"):
                files[str(p.relative_to(ROOT))] = hashlib.sha256(p.read_bytes()).hexdigest()
    for name in ("train.py", "predict.py", "evaluate.py"):
        files[name] = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    return dict(
        version="0.1.0",
        sha256=digest,
        files=files,
    )


def save(path, model, normalization, config, optimizer=None, step=0):
    normalization.validate()
    if (normalization.input_schema != 'finray_sofa_surface_v1'
            or getattr(model, 'input_schema', None) != normalization.input_schema
            or model.model_config.get('object_pooling') != 'split_spatial_contact_v1'):
        raise ValueError('Checkpoint requires the Fin Ray surface schema and split spatial pooling')
    payload = dict(schema=SCHEMA_VERSION, model_config=model.model_config,
        output_mode=model.output_mode, normalization=[x.detach().cpu() for x in normalization.values],
        input_schema=normalization.input_schema, model_state=model.state_dict(),
        resolved_config=config, step=step, code=code_state(),
        optimizer_state=optimizer.state_dict() if optimizer else None)
    torch.save(payload, path)


def checkpoint(folder, update):
    return folder / f"update_{update:06d}.pt"


def freeze(folder, model, norm, config, optimizer, update, seconds):
    path = checkpoint(folder, update)
    if path.exists():
        raise FileExistsError(path)
    save(path, model, norm, config, optimizer, update)
    seal = dict(update=update, checkpoint_sha256=file_hash(path), seconds=seconds)
    write(path.with_suffix(".json"), seal)
    return seal


def restore(folder, update, device):
    path = checkpoint(folder, update)
    seal = read(path.with_suffix(".json"))
    assert file_hash(path) == seal["checkpoint_sha256"]
    payload = torch.load(path, map_location="cpu", weights_only=False)
    assert payload["step"] == update
    norm = Normalization(payload["normalization"], payload["input_schema"]).to(device, torch.float32)
    model = model_for(payload["resolved_config"], norm)
    assert payload["model_config"] == model.model_config
    model.load_state_dict(payload["model_state"])
    return model, norm, payload, seal
