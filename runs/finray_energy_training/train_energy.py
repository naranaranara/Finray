"""Explicit TRAIN calibration and training entry point for the frozen energy comparison."""

import argparse
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parent
sys.path[:0] = [str(OUT.parent.parent / 'src'), str(OUT.parent / 'finray_lift_decomposition')]
from energy_fast import PhysicsLoss
import run as base
from pgr.data.sofa import LazyFrames

PROTOCOL = OUT / 'protocol.json'
PROTOCOL_SHA256 = '4c07b3097fd73de2be596ef7b07ed0156628f5105c4196ce4b7a78cdbe825958'
CHECKPOINTS = (4200, 14000, 28000, 42000)
DEVICE = 'cuda:0'


def plan_for(seed):
    plan = base.schedule(dict(base.SPLITS, seed=seed, updates=base.INITIAL))
    if seed == 11 and plan != base.read(base.DIRECT / 'training_plan.json')['rows']:
        raise ValueError('The seed 11 query order differs from the frozen plan')
    return plan


def verify_pgr_config(config):
    expected = dict(lambda_position=3., lambda_prg=.5, closing_weight=1., learning_rate=1e-4, gradient_clip=1.)
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError('The source PGR configuration does not match the frozen study')


def keep_plan_on_device(cases, plan):
    """Cache the same fixed targets and reference geometry across repeated cycles."""
    counts = Counter(row['case'] for row in plan)
    bytes_needed = 0
    for cid, count in counts.items():
        problem = cases[cid].problem
        n = len(problem.X)
        k = 2 * len(problem.contact_context['directed_pairs'])
        scalar = problem.X.element_size()
        # Anchor and target XYZ plus per-pair offsets, weights, gaps, normals, radii and validity.
        bytes_needed += count * n * (6 * scalar + k * (3 * 8 + 8 * scalar + 1))
    available, _ = torch.cuda.mem_get_info()
    if bytes_needed > available // 3:
        return dict(device_resident=False, estimated_bytes=bytes_needed)
    for cid, count in counts.items():
        case = cases[cid]
        case.references.capacity = count
        case.references.host = None
        case.targets = LazyFrames(len(case.targets), lru_cache(maxsize=count)(case.targets.__getitem__))
    return dict(device_resident=True, estimated_bytes=bytes_needed)


class EnergyQueries:
    def __init__(self, cases, queries, settings):
        self.loss = PhysicsLoss(cases, DEVICE, d0=settings['d0_m'],
                                stiffness=settings['penalty_stiffness_N_per_m_per_node'])
        self.queries = queries
        self.offsets = {
            cid: query.problem.X[query.sphere].double().mean(0)
            - query.problem.contact_context['sphere_reference_center_m']
            for cid, query in queries.items()
        }

    def __call__(self, point, cid, index):
        query = self.queries[cid]
        center = point.q.detach()[query.sphere].double().mean(0) - point.object_rotation.detach() @ self.offsets[cid]
        return self.loss(point.q, query.delta[index], center.to(point.q), query.raw[index, 18])


def grad_norm(loss, parameters, *, retain_graph=False):
    values = torch.autograd.grad(loss, parameters, retain_graph=retain_graph, allow_unused=True)
    return torch.linalg.vector_norm(torch.stack([v.norm() for v in values if v is not None]))


def calibrate(settings):
    destination = OUT / 'lambda_E.json'
    if destination.exists():
        raise FileExistsError(destination)
    model, norm, payload, seal = base.restore(base.run_folder('output', 11), 4200, DEVICE)
    config = payload['resolved_config']
    verify_pgr_config(config)
    cases, audit = base.load_cases('train', DEVICE)
    queries = base.make_queries(cases, 'output', norm)
    energy = EnergyQueries(cases, queries, settings)
    model.train()
    parameters = tuple(model.parameters())
    ratios = []
    for row in plan_for(11)[:100]:
        cid, index = row['case'], row['query']
        point = queries[cid].predict(model, norm, index)
        pgr_loss, _ = base.loss_for_endpoint(point, cases[cid], norm, index, config)
        pgr_norm = float(grad_norm(pgr_loss, parameters, retain_graph=True))
        physics_norm = float(grad_norm(energy(point, cid, index), parameters))
        if pgr_norm <= 0 or not np.isfinite([pgr_norm, physics_norm]).all():
            raise FloatingPointError('Invalid TRAIN gradient ratio')
        ratios.append(dict(**row, pgr_norm=pgr_norm, energy_norm=physics_norm, ratio=physics_norm / pgr_norm))
    median = float(np.median([row['ratio'] for row in ratios]))
    if not np.isfinite(median) or median <= 0:
        raise FloatingPointError('Cannot calibrate a nonpositive median gradient ratio')
    base.write(destination, dict(protocol_sha256=PROTOCOL_SHA256, checkpoint_sha256=seal['checkpoint_sha256'],
                                 input_audit=audit, split='train', median=median, lambda_E=.1 / median, rows=ratios))
    print('TRAIN lambda_E', .1 / median, flush=True)


def train(arm, seed, settings):
    if arm == 'A' and seed == 11:
        print('Reuse the frozen A seed 11 result in runs/finray_lift_decomposition_long/output_s11.')
        return
    start = 4200 if arm == 'A' else 0
    dest = OUT / f'{arm}_s{seed}'
    if dest.exists():
        raise FileExistsError(dest)
    weight = None
    if arm == 'B':
        calibration = base.read(OUT / 'lambda_E.json')
        source_seal = base.read(base.checkpoint(base.run_folder('output', 11), 4200).with_suffix('.json'))
        if (calibration['protocol_sha256'] != PROTOCOL_SHA256 or calibration['split'] != 'train'
                or calibration['checkpoint_sha256'] != source_seal['checkpoint_sha256']
                or [(r['case'], r['query']) for r in calibration['rows']]
                != [(r['case'], r['query']) for r in plan_for(11)[:100]]):
            raise ValueError('Stored lambda_E does not match the frozen TRAIN calibration')
        weight = calibration['lambda_E']
        if not np.isfinite(weight) or weight <= 0 or weight != .1 / calibration['median']:
            raise ValueError('Invalid frozen lambda_E')
    model, norm, payload, seal = base.restore(base.run_folder('output', seed), start, DEVICE)
    config = payload['resolved_config']
    verify_pgr_config(config)
    if arm == 'B' and base.parameter_digest(model) != base.read(base.run_folder('output', seed) / 'setup.json')['initial_digest']:
        raise ValueError('B initialization does not match the paired A initialization')
    optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'])
    optimizer.load_state_dict(payload['optimizer_state'])
    expected_steps = {start} if start else set()
    if {int(item['step']) for item in optimizer.state.values()} != expected_steps:
        raise ValueError('Unexpected initial Adam step')
    cases, audit = base.load_cases('train', DEVICE)
    queries = base.make_queries(cases, 'output', norm)
    plan = plan_for(seed)
    energy = None if weight is None else EnergyQueries(cases, queries, settings)
    cache = keep_plan_on_device(cases, plan)

    dest.mkdir(exist_ok=False)
    base.write(dest / 'setup.json', dict(arm=arm, seed=seed, start=start, lambda_E=weight, input_audit=audit, cache=cache,
        protocol_sha256=PROTOCOL_SHA256, source_checkpoint_sha256=seal['checkpoint_sha256'],
        base_code_sha256=base.file_hash(Path(base.__file__)), training_code_sha256=base.file_hash(Path(__file__)),
        energy_code_sha256=base.file_hash(OUT / 'energy_fast.py')))
    begin = perf_counter()
    model.train()
    with (dest / 'training.jsonl').open('x', encoding='utf-8') as stream:
        for update in range(start + 1, CHECKPOINTS[-1] + 1):
            row = plan[(update - 1) % len(plan)]
            cid, index = row['case'], row['query']
            optimizer.zero_grad(set_to_none=True)
            point = queries[cid].predict(model, norm, index)
            loss, values = base.loss_for_endpoint(point, cases[cid], norm, index, config)
            if energy is not None:
                loss = loss + weight * energy(point, cid, index)
            loss.backward()
            gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), config['gradient_clip'], error_if_nonfinite=False)
            loss_value, position, norm_value = torch.stack((loss.detach(), values['base_position_loss'], gradient)).tolist()
            if not np.isfinite([loss_value, position, norm_value]).all():
                raise FloatingPointError(f'Nonfinite loss or gradient at update {update}')
            optimizer.step()
            stream.write(json.dumps(dict(update=update, **row, loss=loss_value, position=position, grad=norm_value),
                                    allow_nan=False) + '\n')
            if update in CHECKPOINTS:
                stream.flush()
                if {int(item['step']) for item in optimizer.state.values()} != {update}:
                    raise ValueError('Adam step does not match the checkpoint')
                base.freeze(dest, model, norm, config, optimizer, update, perf_counter() - begin)
                fit = base.train_hold(model, queries, norm)
                base.write(dest / f'train_fit_{update:06d}.json', fit)
                print(arm, seed, update, 'TRAIN', fit['matches'], fit['hold_height_mae_mm'], flush=True)
                model.train()
            elif update % 1000 == 0:
                print(arm, seed, update, f'{perf_counter() - begin:.1f}s', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='mode', required=True)
    commands.add_parser('calibrate', help='Freeze lambda_E on the first 100 TRAIN queries')
    training = commands.add_parser('train', help='Run one frozen TRAIN arm')
    training.add_argument('--arm', choices=('A', 'B'), required=True)
    training.add_argument('--seed', type=int, choices=(11, 23, 47), required=True)
    args = parser.parse_args()
    if base.file_hash(PROTOCOL) != PROTOCOL_SHA256 or base.INITIAL != 1400:
        raise ValueError('The frozen protocol or query cycle has changed')
    if torch.cuda.device_count() != 1:
        raise ValueError('Expose one GPU for this experimental worker')
    torch.set_num_threads(2)
    with threadpool_limits(limits=1):
        settings = base.read(PROTOCOL)['fixed_settings']
        if args.mode == 'calibrate':
            calibrate(settings)
        else:
            train(args.arm, args.seed, settings)
