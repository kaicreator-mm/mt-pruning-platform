"""CPU preflight of an arm against the real files, run before its first lease.

Read-only and without a GPU: the panel validates for the arm, the schedule builds, and the
start (the R5 checkpoint, or the verified checkpoint of an earlier segment) passes the
driver's own identity check. The frozen model is the one thing not rebuilt here, so the
identity saved in the R5 checkpoint stands in for it; everything else is the worker's code.

Usage: preflight.py --arm repeat --r5-batch r38-r5-b01-train-v8 --source-commit COMMIT
                    [--resume-from BATCH --resume-step 192] [--version 1]
"""
import argparse
import json
import os
import sys
from types import SimpleNamespace

os.environ['CUDA_VISIBLE_DEVICES'] = ''  # before torch: no CUDA context outside the lease
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import stage2_worker  # noqa: E402  (sets up the R5 path and the pinned bridge)


def preflight(args):
    import torch
    import b01_driver
    import b01_worker
    import stage2_driver
    report = {'status': 'PREFLIGHT_PASS', 'arm': args.arm, 'source_commit': args.source_commit}
    rows, preflight = stage2_worker.arm_rows(args)
    stage2_driver.validate_stage_rows(rows, args.arm)
    config = dict(stage2_driver.rung_config(args.r5_step) if args.arm == 'repeat'
                  else stage2_driver.STAGE)
    steps = config['initial_optimizer_steps']
    schedule = (stage2_driver.repeat_schedule(rows['train'], steps=steps, seed=config['seed'])
                if args.arm == 'repeat' else
                stage2_driver.stage_schedule(rows['train'], args.arm, steps=steps, seed=config['seed'],
                                             cap=config['max_row_repeats']))
    report.update(panel_sha256=preflight['panel_sha256'], rows={k: len(v) for k, v in rows.items()},
                  schedule=stage2_driver.schedule_summary(schedule))
    if args.arm == 'repeat':
        # The rung is the R5 schedule again, so the learning rate is R5's at every update.
        lr = b01_worker.LR
        report['r5_learning_rate_schedule'] = all(
            stage2_driver.stage_learning_rate(u, lr, steps, config['warmup_steps'],
                                              config['learning_rate_multiplier'])
            == b01_driver.learning_rate(u, lr) for u in range(1, steps + 1))

    start, _, _ = stage2_worker.r5_start(args)
    resume = stage2_worker.stage_resume(args) if args.resume_from else None
    source = resume or start
    identity = stage2_worker.torch_load(start['path'])['model_identity']
    _, _, loaded = stage2_driver.load_start(
        b01_worker.new_adapter('cpu'), source['path'], expected_sha256=source['sha256'],
        expected_step=source['step'], stage1_config_sha256=start['training_config_sha256'],
        # As run_stage loads it: a start is bound to the R5 panel it was trained on, a
        # segment checkpoint of a stage arm to the stage panel.
        stage1_dataset_sha256=(start['dataset_manifest_sha256'] if resume is None
                               else preflight['panel_sha256']),
        source_commit=args.source_commit,
        model_identity=identity, lr=b01_worker.LR, weight_decay=b01_worker.WEIGHT_DECAY,
        stage_arm=None if resume is None else args.arm, stage_config_sha256=b01_driver.digest(config),
        start_source_commit=start.get('source_commit'), start_stage_arm=start.get('stage_arm'))
    after = loaded['validation_result']['after']
    if any('weighted_nll' not in after['directions'][d] for d in stage2_driver.DIRECTIONS):
        raise RuntimeError('the checkpoint probe is not in the shape the driver compares')
    report.update(start_step=source['step'], start_sha256=source['sha256'][:12],
                  start_written_by=loaded['source_commit'][:8],
                  start_totals=dict(loaded['totals']),
                  model_identity_reduced=stage2_driver.stable_identity(identity) is not identity)

    # Generation loads what training wrote: every verified checkpoint of this arm and version.
    trained = stage2_worker.ROOT / stage2_worker.train_batch(args.arm, args.r5_step, args.version)
    if (trained / 'worker_receipt.json').is_file():
        receipt = json.loads((trained / 'worker_receipt.json').read_bytes())
        if (receipt.get('phase') != 'train' or receipt.get('arm') != args.arm
                or receipt.get('start_step') != args.r5_step):
            raise RuntimeError('the training batch on disk is not this arm from this start')
        report['checkpoints_for_generation'] = []
        for saved in receipt['checkpoints']:
            step = saved['step']
            _, record, state = stage2_worker.load_arm_checkpoint(
                SimpleNamespace(**dict(vars(args), step=step)))
            if not record['reload_verified'] or state['stage_arm'] != args.arm:
                raise RuntimeError('a checkpoint of this arm is not verified for generation')
            report['checkpoints_for_generation'].append([step, int(state['stage_updates'])])
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm', required=True, choices=stage2_worker.ARMS)
    parser.add_argument('--source-commit', required=True)
    parser.add_argument('--version', type=int, default=1, help='training batch version')
    parser.add_argument('--panel-version', type=int, default=1, help='frozen stage panel version')
    parser.add_argument('--r5-batch', default='')
    parser.add_argument('--r5-step', type=int, default=stage2_worker.START_STEP,
                        choices=stage2_worker.R5_STEPS)
    parser.add_argument('--resume-from', default='')
    parser.add_argument('--resume-step', type=int, default=192, choices=stage2_worker.RESUME_STEPS)
    args = parser.parse_args()
    print(json.dumps(preflight(args), sort_keys=True))


if __name__ == '__main__':
    main()
