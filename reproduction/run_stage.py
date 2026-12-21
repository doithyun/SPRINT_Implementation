"""Run official entry points unchanged, with persistent structured telemetry."""
import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time
import traceback


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
            stream.flush()
        return len(text)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['backbone', 'uncertainty', 'SPRINT'], required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('official_args', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required: select the Colab GPU kernel before running.')
    if 'T4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('This reproduction requires a T4 GPU.')
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'status.json').exists():
        raise FileExistsError(f'Existing run: {output}. Choose a new RUN_ID.')
    official = args.official_args
    if official[:1] == ['--']:
        official = official[1:]
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    sys.path.insert(0, str(root))
    entry = 'analysis/uncertainty.py' if args.stage == 'uncertainty' else 'main.py'
    sys.argv = [entry, *official]
    record = {'stage': args.stage, 'argv': sys.argv, 'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
              'torch': torch.__version__, 'cuda': torch.version.cuda,
              'gpu': torch.cuda.get_device_name(0), 'status': 'running',
              'source_sha256': {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in list(root.glob('*.py')) + list((root / 'model').glob('*.py'))
                                + list((root / 'analysis').glob('*.py')) + [root / 'run.sh', root / 'env.yml']},
              'training_epochs': [], 'evaluations': []}

    def save():
        # Drive-backed output: each completed evaluation/epoch survives runtime loss.
        (output / 'status.json').write_text(json.dumps(record, indent=2), encoding='utf-8')

    save()
    (output / 'pip-freeze.txt').write_text(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True), encoding='utf-8')
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    with (output / 'console.log').open('w', encoding='utf-8', buffering=1) as log:
        with contextlib.redirect_stdout(Tee(sys.stdout, log)), contextlib.redirect_stderr(Tee(sys.stderr, log)):
            try:
                if args.stage != 'uncertainty':
                    import main as training
                    original_epoch = training.train_epoch
                    original_eval = training.evaluate

                    def epoch(*a, **kw):
                        torch.cuda.synchronize()
                        epoch_start = time.monotonic()
                        losses = original_epoch(*a, **kw)
                        torch.cuda.synchronize()
                        record['training_epochs'].append({'epoch': len(record['training_epochs']) + 1, 'losses': losses,
                                                          'seconds': time.monotonic() - epoch_start})
                        save()
                        return losses

                    def evaluate(model, loader, *a, **kw):
                        metrics = original_eval(model, loader, *a, **kw)
                        role = 'train' if kw.get('training') else ('test' if loader is test_loader_ref[0] else 'validation')
                        record['evaluations'].append({'split': role, 'epoch': len(record['training_epochs']), 'metrics': metrics})
                        if role == 'validation' and metrics['H@20'] > record.get('best_validation_H@20', -float('inf')):
                            record['best_validation_H@20'] = metrics['H@20']
                            record['best_epoch'] = len(record['training_epochs'])
                            # Same strict improvement rule as official train_model.
                            # Persist best weights at every improvement, before final testing.
                            checkpoint_dir = Path(record['config']['ckpt_folder'])
                            checkpoint_dir.mkdir(parents=True, exist_ok=True)
                            checkpoint_path = checkpoint_dir / f"rs_{record['config']['random_seed']}.pth"
                            torch.save({'best_param': {k: v.detach().cpu() for k, v in model.state_dict().items()}}, checkpoint_path)
                            record['checkpoint'] = str(checkpoint_path)
                        save()
                        return metrics

                    test_loader_ref = [None]
                    original_loaders = training.create_dataloaders

                    def loaders(*a, **kw):
                        result = original_loaders(*a, **kw)
                        test_loader_ref[0] = result[2]
                        return result

                    training.train_epoch = epoch
                    training.evaluate = evaluate
                    training.create_dataloaders = loaders
                    config = training.configure_args(training.parse_args())
                    record['config'] = vars(config)
                    if args.stage == 'SPRINT':
                        import load_method as methods
                        checkpoint = root / f'ckpt/backbone/{config.data}/{config.backbone}/rs_{config.random_seed}.pth'
                        assert checkpoint.is_file(), f'Missing exact-seed warmup: {checkpoint}'
                        original_warmup = methods.load_warmup_backbone

                        def strict_warmup(backbone, config):
                            weights = torch.load(checkpoint, map_location='cpu', weights_only=True)['best_param']
                            backbone.load_state_dict(weights, strict=True)
                            original_warmup(backbone, config)

                        methods.load_warmup_backbone = strict_warmup
                    save()
                    training.main(config)
                else:
                    # Keep official uncertainty behavior (including training mode).
                    runpy.run_path(str(root / entry), run_name='__main__')
                record['status'] = 'complete'
            except BaseException:
                record['status'] = 'failed'
                record['error'] = traceback.format_exc()
                raise
            finally:
                record['wall_seconds'] = time.monotonic() - start
                record['training_seconds'] = sum(e['seconds'] for e in record['training_epochs'])
                record['peak_allocated_mib'] = torch.cuda.max_memory_allocated() / 2**20
                record['peak_reserved_mib'] = torch.cuda.max_memory_reserved() / 2**20
                save()


if __name__ == '__main__':
    main()
