"""Explicit world-size migration for the non-sharded DDP training checkpoints."""
import json
import shutil
from pathlib import Path


def resume_position(state, world_size, batch_size, accumulation, loader_length,
                    allow_world_size_change=False):
    if state['batch_size'] != batch_size or state['accumulation'] != accumulation:
        raise ValueError('Resume requires unchanged per-device batch size and accumulation')
    changed = state['world_size'] != world_size
    if changed and not allow_world_size_change:
        raise ValueError('Exact resume requires unchanged world size; use --allow-resume-world-size-change')
    epoch, batch = state['epoch'], state['next_batch']
    replay = 0
    if changed:
        # SeedableRandomSampler retains the epoch permutation. BatchSamplerShard
        # partitions its consecutive batches among ranks. Round down so no
        # unseen samples are skipped (at most one new global batch is replayed).
        consumed = batch * state['world_size'] * batch_size
        batch, replay = divmod(consumed, world_size * batch_size)
    if batch >= loader_length:
        epoch, batch = epoch + 1, 0
    return epoch, batch, replay


def archive_resume_logs(out, archive, step):
    """Keep the old run intact in an archive; discard rolled-back JSONL suffix."""
    out, archive = Path(out), Path(archive)
    archive.mkdir(parents=True, exist_ok=False)
    for name in ('run_config.json', 'metrics.jsonl'):
        path = out/name
        if path.exists():
            shutil.copy2(path, archive/name)
    metrics = out/'metrics.jsonl'
    if metrics.exists():
        lines = metrics.read_text().splitlines(keepends=True)
        kept = []
        for line in lines:
            try:
                if json.loads(line)['step'] <= step:
                    kept.append(line)
            except (ValueError, KeyError):
                # Preserve interrupted/invalid final records in the archive.
                continue
        tmp = out/'metrics.resume.tmp'
        tmp.write_text(''.join(kept))
        tmp.replace(metrics)
    if (out/'tensorboard').exists():
        shutil.move(str(out/'tensorboard'), str(archive/'tensorboard'))
