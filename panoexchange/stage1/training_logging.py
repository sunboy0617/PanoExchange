"""Main-process-only scalar/image logging shared by training and standalone eval."""
import json
import math
from pathlib import Path


class RunLogger:
    def __init__(self, output_dir, report_to='tensorboard', logging_dir=None,
                 run_name=None, wandb_project='moverse-stage1', wandb_mode='offline', config=None):
        self.writer = None
        self.run = None
        self.output = Path(output_dir)
        backends = set(report_to.split(',')) - {'none', ''}
        if backends - {'tensorboard', 'wandb'}:
            raise ValueError('report-to: tensorboard, wandb, tensorboard,wandb, or none')
        if 'tensorboard' in backends:
            from torch.utils.tensorboard import SummaryWriter
            directory = Path(logging_dir) if logging_dir else self.output / 'tensorboard'
            has_history = directory.exists() and any(directory.glob('events.out.tfevents.*'))
            self.writer = SummaryWriter(str(directory), flush_secs=20)
            # Preserve pre-instrumentation scalar history when resuming an existing run.
            history = self.output / 'metrics.jsonl'
            if not has_history and history.exists():
                for line in history.read_text().splitlines():
                    try:
                        row = json.loads(line)
                        for source, tag in [('loss', 'train/loss'), ('lr', 'train/lr')]:
                            if source in row:
                                self.writer.add_scalar(tag, row[source], row['step'])
                    except (ValueError, KeyError, TypeError):
                        continue
                self.writer.flush()
            print(f'[Logging] TensorBoard: {directory}', flush=True)
        if 'wandb' in backends:
            import wandb
            self.output.mkdir(parents=True, exist_ok=True)
            id_file = self.output / 'wandb_run_id.txt'
            run_id = id_file.read_text().strip() if id_file.exists() else wandb.util.generate_id()
            self.run = wandb.init(project=wandb_project, name=run_name or self.output.name,
                id=run_id, resume='allow' if wandb_mode == 'online' else None,
                mode=wandb_mode, dir=str(self.output), config=config)
            id_file.write_text(run_id)
            self.run.define_metric('global_step')
            self.run.define_metric('train/*', step_metric='global_step')
            self.run.define_metric('eval/*', step_metric='global_step')

    def scalars(self, values, step):
        values = {k: float(v) for k, v in values.items()
                  if v is not None and math.isfinite(float(v))}
        if self.writer:
            for key, value in values.items():
                self.writer.add_scalar(key, value, step)
        if self.run:
            self.run.log(dict(values, global_step=step))

    def evaluation(self, reports, output_dir, step, label='tuned', max_images=4):
        import numpy as np
        from PIL import Image
        keys = ['known_rgb_mae_vs_condition', 'unknown_rgb_mae_vs_gt',
                'seam_jump', 'boundary_jump', 'known_fraction']
        values = {}
        for key in keys:
            valid = [r[key] for r in reports if r.get(key) is not None and math.isfinite(r[key])]
            if valid:
                values[f'eval/{label}/{key}'] = sum(valid) / len(valid)
        values[f'eval/{label}/num_samples'] = len(reports)
        self.scalars(values, step)
        if not self.writer and not self.run:
            return
        for index, report in enumerate(reports[:max_images]):
            path = Path(output_dir) / report['sample_id'] / f'{label}_overview.png'
            with Image.open(path) as img:
                img = img.convert('RGB')
                img.thumbnail((640, 1800))
                if self.writer:
                    self.writer.add_image(f'eval/{label}/sample_{index}', np.asarray(img),
                                          step, dataformats='HWC')
                if self.run:
                    import wandb
                    self.run.log({f'eval/{label}/sample_{index}': wandb.Image(img,
                        caption=report['sample_id']), 'global_step': step})
        if self.writer:
            self.writer.flush()

    def close(self):
        if self.writer:
            self.writer.close()
        if self.run:
            self.run.finish()
