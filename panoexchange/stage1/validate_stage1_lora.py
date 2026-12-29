"""Fixed-input baseline/tuned validation; keep raw and composited outputs separate."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from .common import load_config,make_pipeline
from .stage1_dataset import Stage1Dataset

def metrics(result,condition,target,mask):
    r,c,t=np.asarray(result).astype(float),np.asarray(condition).astype(float),np.asarray(target).astype(float)
    unknown=np.asarray(mask)>127;known=~unknown
    horizontal=unknown!=np.roll(unknown,1,axis=1)
    vertical=unknown[1:]!=unknown[:-1]
    jumps=[]
    if horizontal.any():jumps.append(np.abs(r-np.roll(r,1,axis=1))[horizontal].mean())
    if vertical.any():jumps.append(np.abs(r[1:]-r[:-1])[vertical].mean())
    return dict(known_rgb_mae_vs_condition=float(np.abs(r-c)[known].mean()) if known.any() else None,
        unknown_rgb_mae_vs_gt=float(np.abs(r-t)[unknown].mean()) if unknown.any() else None,
        seam_jump=float(np.abs(r[:,0]-r[:,-1]).mean()),
        boundary_jump=float(np.mean(jumps)) if jumps else None,known_fraction=float(known.mean()))

def generate(pipe,condition,mask,prompt,cfg,seed):
    import torch
    val=cfg['validation'];h,w=cfg['resolution']['height'],cfg['resolution']['width']
    with torch.no_grad():
        return pipe(prompt=prompt,image=condition,mask_image=mask,height=h,width=w,
            guidance_scale=val['guidance'],num_inference_steps=val['steps'],
            max_sequence_length=cfg['data'].get('max_sequence_length',512),
            generator=torch.Generator(device=pipe._execution_device).manual_seed(seed)).images[0]

def montage(panels,path):
    width=960;height=480;strip=36
    out=Image.new('RGB',(width,(height+strip)*len(panels)),'white');draw=ImageDraw.Draw(out)
    for i,(title,img) in enumerate(panels):
        y=i*(height+strip);draw.text((12,y+10),title,fill='black')
        out.paste(img.convert('RGB').resize((width,height)),(0,y+strip))
    out.save(path)

def evaluate_pipeline(pipe,cfg,manifest,output_dir,label='tuned',limit=None):
    h,w=cfg['resolution']['height'],cfg['resolution']['width']
    dataset=Stage1Dataset(manifest,w,h,roll=False,shuffle=False)
    output=Path(output_dir);output.mkdir(parents=True,exist_ok=True)
    previous=pipe.transformer.training;pipe.transformer.eval();reports=[]
    try:
        for index in range(min(len(dataset),limit or len(dataset))):
            row,condition,mask,target,prompt,_=dataset.images(index)
            path=output/row['sample_id'];path.mkdir(parents=True,exist_ok=True)
            seed=cfg['validation']['seed']
            result=generate(pipe,condition,mask,prompt,cfg,seed)
            composite=Image.composite(result,condition,mask)
            condition.save(path/'condition.png');mask.save(path/'inpaint_mask.png');target.save(path/'target.png')
            result.save(path/f'{label}_raw.png');composite.save(path/f'{label}_composited.png')
            report=dict(sample_id=row['sample_id'],prompt=prompt,seed=seed,label=label,
                **metrics(result,condition,target,mask),camera_baseline_m=row.get('camera_baseline_m'),
                yaw_difference_deg=row.get('yaw_difference_deg'))
            (path/f'{label}.json').write_text(json.dumps(report,indent=2));reports.append(report)
            montage([('Condition',condition),('Inpaint mask: white unknown',mask),
                (f'{label} raw',result),(f'{label} composited',composite),('GT reference',target)],path/f'{label}_overview.png')
    finally:pipe.transformer.train(previous)
    (output/f'{label}_metrics.json').write_text(json.dumps(reports,indent=2))
    # Group by coverage, baseline and yaw; empty groups remain absent rather than reporting zero.
    summaries={}
    for field,bounds in [('known_fraction',[.05,.15,.3]),('camera_baseline_m',[2,5,10]),('yaw_difference_deg',[30,60,120])]:
        bins={}
        for row in reports:
            value=row.get(field)
            if value is None:continue
            bucket=sum(value>=bound for bound in bounds)
            bins.setdefault(str(bucket),[]).append(row)
        summaries[field]={'bounds':bounds,'bins':{key:dict(count=len(values),
            unknown_rgb_mae_vs_gt=float(np.mean([v['unknown_rgb_mae_vs_gt'] for v in values
                                                if v['unknown_rgb_mae_vs_gt'] is not None])))
            for key,values in bins.items()}}
    (output/f'{label}_buckets.json').write_text(json.dumps(summaries,indent=2))
    return reports

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',required=True);p.add_argument('--adapter')
    p.add_argument('--manifest');p.add_argument('--output-dir',required=True)
    p.add_argument('--limit',type=int);p.add_argument('--baseline-only',action='store_true')
    p.add_argument('--report-to',default='none',choices=['none','tensorboard','wandb','tensorboard,wandb'])
    p.add_argument('--logging-dir');p.add_argument('--global-step',type=int,default=0)
    p.add_argument('--run-name');p.add_argument('--wandb-project',default='moverse-stage1')
    p.add_argument('--wandb-mode',choices=['offline','online','disabled'],default='offline')
    a=p.parse_args();cfg=load_config(a.config);manifest=a.manifest or cfg['val_manifest']
    if not a.adapter and not a.baseline_only:p.error('Supply --adapter, or --baseline-only.')
    from .training_logging import RunLogger
    logger=RunLogger(a.output_dir,a.report_to,a.logging_dir,a.run_name,a.wandb_project,a.wandb_mode,cfg)
    import torch
    pipe=make_pipeline(cfg,device='cuda')
    reports=evaluate_pipeline(pipe,cfg,manifest,a.output_dir,'baseline',a.limit)
    logger.evaluation(reports,a.output_dir,a.global_step,'baseline')
    if a.adapter:
        pipe.load_lora_weights(a.adapter,adapter_name='two_view')
        reports=evaluate_pipeline(pipe,cfg,manifest,a.output_dir,'tuned',a.limit)
        logger.evaluation(reports,a.output_dir,a.global_step,'tuned')
        dataset=Stage1Dataset(manifest,cfg['resolution']['width'],cfg['resolution']['height'],roll=False,shuffle=False)
        for i in range(min(len(dataset),a.limit or len(dataset))):
            row,c,m,t,_,_=dataset.images(i);folder=Path(a.output_dir)/row['sample_id']
            montage([('Condition',c),('Mask',m),('Baseline raw',Image.open(folder/'baseline_raw.png')),
                ('Tuned raw',Image.open(folder/'tuned_raw.png')),
                ('Baseline composited',Image.open(folder/'baseline_composited.png')),
                ('Tuned composited',Image.open(folder/'tuned_composited.png')),('GT reference',t)],folder/'comparison.png')
    logger.close()

if __name__=='__main__':main()
