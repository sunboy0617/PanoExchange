"""Prepared ERP triples; deterministic epoch augmentation for resumable training."""
import random
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from .common import read_jsonl,pano_prompt

class Stage1Dataset(Dataset):
    def __init__(self,manifest,width,height,seed=42,roll=True,caption_dropout=0,
                 shuffle=True):
        self.records=read_jsonl(manifest)
        if not self.records: raise ValueError(f'Empty prepared manifest: {manifest}')
        for row in self.records:
            for key in ['condition','inpaint_mask','target','caption','sample_id']:
                if key not in row: raise ValueError(f'Missing {key}: {row}')
            pano_prompt(row['caption'])
        self.width,self.height=width,height
        self.seed,self.roll,self.dropout,self.shuffle=seed,roll,caption_dropout,shuffle
        self.set_epoch(0)

    def set_epoch(self,epoch):
        self.epoch=epoch;self.order=list(range(len(self.records)))
        if self.shuffle: random.Random(self.seed+epoch).shuffle(self.order)

    def __len__(self):return len(self.records)

    def images(self,index):
        row=self.records[self.order[index]]
        with Image.open(row['condition']) as im: condition=im.convert('RGB')
        with Image.open(row['target']) as im: target=im.convert('RGB')
        with Image.open(row['inpaint_mask']) as im: mask=im.convert('L')
        if condition.size!=mask.size or condition.size!=target.size:
            raise ValueError(f'Unaligned dimensions: {row["sample_id"]}')
        if condition.width!=2*condition.height:raise ValueError('Not a complete 2:1 ERP.')
        shape=(self.width,self.height)
        condition=condition.resize(shape,Image.Resampling.LANCZOS)
        target=target.resize(shape,Image.Resampling.LANCZOS)
        mask=mask.resize(shape,Image.Resampling.NEAREST)
        mask=Image.fromarray((np.asarray(mask)>127).astype(np.uint8)*255)
        rng=random.Random(self.seed+self.epoch*1000003+index)
        shift=rng.randrange(self.width) if self.roll else 0
        if shift:
            condition=Image.fromarray(np.roll(np.asarray(condition),shift,axis=1))
            target=Image.fromarray(np.roll(np.asarray(target),shift,axis=1))
            mask=Image.fromarray(np.roll(np.asarray(mask),shift,axis=1))
        prompt=pano_prompt(row['caption'],row.get('back_prompt',''))
        if rng.random()<self.dropout:prompt=pano_prompt('A panoramic scene.')
        return row,condition,mask,target,prompt,shift

    def __getitem__(self,index):
        row,condition,mask,target,prompt,shift=self.images(index)
        def tensor(im):
            return torch.from_numpy(np.asarray(im,dtype=np.float32).copy()).permute(2,0,1)/127.5-1
        m=torch.from_numpy(np.asarray(mask,dtype=np.float32).copy())[None]/255
        if m.min()<0 or m.max()>1 or m.mean() in [0,1]:
            raise ValueError(f'Degenerate mask: {row["sample_id"]}')
        return dict(condition=tensor(condition),target=tensor(target),inpaint_mask=m,
                    prompt=prompt,sample_id=row['sample_id'],roll_pixels=shift)

