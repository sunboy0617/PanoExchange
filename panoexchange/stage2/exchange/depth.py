"""Isolated DA3 adapter; no mutation of the vendor or MoVerse modules."""
import sys
from pathlib import Path
import numpy as np

class DepthBackend:
    def __init__(self,config):
        self.config=config
        sys.path.insert(0,str(Path(config['da3_source']).resolve()))
        from depth_anything_3.api import DepthAnything3
        class MetricDA3(DepthAnything3):
            # Two-center Umeyama alignment is rank-degenerate. Keep the processed,
            # supplied intrinsics, and retain the nested metric model's depth scale.
            def _align_to_input_extrinsics_intrinsics(self,extrinsics,intrinsics,prediction,*args,**kwargs):
                if intrinsics is not None:
                    prediction.intrinsics=intrinsics.numpy() if hasattr(intrinsics,'numpy') else np.asarray(intrinsics)
                return prediction
        self.model=MetricDA3.from_pretrained(config['da3_model']).to(config.get('depth_device','cuda')).eval()
        if not isinstance(self.model,MetricDA3):raise RuntimeError('DA3 loader did not preserve adapter subclass')

    def predict(self,views,joint_pair=False):
        extrinsics=None
        if joint_pair:
            if len(views)==2:
                p0,p1=(v['pose'] for v in views)
                rel=np.linalg.inv(p0)@p1; baseline=np.linalg.norm(rel[:3,3])
                if baseline>1e-6:
                    rel[:3,3]*=.1/baseline
                    extrinsics=np.linalg.inv(np.stack((np.eye(4),rel)))
            else:
                if len(views)<2:raise ValueError('Need at least two views')
                poses=np.stack([v['pose'] for v in views]);rel=np.linalg.inv(poses[0])@poses
                baseline=np.linalg.norm(rel[1,:3,3])
                if baseline<=1e-6:raise ValueError('Degenerate A/B baseline')
                rel[:,:3,3]*=.1/baseline
                extrinsics=np.linalg.inv(rel)
        pred=self.model.inference([v['rgb'] for v in views],extrinsics=extrinsics,
            intrinsics=np.stack([v['K'] for v in views]),align_to_input_ext_scale=False,
            process_res=int(self.config['process_res']),process_res_method='upper_bound_resize',export_dir=None)
        if not bool(getattr(pred,'is_metric',False)):
            raise ValueError('Expected nested metric DA3 output; refusing unscaled relative depth')
        import cv2
        result=[]
        for i,v in enumerate(views):
            depth=np.asarray(pred.depth[i],np.float32);h,w=depth.shape
            rgb=np.asarray(pred.processed_images[i],np.uint8)
            if rgb.shape[:2]!=(h,w):rgb=cv2.resize(rgb,(w,h),interpolation=cv2.INTER_AREA)
            raw_conf=np.asarray(pred.conf[i],np.float32) if pred.conf is not None else np.ones_like(depth)
            sky=np.asarray(pred.sky[i],np.float32) if getattr(pred,'sky',None) is not None else np.zeros_like(depth)
            raw_conf=cv2.resize(raw_conf,(w,h));sky=cv2.resize(sky,(w,h))
            valid=np.isfinite(depth)&(depth>0)&np.isfinite(raw_conf)&(sky<float(self.config['sky_threshold']))
            if not valid.any():raise ValueError(f'No valid depth: {v["name"]}')
            threshold=np.percentile(raw_conf[valid],float(self.config['confidence_percentile']))
            valid &= raw_conf>=threshold
            high=np.percentile(raw_conf[valid],95)
            confidence=np.clip(raw_conf/max(float(high),1e-8),.05,1)
            result.append({**v,'rgb':rgb,'depth':depth,'confidence':confidence.astype(np.float32),
                           'valid':valid,'K':np.asarray(pred.intrinsics[i],np.float32)})
        return result

