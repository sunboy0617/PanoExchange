"""Offline, first-frame-only surface geometry. No depth from future frames."""
import numpy as np
from .common import STREAMS, DIRECTIONS

def numpy(x):
    return x.detach().cpu().numpy() if hasattr(x,'detach') else np.asarray(x)

def reference_cameras(record):
    ref=np.linalg.inv(numpy(record['streams']['pano']['c2w'])[0]).astype(np.float64)
    out={}
    for k in STREAMS:
        s=record['streams'][k]
        out[k]={'c2w':ref@numpy(s['c2w']).astype(np.float64),'image_hw':tuple(s['image_hw']),
                'grid_hw':tuple(int(v)//2 for v in s['latent_shape'][-2:])}
        if k!='pano':out[k]['K']=numpy(s['K']).astype(np.float64)
    return out

def pixel_rays(camera,kind,frame,uv):
    uv=np.asarray(uv,dtype=np.float64)
    if kind=='pano':
        h,w=camera['image_hw']; lon=uv[...,0]/w*2*np.pi-np.pi; lat=np.pi/2-uv[...,1]/h*np.pi
        d=np.stack((-np.cos(lat)*np.cos(lon),-np.cos(lat)*np.sin(lon),-np.sin(lat)),-1)
    else:
        k=camera['K']; k=k[frame] if k.ndim==3 else k
        d=np.concatenate((uv,np.ones((*uv.shape[:-1],1))),-1)@np.linalg.inv(k).T
    pose=camera['c2w'][frame]
    d=d@pose[:3,:3].T; d/=np.maximum(np.linalg.norm(d,axis=-1,keepdims=True),1e-12)
    origin=np.broadcast_to(pose[:3,3],d.shape)
    return np.concatenate((origin,d),-1).astype(np.float32)

def project(camera,kind,frame,points):
    pose=camera['c2w'][frame]
    local=(points-pose[:3,3])@pose[:3,:3]
    dist=np.linalg.norm(local,axis=-1)
    valid=np.isfinite(local).all(-1)&(dist>1e-6)
    h,w=camera['image_hw']
    if kind=='pano':
        lon=np.arctan2(-local[...,1],-local[...,0])
        lat=np.arctan2(-local[...,2],np.linalg.norm(local[...,:2],axis=-1))
        uv=np.stack(((lon/(2*np.pi)+.5)*w,(.5-lat/np.pi)*h),-1)
    else:
        k=camera['K']; k=k[frame] if k.ndim==3 else k
        p=local@k.T; uv=p[...,:2]/np.maximum(p[...,2:],1e-8)
        valid &= (local[...,2]>1e-6)&(uv[...,0]>=0)&(uv[...,0]<w)&(uv[...,1]>=0)&(uv[...,1]<h)
    return uv,dist,valid

def cube_views(rgb,pano_pose,size=384,fov_deg=100.):
    """Six overlapping pinhole images, all at the original panorama center."""
    import cv2
    h,w=rgb.shape[:2]; f=size/(2*np.tan(np.deg2rad(fov_deg)/2))
    K=np.array([[f,0,(size-1)/2],[0,f,(size-1)/2],[0,0,1]],np.float32)
    yy,xx=np.indices((size,size)); d=np.stack(((xx-K[0,2])/f,(yy-K[1,2])/f,np.ones_like(xx)),-1)
    views=[]
    for index,forward in enumerate(([-1,0,0],[0,-1,0],[1,0,0],[0,1,0],[0,0,-1],[0,0,1])):
        forward=np.array(forward,dtype=float)
        down=np.array([0,0,1.]) if abs(forward[2])<.9 else np.array([1.,0,0])
        right=np.cross(down,forward); right/=np.linalg.norm(right); down=np.cross(forward,right)
        rot=np.stack((right,down,forward),1)
        native=d@rot.T
        lon=np.arctan2(-native[...,1],-native[...,0]); lat=np.arctan2(-native[...,2],np.linalg.norm(native[...,:2],axis=-1))
        mx=((lon/(2*np.pi)+.5)*w-.5).astype(np.float32)
        my=np.clip((.5-lat/np.pi)*h-.5,0,h-1).astype(np.float32)
        image=cv2.remap(rgb,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
        pose=pano_pose.copy(); pose[:3,:3]=pano_pose[:3,:3]@rot
        views.append({'name':f'pano_face_{index}','rgb':image,'K':K.copy(),'pose':pose,'stream':'pano'})
    return views

def mesh_from_depth(rgb,depth,confidence,valid,K,pose,scale,edge=.08):
    """A one-sided, edge-aware observed surface; no hole filling."""
    h,w=depth.shape
    yy,xx=np.indices((h,w),dtype=np.float32)
    points=np.stack(((xx-K[0,2])/K[0,0]*depth,(yy-K[1,2])/K[1,1]*depth,depth),-1)*scale
    world=points.reshape(-1,3)@pose[:3,:3].T+pose[:3,3]
    idx=np.arange(h*w).reshape(h,w); a=idx[:-1,:-1]; b=idx[:-1,1:]; c=idx[1:,:-1]; d=idx[1:,1:]
    z=depth.reshape(-1); good=valid.reshape(-1)
    diag_ad=np.abs(np.log(np.maximum(z[a],1e-8))-np.log(np.maximum(z[d],1e-8)))
    diag_bc=np.abs(np.log(np.maximum(z[b],1e-8))-np.log(np.maximum(z[c],1e-8)))
    choose=diag_ad<=diag_bc; faces=[]
    for tri,mask in ((np.stack((a,b,d),-1),choose),(np.stack((a,d,c),-1),choose),
                     (np.stack((a,b,c),-1),~choose),(np.stack((b,d,c),-1),~choose)):
        zz=z[tri]; ok=good[tri].all(-1)&mask&((zz.max(-1)-zz.min(-1))/np.maximum(zz.min(-1),1e-8)<=edge)
        faces.append(tri[ok])
    faces=np.concatenate(faces).astype(np.int32)
    if not len(faces):raise ValueError('No valid surface triangles')
    # Compact unused vertices, including NaNs, out of the raycasting mesh.
    used,inverse=np.unique(faces,return_inverse=True); faces=inverse.reshape(-1,3).astype(np.int32)
    vertices=world[used].astype(np.float32)
    conf=confidence.reshape(-1)[used].astype(np.float32)
    return {'vertices':vertices,'faces':faces,'confidence':conf,
            'rgb':rgb.reshape(-1,3)[used].astype(np.uint8),'center':pose[:3,3].astype(np.float32)}

class SurfaceScene:
    def __init__(self,meshes):
        import open3d as o3d
        self.o3d=o3d; self.scene=o3d.t.geometry.RaycastingScene();self.info={}
        for mesh in meshes:
            v=mesh['vertices'];f=mesh['faces'];tri=v[f]
            normals=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
            normals/=np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-12)
            srcside=(normals*(tri.mean(1)-mesh['center'])).sum(-1)
            gid=self.scene.add_triangles(o3d.core.Tensor(v,dtype=o3d.core.Dtype.Float32),o3d.core.Tensor(f.astype(np.uint32),dtype=o3d.core.Dtype.UInt32))
            self.info[gid]=(mesh,normals,srcside)

    def cast(self,rays):
        shape=rays.shape[:-1]; flat=np.ascontiguousarray(rays.reshape(-1,6),dtype=np.float32)
        result=self.scene.cast_rays(self.o3d.core.Tensor(flat))
        distance=result['t_hit'].numpy(); valid=np.isfinite(distance)
        confidence=np.zeros(len(flat),np.float32); colors=np.zeros((len(flat),3),np.float32)
        gids=result['geometry_ids'].numpy(); ids=result['primitive_ids'].numpy(); uv=result['primitive_uvs'].numpy()
        for gid,(mesh,normals,srcside) in self.info.items():
            indices=np.flatnonzero(valid&(gids==gid)); fi=ids[indices].astype(np.int64)
            same=(normals[fi]*flat[indices,3:]).sum(-1)*srcside[fi]>0
            valid[indices[~same]]=False; indices=indices[same]; fi=fi[same]
            bary=np.concatenate((1-uv[indices].sum(-1,keepdims=True),uv[indices]),-1)
            confidence[indices]=(mesh['confidence'][mesh['faces'][fi]]*bary).sum(-1)
            colors[indices]=(mesh['rgb'][mesh['faces'][fi]]*bary[...,None]).sum(1)
        # A nearest back-face hit becomes unknown; never pretend the shell is a closed object.
        distance[~valid]=np.inf
        points=flat[:,:3]+flat[:,3:]*np.where(valid,distance,0)[:,None]
        return {'points':points.reshape(*shape,3),'distance':distance.reshape(shape),'valid':valid.reshape(shape),
                'confidence':confidence.reshape(shape),'rgb':colors.reshape(*shape,3)}

def build_correspondences(scene,cameras,scale,config):
    """At most two DISTINCT surfaces across patch subrays, nine samples per source."""
    surfaces=int(config['max_surfaces']); radius=float(config['neighborhood_radius'])
    safe_bound=float(config.get('offset_bound',.25)); abs_tol=float(config['visibility_abs_m'])*scale
    rel_tol=float(config['visibility_rel']); times=len(cameras['pano']['c2w'])
    directions={}; stats={}
    for direction,(target,sources) in DIRECTIONS.items():
        cam=cameras[target]; gh,gw=cam['grid_hw']; ih,iw=cam['image_hw']; q=gh*gw
        yy,xx=np.indices((gh,gw)); centers=np.stack(((xx+.5)*iw/gw,(yy+.5)*ih/gh),-1).reshape(q,2)
        sub=np.array([[0,0],[-.25,-.25],[.25,-.25],[-.25,.25],[.25,.25]])*np.array([iw/gw,ih/gh])
        source_data={k:{'grid':np.zeros((times,q,surfaces,9,2),np.float32),
                        'valid':np.zeros((times,q,surfaces,9),bool),
                        'offset_safe':np.zeros((times,q,surfaces,9),bool),
                        'confidence':np.zeros((times,q,surfaces,9),np.float32),
                        'relative':np.zeros((times,q,surfaces,9,2),np.float32)} for k in sources}
        for t in range(times):
            hit=scene.cast(pixel_rays(cam,target,t,centers[:,None]+sub[None]))
            points=np.zeros((q,surfaces,3),np.float32); conf=np.zeros((q,surfaces),np.float32); valid=np.zeros((q,surfaces),bool)
            for qi in range(q):
                selected=[]
                # Prefer the central ray; additional representatives must have distinct range.
                for j in range(5):
                    if not hit['valid'][qi,j]:continue
                    d=hit['distance'][qi,j]
                    if any(abs(d-hit['distance'][qi,k])<=max(abs_tol,rel_tol*min(d,hit['distance'][qi,k])) for k in selected):continue
                    selected.append(j)
                    if len(selected)==surfaces:break
                for si,j in enumerate(selected):
                    points[qi,si]=hit['points'][qi,j];conf[qi,si]=hit['confidence'][qi,j];valid[qi,si]=True
            for name in sources:
                src=cameras[name]; h,w=src['image_hw']; sh,sw=src['grid_hw']
                uv,dist,in_bounds=project(src,name,t,points)
                ray=np.concatenate((np.broadcast_to(src['c2w'][t,:3,3],points.shape),
                                    (points-src['c2w'][t,:3,3])/np.maximum(dist[...,None],1e-8)),-1).astype(np.float32)
                source_hit=scene.cast(ray)
                tolerance=np.maximum(abs_tol,rel_tol*dist)
                center_ok=valid&in_bounds&source_hit['valid']&(np.abs(source_hit['distance']-dist)<=tolerance)
                oy,ox=np.meshgrid([-radius,0,radius],[-radius,0,radius],indexing='ij')
                offset=np.stack((ox.ravel(),oy.ravel()),-1)
                pix=uv[:,:,None]+offset[None,None]*[w/sw,h/sh]
                if name=='pano':pix[...,0]%=w
                bound=(pix[...,1]>=0)&(pix[...,1]<h)
                if name!='pano':bound &= (pix[...,0]>=0)&(pix[...,0]<w)
                nhit=scene.cast(pixel_rays(src,name,t,pix))
                support=nhit['valid']&(np.abs(nhit['distance']-dist[...,None])<=tolerance[...,None])
                ok=center_ok[...,None]&bound&support
                safe=ok.copy()
                # Offset variant only moves inside an observed, depth-continuous neighborhood.
                for dx,dy in ((-safe_bound,0),(safe_bound,0),(0,-safe_bound),(0,safe_bound)):
                    pp=pix+np.array([dx*w/sw,dy*h/sh])
                    hh=scene.cast(pixel_rays(src,name,t,pp))
                    inside=(pp[...,1]>=0)&(pp[...,1]<h)
                    if name!='pano':inside &= (pp[...,0]>=0)&(pp[...,0]<w)
                    safe &= inside&hh['valid']&(np.abs(hh['distance']-dist[...,None])<=tolerance[...,None])
                out=source_data[name]
                out['grid'][t]=pix/np.array([w,h])*2-1
                out['valid'][t]=ok;out['offset_safe'][t]=safe
                out['confidence'][t]=np.where(ok,np.minimum(conf[...,None],nhit['confidence']),0)
                out['relative'][t]=np.broadcast_to(offset,(q,surfaces,9,2))
        directions[direction]=source_data
        stats[direction]={k:{'valid_fraction':float(v['valid'].mean()),'query_coverage':float(v['valid'].any(axis=(-1,-2)).mean()),
                            'offset_safe_fraction':float(v['offset_safe'].mean())} for k,v in source_data.items()}
    return directions,stats
