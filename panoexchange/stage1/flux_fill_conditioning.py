"""Match MoVerse circular VAE and FLUX Fill packed condition inputs."""
import math
import torch

@torch.no_grad()
def encode_training_inputs(pipe,batch,max_sequence_length=512):
    device=pipe._execution_device;dtype=pipe.vae.dtype
    target=batch['target'].to(device=device,dtype=dtype)
    condition=batch['condition'].to(device=device,dtype=dtype)
    mask=batch['inpaint_mask'].to(device=device,dtype=dtype)
    b,_,h,w=target.shape
    # Circular padding is part of this project's pipeline, not a normal flat VAE encode.
    clean=pipe._encode_vae_image(target,generator=None)
    masked_image=condition*(1-mask)
    packed_mask,packed_condition=pipe.prepare_mask_latents(mask,masked_image,b,
        pipe.vae.config.latent_channels,1,h,w,dtype,device,None)
    fill=torch.cat([packed_condition,packed_mask],dim=-1)
    packed_clean=pipe._pack_latents(clean,b,clean.shape[1],clean.shape[2],clean.shape[3])
    img_ids=pipe._prepare_latent_image_ids(b,clean.shape[2]//2,clean.shape[3]//2,device,dtype)
    prompt,pooled,txt_ids=pipe.encode_prompt(prompt=list(batch['prompt']),
        device=device,num_images_per_prompt=1,max_sequence_length=max_sequence_length)
    return packed_clean,fill,prompt,pooled,txt_ids,img_ids

def sample_sigmas(scheduler,batch_size,sequence_length,device,distribution='logit_normal',
                  logit_mean=0.,logit_std=1.):
    if distribution=='logit_normal':
        u=torch.sigmoid(torch.randn(batch_size,device=device)*logit_std+logit_mean)
    elif distribution=='uniform':u=torch.rand(batch_size,device=device)
    else:raise ValueError(distribution)
    u=u.clamp(1e-5,1-1e-5)
    cfg=scheduler.config
    if cfg.get('use_dynamic_shifting',False):
        slope=(cfg.max_shift-cfg.base_shift)/(cfg.max_image_seq_len-cfg.base_image_seq_len)
        mu=cfg.base_shift+slope*(sequence_length-cfg.base_image_seq_len)
        shift=math.exp(mu)
    else:shift=float(cfg.get('shift',1))
    return shift*u/(1+(shift-1)*u)

def flow_matching_loss(transformer,pipe,encoded,guidance=30.,distribution='logit_normal'):
    clean,fill,prompt,pooled,txt_ids,img_ids=encoded
    noise=torch.randn_like(clean)
    sigma=sample_sigmas(pipe.scheduler,clean.shape[0],clean.shape[1],clean.device,distribution)
    mixed=(1-sigma[:,None,None])*clean+sigma[:,None,None]*noise
    hidden=torch.cat([mixed.to(clean.dtype),fill],dim=-1)
    config=pipe.transformer.config
    if hidden.shape[-1]!=config.in_channels:
        raise ValueError(f'Fill channels {hidden.shape[-1]} != model {config.in_channels}')
    kwargs=dict(hidden_states=hidden,timestep=sigma.to(clean.dtype),
        pooled_projections=pooled,encoder_hidden_states=prompt,txt_ids=txt_ids,img_ids=img_ids,
        return_dict=False)
    if config.guidance_embeds:
        kwargs['guidance']=torch.full((clean.shape[0],),guidance,device=clean.device,dtype=clean.dtype)
    prediction=transformer(**kwargs)[0]
    return (prediction.float()-(noise-clean).float()).square().mean()
