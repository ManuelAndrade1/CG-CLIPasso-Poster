"""CLIP RN101: código del mapa de los recortes del experimento."""
import numpy as np
import torch
import torch.nn.functional as F
from ._clip.model import LayerNorm, Transformer
from .models import checkpoint, normalize
SIZES=(80,128)
STRIDE=24
TOKENS={"camel":21914,"flamingo":30323,"face":1710}
def text_features(cache, ids):
    archive = torch.jit.load(str(checkpoint('RN101',cache)),map_location='cpu').eval()
    state = archive.state_dict()
    pos = state['positional_embedding'].float()
    ctx,width = pos.shape
    layers = len({k.split('.')[2] for k in state if k.startswith('transformer.resblocks.')})
    mask = torch.full((ctx,ctx),float('-inf')).triu_(1)
    m = Transformer(width,layers,width//64,attn_mask=mask).float().eval().requires_grad_(False)
    m.load_state_dict({k[len('transformer.'):]:v.float() for k,v in state.items() if k.startswith('transformer.')},strict=True)
    ln = LayerNorm(width).float().eval().requires_grad_(False)
    ln.load_state_dict({k[len('ln_final.'):]:v.float() for k,v in state.items() if k.startswith('ln_final.')})
    ids_full = torch.tensor([ids + [0]*(ctx-len(ids))])
    with torch.no_grad():
        x = F.embedding(ids_full,state['token_embedding.weight'].float()) + pos
        x = ln(m(x.permute(1,0,2)).permute(1,0,2))
        text = x[:,len(ids)-1] @ state['text_projection'].float()
        assert torch.isfinite(text).all() and text.norm() > 0
        return F.normalize(text,dim=-1)

def crop_scores(objective, target, texts):
    """Score overlapping crop embeddings, then interpolate scores over crop centers."""
    W=target.shape[-1]
    half=max(s//2 for s in SIZES)
    padded=F.pad(target,(half,half,half,half),mode='constant',value=1)
    centers=list(range(0,W,STRIDE))
    if centers[-1]!=W-1:
        centers.append(W-1)
    vals=[]
    with torch.no_grad():
        for size in SIZES:
            h=size//2
            crops=[padded[:,:,y+half-h:y+half+h,x+half-h:x+half+h] for y in centers for x in centers]
            out=[]
            for batch in range(0,len(crops),8):
                x=torch.cat(crops[batch:batch+8]).to(objective.device)
                x=F.interpolate(x,size=(224,224),mode='bicubic',align_corners=False,antialias=False).clamp(0,1)
                embeddings,_=objective.features(normalize(x))
                out.append((F.normalize(embeddings,dim=1) @ texts.T).cpu().numpy())
            grid=np.concatenate(out).reshape(len(centers),len(centers),len(texts))
            from scipy.interpolate import RegularGridInterpolator
            rr=np.meshgrid(np.arange(W),np.arange(W),indexing='ij')
            vals.append(RegularGridInterpolator((centers,centers),grid)(tuple(rr)))
    return np.mean(vals,axis=0)

def heatmap(objective, target, valid, q, cache):
    texts=text_features(cache,[49406,TOKENS[q],49407]).to(objective.device)
    raw=crop_scores(objective,target,texts)[...,0]
    lo,hi=np.quantile(raw[valid],(.1,.9))
    return np.clip((raw-lo)/max(hi-lo,1e-9),0,1)
