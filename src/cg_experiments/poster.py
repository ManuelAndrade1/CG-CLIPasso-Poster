"""Reproduce sólo los tres métodos del póster (los originales no se modifican)."""
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
from .common import ROOT, digest, fingerprint, prepare_image, select_device
from .initialization import sample_anchors, spread_anchors, edge_curves
from .models import PerceptualLoss
from .runner import VARIANTS, run_variant
def read(p): return json.loads(p.read_text())
def points(method, data, cfg, valid, heat=None):
    if method == 'baseline':
        return data['walk']
    n, seed = cfg['strokes'], cfg['seeds'][0]
    if method == 'init_xdog_trace':
        anchors = spread_anchors(data['probabilities'], n, seed)
        lines = data['line_random']-data['anchors'][:,None]+anchors[:,None]
        return edge_curves(lines, data['edges'] & valid)[0]
    _, p, fallback = sample_anchors(heat, data['edges'], valid, n, seed, cfg['softmax_temperature'])
    if fallback: raise RuntimeError("Mapa textual sin suficientes bordes")
    anchors=spread_anchors(p,n,seed)
    return data['walk']-data['anchors'][:,None]+anchors[:,None]
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--image', choices=['camel','flamingo','face'])
    p.add_argument('--strokes', type=int, choices=[8,16])
    p.add_argument('--method', choices=['base','xdog','mapa_textual'])
    p.add_argument('--device',choices=['mps','cpu'],default='mps')
    p.add_argument('--output',type=Path,default=ROOT/'reproduccion')
    p.add_argument('--steps',type=int,help='Sólo para una prueba corta')
    p.add_argument('--verify-only',action='store_true',help='Verifica entradas, mapas y curvas, sin pesos CLIP')
    p.add_argument('--regenerate-heatmap',action='store_true')
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    torch.set_num_threads(4)
    dev = None if a.verify_only else select_device(a.device)
    cache=ROOT/'.cache/models'
    count=0
    for case in sorted((ROOT/'resultados').glob('*/*/*/config.json')):
        cfgfile=read(case); cfg=cfgfile['config']; q=cfgfile['image']; method=case.parent.name
        if any(f is not None and f!=v for f,v in [(a.image,q),(a.strokes,cfg['strokes']),(a.method,method)]): continue
        src=ROOT/cfg['images'][0]; assert digest(src)==cfgfile['source_sha256']
        _,target,valid=prepare_image(src,cfg['size'])
        with np.load(case.parent.parent/'preparacion.npz',allow_pickle=False) as z: data=dict(z)
        rec=read(case.parent/'run.json'); variant=rec['variant']; mode=VARIANTS[variant][0]
        heat=None; obj=None
        if method=='mapa_textual':
            with np.load(ROOT/'mapas'/f'{q}.npz',allow_pickle=False) as z: heat=z['heat']
            if a.regenerate_heatmap:
                from .text_map import heatmap
                if a.verify_only: raise ValueError('La regeneración del mapa requiere inferencia CLIP')
                obj=PerceptualLoss(target,cfg,cache,dev)
                heat=heatmap(obj,target,valid,q,cache)
        started=time.perf_counter()
        curves=points(variant,data,cfg,valid,heat)
        init_seconds=time.perf_counter()-started
        if not a.regenerate_heatmap and fingerprint(curves.tolist())!=rec['initial_points_sha256']:
            raise RuntimeError(f'Inicialización distinta: {case}')
        if not a.verify_only:
            cfg={**cfg,'steps':a.steps if a.steps is not None else cfg['steps']}
            if a.steps is not None and a.steps<1: raise ValueError('--steps debe ser positivo')
            if obj is None: obj=PerceptualLoss(target,cfg,cache,dev)
            meta={'initialization_seconds':{mode:init_seconds},'map_seconds':0.0,
                  'anchors_sha256': fingerprint(curves[:,0].tolist())}
            out=a.output/q/f"{cfg['strokes']}_trazos"/method
            sig=fingerprint(['poster-only',cfg,mode,curves.tolist(),cfgfile['source_sha256']])
            run_variant(out,variant,{mode:curves},meta,cfg,0,obj,dev,sig,a.resume)
            del obj
        print(f'OK {q} {cfg["strokes"]} {method}',flush=True)
        count+=1
    if not count: raise RuntimeError('No se encontró ninguna corrida')
    print(f'{count} corridas verificadas')
if __name__=='__main__': main()
