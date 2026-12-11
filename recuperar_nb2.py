"""Importar ejecuciones NB2 originales, tras verificar procedencia con el usuario.
Ejecutar en el mismo entorno GPU/software que produjo los resultados.
"""
import argparse, shutil
from pathlib import Path
import pandas as pd
from tfm_common import (rutas, cargar_dataset, config_nb2, firma_ejecucion, guardar_particion,
                        read_json, atomic_json, PCBS, MODELOS_ANOMALIA, SEED, IMG_SIZE)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--resultados',type=Path,required=True,help='Carpeta resultados_nb2 descomprimida, con config_nb2.json')
    p.add_argument('--pesos',type=Path,help='Carpeta de pesos originales, además de mejor_modelo/ del ZIP')
    p.add_argument('--confirmar-procedencia',action='store_true',help='Confirmo misma versión de VisA, mismos hiperparámetros y software original incluido torchvision, y que pesos/predicciones proceden de esa ejecución')
    args=p.parse_args()
    if not args.confirmar_procedencia: p.error('Verifica procedencia antes de importar y añade --confirmar-procedencia.')
    dirs=rutas(2); root=Path(dirs['ROOT']); out=Path(dirs['OUT']); models=Path(dirs['MODELS_DIR']); old=args.resultados.resolve()
    if old==out.resolve(): p.error('La carpeta antigua debe ser distinta de la nueva.')
    pcb_dirs,_,_=cargar_dataset(root,dirs['PREPARED'])
    old_cfg=read_json(old/'config_nb2.json')
    cfg=config_nb2(IMG_SIZE,SEED,5000,MODELOS_ANOMALIA,PCBS)
    for key in ['img_size','seed','steps_efficientad','val_split_ratio','patchcore_coreset','anomalib','torch','gpu']:
        if old_cfg.get(key)!=cfg[key]: raise RuntimeError(f'Configuración original incompatible: {key}')
    firma=firma_ejecucion(root,2,cfg)
    for nombre in MODELOS_ANOMALIA:
        for pcb in PCBS:
            tag=f'{nombre}_{pcb}'
            fm=old/'predicciones'/f'metricas_{tag}.json'; fp=old/'predicciones'/f'pred_{tag}.csv'; ff=old/'mapas_calor'/f'{tag}.png'
            candidates=([args.pesos/f'{tag}.pt'] if args.pesos else [])+[old/'mejor_modelo'/f'{tag}.pt',old/'modelos'/f'{tag}.pt']
            peso=next((x for x in candidates if x.is_file()),None)
            if not all(x.is_file() for x in [fm,fp,ff]) or (nombre=='PatchCore' and peso is None):
                print('No importado (faltan artefactos):',tag); continue
            metric=read_json(fm); pred=pd.read_csv(fp)
            if metric.get('Modelo')!=nombre or metric.get('PCB')!=pcb.upper() or int(metric['N test'])!=len(pred):
                raise RuntimeError(f'Resultados incoherentes: {tag}')
            guardar_particion(root,pcb,pcb_dirs,pred.image_path.tolist(),pred.gt_label.tolist())
            target=out/'predicciones'/fm.name
            if target.exists(): print('Ya existe, no sobrescribo:',tag); continue
            for src,dest in [(fp,out/'predicciones'/fp.name),(ff,out/'mapas_calor'/ff.name)]:
                dest.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(src,dest)
            if peso is not None: shutil.copy2(peso,models/peso.name)
            metric['firma']=firma; metric['legacy_importado']=True; metric['legacy_sin_pesos']=peso is None
            atomic_json(target,metric)
            print('Importado:',tag,'(sin pesos; solo resultados)' if peso is None else '')
    print('Ejecuta NB2: omitirá combinaciones importadas y completará las restantes. NB4 solo necesita los cuatro PatchCore.')

if __name__=='__main__': main()
