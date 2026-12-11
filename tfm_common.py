"""Configuración y contratos de artefactos compartidos. Ejecutar desde la raíz del repo."""
from pathlib import Path
import os, json, hashlib, shutil, subprocess, sys, tarfile
import pandas as pd

PCBS = ['pcb1', 'pcb2', 'pcb3', 'pcb4']
SEED = 42
IMG_SIZE = 256
MODELOS_ANOMALIA = ['PaDiM', 'PatchCore', 'EfficientAD']
TRAD = {'normal':'Normal','bent':'Pines doblados','melt':'Fundido','scratch':'Arañazo',
        'missing':'Componente ausente','burnt':'Quemado','damage':'Daño','damaged':'Daño',
        'extra':'Componente sobrante','wrong place':'Posición incorrecta','dirt':'Suciedad'}
EXT = {'.jpg','.jpeg','.png'}
REPO = Path(__file__).resolve().parent

def configurar():
    if 'TFM_DATA_ROOT' not in os.environ and Path('/content').is_dir():
        try:
            from google.colab import drive
            drive.mount('/content/drive')
            os.environ['TFM_DATA_ROOT'] = '/content/drive/MyDrive/TFM_PCB'
        except ImportError:
            pass
    root = Path(os.environ.get('TFM_DATA_ROOT', str(REPO/'artifacts'))).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('TORCH_HOME', str(root/'cache'/'torch'))
    return root

def rutas(nb):
    root = configurar()
    out = root/f'resultados_nb{nb}'
    dirs = dict(ROOT=str(root), RAW=str(root/'raw'), PREPARED=str(root/'visa_prepared'),
                SPOTDIFF=str(root/'spot-diff'), OUT=str(out), EXPORT=str(root),
                MODELS_DIR=str(root/'modelos'), RUNS=str(root/'runs'),
                IMAGENETTE=str(root/'cache'/'imagenette'))
    for key in ['RAW','OUT','MODELS_DIR','RUNS']:
        Path(dirs[key]).mkdir(parents=True, exist_ok=True)
    return dirs

def atomic_json(path, data):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,default=float),encoding='utf-8')
    tmp.replace(path)

def atomic_csv(path, df):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp'); df.to_csv(tmp,index=False); tmp.replace(path)

def atomic_torch(path, value):
    import torch
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp'); torch.save(value,tmp); tmp.replace(path)

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()

def exportar(carpeta,nombre):
    root=configurar(); path=shutil.make_archive(str(root/nombre),'zip',carpeta)
    print(f'{path} ({Path(path).stat().st_size/1e6:.1f} MB)')
    return path

def archivos(d):
    return sorted(p for p in Path(d).iterdir() if p.is_file() and p.suffix.lower() in EXT)

def pcb_dirs(prepared):
    result={}
    for pcb in PCBS:
        found=list(Path(prepared).glob(f'**/{pcb}/train/good'))
        if len(found)!=1: raise RuntimeError(f'{pcb}: estructura ausente o ambigua en {prepared}; ejecutar NB1.')
        result[pcb]=str(found[0].parent.parent)
    return result

def comprobar_preparado(prepared, split):
    dirs=pcb_dirs(prepared)
    for pcb,d in dirs.items():
        s=split[split.object==pcb]
        for part,clase,lab in [('train','good','normal'),('test','good','normal'),('test','bad','anomaly')]:
            expected={Path(x).name for x in s[(s.split==part)&(s.label==lab)].image}
            actual={p.name for p in archivos(Path(d)/part/clase)}
            if expected!=actual: raise RuntimeError(f'{pcb}/{part}/{clase}: no coincide con 1cls.')
        if {p.stem for p in archivos(Path(d)/'test/bad')}!={p.stem for p in archivos(Path(d)/'ground_truth/bad')}:
            raise RuntimeError(f'{pcb}: máscaras inconsistentes')
    return dirs

def obtener_originales(raw,spotdiff):
    raw=Path(raw); spotdiff=Path(spotdiff)
    if not (spotdiff/'.git').is_dir():
        subprocess.run(['git','clone','https://github.com/amazon-science/spot-diff.git',str(spotdiff)],check=True)
    split_path=next(spotdiff.glob('**/1cls.csv')); script=next(spotdiff.glob('**/prepare_data.py'))
    split=pd.read_csv(split_path); split=split[split.object.isin(PCBS)]
    found=list(raw.glob('**/pcb1/image_anno.csv'))
    def completos(base):
        return all((base/p/'image_anno.csv').is_file() for p in PCBS) and all((base/x).is_file() for x in split.image) and all((base/x).is_file() for x in split['mask'].dropna() if str(x).strip())
    if len(found)==1 and completos(found[0].parent.parent):
        return str(found[0].parent.parent),str(script),str(split_path)
    archive=raw/'VisA_20220922.tar'
    if not archive.is_file():
        tmp=archive.with_suffix('.tar.part')
        subprocess.run(['wget','-c','-O',str(tmp),'https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar'],check=True)
        tmp.replace(archive)
    # Solo se extraen las cuatro PCB; el TAR completo puede conservarse para recuperación.
    with tarfile.open(archive) as tar:
        for m in tar:
            if not set(Path(m.name).parts).intersection(PCBS): continue
            if m.issym() or m.islnk() or not (m.isfile() or m.isdir()): continue
            target=(raw/m.name).resolve()
            if not target.is_relative_to(raw.resolve()): raise RuntimeError('Ruta TAR insegura')
            tar.extract(m,raw)
    found=list(raw.glob('**/pcb1/image_anno.csv'))
    if len(found)!=1 or not completos(found[0].parent.parent): raise RuntimeError('Extracción incompleta. Revisar TAR.')
    return str(found[0].parent.parent),str(script),str(split_path)

def publicar_dataset(root,prepared,split,inv):
    root=Path(root); dirs=comprobar_preparado(prepared,split)
    anom=inv[inv.label=='anomaly']
    if not inv.img_readable.all() or not anom.mask_exists.all() or not anom.mask_size_ok.all() or not anom.mask_nonempty.all():
        raise RuntimeError('NB1: corregir incidencias de integridad antes de publicar datos.')
    tipos=anom[['object','image','defect_type']].rename(columns={'object':'pcb'}).copy()
    tipos['stem']=tipos.image.map(lambda x:Path(x).stem)
    # Firma del inventario y CSV oficiales; no es una verificación criptográfica de cada máscara.
    ident=digest({'split':split.fillna('').to_dict('records'),'images':inv[['image','md5','defect_type']].fillna('').to_dict('records')})
    if (root/'dataset.json').exists() and read_json(root/'dataset.json')['id']!=ident:
        raise RuntimeError('El dataset publicado ha cambiado; usar otro TFM_DATA_ROOT para preservar los experimentos previos.')
    atomic_csv(root/'tipos_defectos.csv',tipos[['pcb','stem','defect_type']])
    atomic_csv(root/'1cls_pcb.csv',split)
    atomic_json(root/'dataset.json',{'id':ident,'pcbs':PCBS,'version':'VisA_20220922'})
    return dirs

def cargar_dataset(root,prepared):
    root=Path(root)
    if not (root/'dataset.json').is_file(): raise RuntimeError('Ejecutar NB1 y publicar el dataset primero.')
    split=pd.read_csv(root/'1cls_pcb.csv')
    return comprobar_preparado(prepared,split),pd.read_csv(root/'tipos_defectos.csv'),read_json(root/'dataset.json')['id']

def id_imagen(pcb,path,label):
    return f'{pcb}/{"bad" if int(label) else "good"}/{Path(path).name}'

def guardar_particion(root,pcb,dirs,paths,labels,val_paths=None):
    """Exporta test REAL de NB2 y deriva val del test oficial; nunca sobrescribe una partición distinta."""
    root=Path(root); d=Path(dirs[pcb]); test={id_imagen(pcb,p,l) for p,l in zip(paths,labels)}
    if len(test)!=len(paths): raise RuntimeError('Predicciones duplicadas')
    rows=[]
    for split,clase,label in [('train','good',0),('test','good',0),('test','bad',1)]:
        for p in archivos(d/split/clase):
            ident=id_imagen(pcb,p,label)
            # train y test pueden tener nombres iguales; identidad incluye ruta oficial
            conjunto='train' if split=='train' else ('test' if ident in test else 'val')
            rows.append({'pcb':pcb,'ruta_relativa':p.relative_to(d).as_posix(),'label':label,'conjunto':conjunto})
    df=pd.DataFrame(rows)
    actual={id_imagen(pcb,r.ruta_relativa,r.label) for r in df[df.conjunto=='test'].itertuples()}
    if actual!=test: raise RuntimeError(f'{pcb}: test no pertenece a la partición oficial')
    for part in ['val','test']:
        if set(df[df.conjunto==part].label)!={0,1}: raise RuntimeError(f'{pcb}: {part} sin ambas clases')
    if val_paths is not None:
        expected={str((d/r).resolve()) for r in df.loc[df.conjunto=='val','ruta_relativa']}
        actual_val={str(Path(x).resolve()) for x in val_paths}
        if actual_val!=expected: raise RuntimeError(f'{pcb}: validación real distinta de la partición compartida')
    path=root/'particiones'/f'{pcb}.csv'; dataset_id=read_json(root/'dataset.json')['id']
    df['dataset_id']=dataset_id
    if path.exists():
        if not pd.read_csv(path).equals(df): raise RuntimeError(f'{pcb}: partición NB2 distinta. Usar otro TFM_DATA_ROOT para un experimento nuevo.')
    else: atomic_csv(path,df)
    return df

def cargar_particion(root,pcb,dirs):
    root=Path(root); path=root/'particiones'/f'{pcb}.csv'
    if not path.exists(): raise RuntimeError(f'Falta {path}: ejecutar NB2 primero.')
    df=pd.read_csv(path)
    if set(df.dataset_id)!={read_json(root/'dataset.json')['id']}: raise RuntimeError('Partición de otro dataset')
    df['ruta']=df.ruta_relativa.map(lambda x:str(Path(dirs[pcb])/x))
    if not df.ruta.map(lambda x:Path(x).is_file()).all(): raise RuntimeError('Partición con archivos ausentes')
    return df

def firma_ejecucion(root,nb,config):
    """Protege resultados de pruebas rápidas y cambios de entorno. No borra resultados."""
    path=Path(root)/f'resultados_nb{nb}'/'firma.json'
    cfg={'dataset':read_json(Path(root)/'dataset.json')['id'],**config}
    if path.exists() and read_json(path)!=cfg:
        raise RuntimeError(f'Configuración distinta de la ejecución guardada: {path}. Usar otro TFM_DATA_ROOT o archivar resultados/modelos primero.')
    atomic_json(path,cfg)
    return digest(cfg)

def crear_patchcore(img_size=IMG_SIZE, pretrained=True):
    from anomalib.models import Patchcore
    from anomalib.pre_processing import PreProcessor
    from torchvision.transforms.v2 import Compose, Resize, Normalize
    pre=PreProcessor(transform=Compose([Resize((img_size,img_size),antialias=True),Normalize(mean=[.485,.456,.406],std=[.229,.224,.225])]))
    return Patchcore(backbone='wide_resnet50_2',layers=['layer2','layer3'],pre_trained=pretrained,
                     coreset_sampling_ratio=.01,num_neighbors=9,pre_processor=pre,visualizer=False)

def cargar_patchcore(path,img_size=IMG_SIZE):
    import torch
    model=crear_patchcore(img_size,pretrained=False)
    state=torch.load(path,map_location='cpu',weights_only=True)
    core={k.removeprefix('model.'):v for k,v in state.items() if k.startswith('model.')}
    if 'memory_bank' not in core or not core['memory_bank'].numel():
        raise RuntimeError(f'{path}: banco de memoria ausente o vacío.')
    model.model.load_state_dict(core,strict=True)
    return model.model.eval()

def config_nb2(img_size,seed,steps,models,pcbs):
    import anomalib, torch, torchvision
    return {'pipeline':'nb2-v1','img_size':img_size,'seed':seed,'steps_efficientad':steps,
            'modelos':list(models),'pcbs':list(pcbs),'anomalib':str(anomalib.__version__),
            'torch':str(torch.__version__),'torchvision':str(torchvision.__version__),
            'gpu':torch.cuda.get_device_name(0),'val_split_ratio':.5,'patchcore_coreset':.01}
