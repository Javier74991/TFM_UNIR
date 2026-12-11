import unittest, tempfile
from pathlib import Path
import pandas as pd
from tfm_common import (PCBS, comprobar_preparado, publicar_dataset, cargar_dataset, guardar_particion,
                        cargar_particion, firma_ejecucion)

class Contracts(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.root=Path(self.tmp.name); self.prep=self.root/'visa_prepared'
        rows=[]
        for pcb in PCBS:
            d=self.prep/'1cls'/pcb
            for split,clase,label,names in [('train','good','normal',['t.JPG']),('test','good','normal',['a.JPG','b.JPG']),('test','bad','anomaly',['a.JPG','b.JPG'])]:
                folder=d/split/clase; folder.mkdir(parents=True,exist_ok=True)
                for name in names:
                    (folder/name).touch(); rows.append(dict(object=pcb,split=split,label=label,image=f'{pcb}/{split}/{clase}/{name}',mask=None))
            masks=d/'ground_truth'/'bad'; masks.mkdir(parents=True)
            for name in ['a.png','b.png']: (masks/name).touch()
        self.split=pd.DataFrame(rows); inv=self.split.copy()
        inv['md5']=[str(i) for i in range(len(inv))]; inv['defect_type']=inv.label.map({'normal':'normal','anomaly':'scratch'})
        for k in ['img_readable','mask_exists','mask_size_ok','mask_nonempty']: inv[k]=True
        publicar_dataset(self.root,self.prep,self.split,inv)
        self.dirs,_,_=cargar_dataset(self.root,self.prep)
    def tearDown(self): self.tmp.cleanup()
    def test_partition_roundtrip(self):
        d=Path(self.dirs['pcb1']); paths=[d/'test/good/a.JPG',d/'test/bad/a.JPG']; labels=[0,1]
        guardar_particion(self.root,'pcb1',self.dirs,paths,labels)
        guardar_particion(self.root,'pcb1',self.dirs,paths,labels)
        df=cargar_particion(self.root,'pcb1',self.dirs)
        self.assertEqual(df.conjunto.value_counts().to_dict(),{'val':2,'test':2,'train':1})
        with self.assertRaises(RuntimeError): guardar_particion(self.root,'pcb1',self.dirs,[d/'test/good/b.JPG',d/'test/bad/a.JPG'],labels)
    def test_missing_image(self):
        (Path(self.dirs['pcb1'])/'test/good/a.JPG').unlink()
        with self.assertRaises(RuntimeError): comprobar_preparado(self.prep,self.split)
    def test_signature(self):
        a=firma_ejecucion(self.root,2,{'steps':5000}); self.assertEqual(a,firma_ejecucion(self.root,2,{'steps':5000}))
        with self.assertRaises(RuntimeError): firma_ejecucion(self.root,2,{'steps':500})

if __name__=='__main__': unittest.main()
