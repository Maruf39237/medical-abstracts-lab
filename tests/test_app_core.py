import unittest
import tempfile
import json
import csv
from pathlib import Path
from unittest.mock import patch
from PIL import Image
from scripts import prepare_app as prep
from utils import common, inference

class CoreTests(unittest.TestCase):
    def test_catalog_42(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); target=root/'config/catalog.json'; inv=[]
            def write(p,obj):
                p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(obj))
            write(root/'Results/Improvement_Results/tables/label_map.json',{'id2label':dict(enumerate(common.CLASSES))})
            cm=[[10 if i==j else 1 for j in range(5)] for i in range(5)]
            for method in common.METHODS:
                for arch in common.ARCHITECTURES:
                    folder=root/'Models'/method/arch;folder.mkdir(parents=True)
                    is_lora=arch=='BioMedBERT-LoRA' and method=='baseline'
                    metric_path=(root/'Results/LoRA_Results/tables/biomedbert_lora_fp16_test_metrics.json' if is_lora else folder/'metrics.json' if method=='baseline' else root/'Results/Improvement_Results/experiments'/method/arch/'metrics.json')
                    raw={'status':'success','accuracy':50/70,'macro_f1':.7,'validation_macro_f1':.69,'confusion_matrix':cm}
                    if not is_lora:raw.update(model_name=arch,method_id=method)
                    write(metric_path,raw)
                    if method!='baseline':
                        with (metric_path.parent/'test_predictions.csv').open('w',newline='') as f:
                            w=csv.writer(f);w.writerow(['true_label_id','predicted_label_id']);w.writerows([(i,j) for i in range(5) for j in range(5) for _ in range(cm[i][j])])
                    inv.append({'model_name':arch,'method':method,'model_path':folder.relative_to(root).as_posix(),'model_type':'standalone','max_length':512 if method=='03_max_length' else 256,'files_present':'True','size_mb':20})
            p=root/'Results/Reports/model_inventory.csv';p.parent.mkdir();
            with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(inv[0]));w.writeheader();w.writerows(inv)
            img=root/'Results/EDA/figures/a.png';img.parent.mkdir(parents=True);Image.new('RGB',(2000,1000),'white').save(img);Image.new('RGB',(2000,1000),'white').save(img.with_name('b.png'))
            with patch.object(prep,'ROOT',root),patch.object(prep,'CATALOG',target),patch.object(common,'ROOT',root):
                prep.run(); data=json.loads(target.read_text());self.assertEqual(len(data['models']),42);self.assertEqual(len(data['figures']),1);self.assertFalse(data['warnings']);self.assertTrue(all(x['metrics']['correct_cases']==50 for x in data['models']))
                # Corrupt one saved prediction: that variant must not be ranked using its stale metrics.
                wrong=root/'Results/Improvement_Results/experiments/01_sqrt_weights/BERT-Tiny/test_predictions.csv';wrong.write_text('true_label_id,predicted_label_id\n0,0\n');prep.run();data=json.loads(target.read_text());r=next(r for r in data['models'] if r['id']=='BERT-Tiny::01_sqrt_weights');self.assertEqual(r['metrics'],{});self.assertTrue(any('disagree' in w for w in data['warnings']))
                self.assertTrue(img.exists())
    def test_sequential_worker_and_cleanup(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'utils').mkdir();(root/'utils/__init__.py').touch();
            (root/'utils/worker.py').write_text('import json,sys,os\nfrom pathlib import Path\nq=json.load(sys.stdin)\nmarker=Path(os.environ["APP_REMOTE_TEMP"])/"marker"\nmarker.write_text("x")\nprint(json.dumps({"ok": True,"temp": str(marker.parent)}))\n')
            with patch.object(inference,'ROOT',root),patch.object(inference,'available',return_value=True),patch.object(inference,'memory_guard',return_value=None):
                rs=inference.predict_many([{'id':'a'},{'id':'b'}],'test');self.assertTrue(all(x['ok'] for x in rs));self.assertTrue(all(not Path(x['temp']).exists() for x in rs))
                inference._LOCK.acquire()
                try:
                    with self.assertRaises(RuntimeError):inference.predict_many([{'id':'c'}],'test')
                finally:inference._LOCK.release()
if __name__=='__main__':unittest.main()
