import argparse
import csv
from utils.common import *
from utils.inference import predict_many
import os

os.environ["USE_TF"] = "0"
os.environ["USE_TORCH"] = "1"

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--all',action='store_true');parser.add_argument('--id',action='append',default=[]);args=parser.parse_args()
    rows=catalog()['models']
    if not rows:raise SystemExit('Run python -m scripts.prepare_app first.')
    if not args.all:rows=[r for r in rows if r['id'] in args.id] if args.id else [next(r for r in rows if r['architecture']=='BERT-Tiny' and r['method']=='baseline')]
    if not rows:raise SystemExit('No matching models.')
    output=[];p=ROOT/'Results/Reports'/('inference_smoke_test.csv' if args.all else 'inference_smoke_test_selected.csv');p.parent.mkdir(exist_ok=True)
    for row in rows:
        print('Checking',row['id'],flush=True)
        r=predict_many([row],'This study investigates the molecular characteristics and treatment response of malignant tumors.')[0]
        output.append({k:r.get(k) for k in ['id','ok','label','load_seconds','inference_ms','worker_peak_rss_mb','total_seconds','error']})
        with p.open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(output[0]));w.writeheader();w.writerows(output)
        print(output[-1],flush=True)
    print(f'{sum(bool(r["ok"]) for r in output)}/{len(output)} passed. Report: {p}')
