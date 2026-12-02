"""Audit project data without replacing any project source files. Run from the project root; no training or model downloads.
Usage: python -m scripts.final_project_audit [--ui] [--inference]
"""
import argparse
import ast
import csv
import json
import os
import sys
import hashlib
import math
import subprocess
from pathlib import Path
from collections import Counter

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
os.environ.update(USE_TF='0', USE_TORCH='1', HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1', TRANSFORMERS_OFFLINE='1')

import numpy as np
import pandas as pd
from PIL import Image
from utils.common import catalog, ARCHITECTURES, METHODS, CLASSES, inside, available
from utils.supplemental import (raw_metrics, advanced_metrics, training_values,
    training_history, original_training_history, training_missing_label, prediction_path,
    token_audit, csv_file, json_file, experiment_dir, TRAINING, ADVANCED, EDA, BASE, LORA, IMP, AUDIT)

COUNTS = Counter()

def result(status, title, detail=''):
    COUNTS[status] += 1
    print(f'[{status}] {title}' + (f' | {detail}' if detail else ''), flush=True)

def check(title, condition, detail=''):
    result('PASS' if condition else 'FAIL', title, detail)

def batch(title, errors, count):
    check(title, not errors, f'{count} checked; {len(errors)} issue(s)')
    for e in errors: print('    -', e, flush=True)

def read_rows(p):
    with p.open(encoding='utf-8-sig', newline='') as f: return list(csv.DictReader(f))

def same(a,b,tol=2e-4):
    try: return math.isfinite(float(a)) and math.isfinite(float(b)) and abs(float(a)-float(b)) <= tol
    except (ValueError, TypeError): return False

def binary_auc_ap(y, s):
    # Tie-aware rank AUC and non-interpolated average precision, no sklearn needed.
    pos = int(y.sum()); neg = len(y)-pos
    ranks = pd.Series(s).rank(method='average').to_numpy()
    auc = (ranks[y].sum()-pos*(pos+1)/2)/(pos*neg)
    idx = np.argsort(-s, kind='stable'); ys = y[idx]; ss = s[idx]
    ends = np.r_[np.flatnonzero(ss[1:] != ss[:-1]), len(ss)-1]
    tp = np.cumsum(ys)[ends]; added = np.diff(np.r_[0,tp])
    ap = np.sum(added/pos * tp/(ends+1))
    return auc, ap

def calc_metrics(y,p,s,cm):
    n=len(y); tp=np.diag(cm).astype(float); actual=cm.sum(1); pred=cm.sum(0)
    precision=np.divide(tp,pred,out=np.zeros(5),where=pred!=0)
    recall=tp/actual; f1=2*tp/(actual+pred); weights=actual/n
    acc=tp.sum()/n; tn=n-actual-pred+tp
    denom=np.sqrt(float(n*n-pred@pred)*float(n*n-actual@actual))
    exp=(actual@pred)/(n*n)
    pairs=[binary_auc_ap(y==i,s[:,i]) for i in range(5)]
    return {'accuracy':acc,'balanced_accuracy':recall.mean(),'macro_f1':f1.mean(),
      'weighted_f1':f1@weights,'micro_f1':acc,'macro_precision':precision.mean(),
      'weighted_precision':precision@weights,'macro_recall':recall.mean(),'weighted_recall':recall@weights,
      'macro_roc_auc_ovr':np.mean([x[0] for x in pairs]),'macro_average_precision_ovr':np.mean([x[1] for x in pairs]),
      'macro_specificity':np.mean(tn/(n-actual)), 'matthews_corrcoef':(tp.sum()*n-actual@pred)/denom,
      'cohen_kappa':(acc-exp)/(1-exp),'log_loss':-np.log(np.clip(s[np.arange(n),y],np.finfo(float).eps,1)).mean()}, precision,recall,f1

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ui',action='store_true',help='Run Streamlit AppTest on default page states; no browser screenshots')
    parser.add_argument('--inference',action='store_true',help='Run a new offline inference check on every model, sequentially')
    args=parser.parse_args()
    print('\nMEDICAL ABSTRACTS LAB | FINAL PROJECT AUDIT\nRoot:',ROOT,flush=True)
    c=catalog(); rows=c['models']; expected={f'{a}::{m}' for a in ARCHITECTURES for m in METHODS}
    ids=[r['id'] for r in rows]
    check('Catalog: 6 architectures x 7 configurations',len(ids)==42 and set(ids)==expected)
    check('Dataset and class ID order',c.get('dataset')=='TimSchopf/medical_abstracts' and c.get('labels')==CLASSES and all(r['label_map']==CLASSES for r in rows))
    check('Catalog preparation warnings',not c.get('warnings'),str(c.get('warnings',[])))
    inv=csv_file(ROOT/'Results/Reports/model_inventory.csv')
    try:
        rec={(x.model_name,x.method):x for x in inv.itertuples()}
        check('Model inventory and catalog paths',len(inv)==42 and all(str(rec[(r['architecture'],r['method'])].model_path).replace('\\','/')==r['model_path'].replace('\\','/') and int(rec[(r['architecture'],r['method'])].max_length)==r['max_length'] and rec[(r['architecture'],r['method'])].model_type==r['model_type'] for r in rows))
    except Exception as e: result('FAIL','Model inventory',str(e))
    print('\n--- Code and interface wiring ---',flush=True)
    pyfiles=[ROOT/'app.py',ROOT/'scripts/prepare_app.py',ROOT/'scripts/recover_baseline_resources.py']
    for folder in ('app_pages','utils','tests'): pyfiles.extend((ROOT/folder).glob('*.py'))
    trees={}; issues=[]
    for p in pyfiles:
        try: trees[p.relative_to(ROOT).as_posix()]=ast.parse(p.read_text(encoding='utf-8-sig'))
        except Exception as e: issues.append(f'{p.name}: {e}')
    batch('Python syntax',issues,len(pyfiles))
    def calls(path,name):
        return any(isinstance(x,ast.Call) and (getattr(x.func,'id',None)==name or getattr(x.func,'attr',None)==name) for x in ast.walk(trees[path]))
    pages={'home','prediction','eda','experiments','results','resources','about'}
    try:
        registered={Path(x.args[0].value).stem for x in ast.walk(trees['app.py']) if isinstance(x,ast.Call) and getattr(x.func,'attr',None)=='Page' and x.args and isinstance(x.args[0],ast.Constant) and isinstance(x.args[0].value,str)}
        check('Seven page declarations and navigation',registered==pages and calls('app.py','navigation') and calls('app.py','run'),str(sorted(registered)))
        wired={'eda':['eda_details','show_gallery'],'experiments':['training_data_section','history_section','experiment_exports'],'leaderboard':['advanced_section','lora_comparison'],'classwise':['class_details'],'resources':['training_resources','export_verification'],'prediction':['predict_many']}
        missing=[f'{page}: {fn}' for page,fns in wired.items() for fn in fns if not calls(f'app_pages/{page}.py',fn)]
        batch('Supplementary interface call sites',missing,sum(map(len,wired.values())))
        about=(ROOT/'app_pages/about.py').read_text(encoding='utf-8').lower()
        check('About discloses overlap and non-clinical scope',all(x in about for x in ('overlap','conflicting labels','leakage-free','not a clinical diagnosis tool')))
    except Exception as e: result('FAIL','Page wiring',str(e))
    print('\n--- Saved predictions and numerical consistency ---',flush=True)
    errors=[]; total=0; class_count=0; reference=None; metric_checks=0
    for r in rows:
        try:
            f=pd.read_csv(prediction_path(r)); total+=len(f)
            if len(f)!=2888: raise ValueError(f'{len(f)} rows, expected 2888')
            y=f.true_label_id.to_numpy(dtype=int); p=f.predicted_label_id.to_numpy(dtype=int)
            if np.any((y<0)|(y>4)|(p<0)|(p>4)): raise ValueError('invalid class IDs')
            if reference is None: reference=y.copy()
            if not np.array_equal(reference,y): raise ValueError('test label order differs')
            cols=[next(col for col in f if col==f'probability_{i}' or col.startswith(f'probability_{i}_')) for i in range(5)]
            s=f[cols].to_numpy(dtype=float)
            if not np.isfinite(s).all() or np.any(s<0) or np.any(s>1+1e-7) or not np.allclose(s.sum(1),1,atol=1e-5): raise ValueError('invalid probability rows')
            if not np.array_equal(p,s.argmax(1)): raise ValueError('predicted label differs from probability argmax')
            cm=np.zeros((5,5),dtype=np.int64); np.add.at(cm,(y,p),1)
            if not np.array_equal(cm,r['confusion_matrix']): raise ValueError('confusion matrix mismatch')
            raw=raw_metrics(r); adv,_=advanced_metrics(r)
            if not raw: raise ValueError('raw metrics unavailable or inconsistent')
            computed,prec,rec,f1=calc_metrics(y,p,s,cm)
            for key,value in computed.items():
                if not same(value, {**r['metrics'],**adv}.get(key)):
                    errors.append(f"{r['id']}: displayed {key} mismatch")
                if raw.get(key) is not None and not same(value,raw[key]): errors.append(f"{r['id']}: raw {key} mismatch")
                metric_checks+=1
            if r['metrics']['correct_cases']!=int(cm.trace()) or r['metrics']['test_cases']!=len(y): errors.append(f"{r['id']}: incorrect totals")
            for i,x in enumerate(r['classes']):
                vals={'correct':cm[i,i],'support':cm[i].sum(),'missed':cm[i].sum()-cm[i,i],'false_positive':cm[:,i].sum()-cm[i,i],'precision':prec[i],'recall':rec[i],'f1':f1[i]}
                if x['class']!=CLASSES[i] or any(not same(v,x.get(k)) for k,v in vals.items()): errors.append(f"{r['id']}: class {i} mismatch")
                class_count+=1
            if len(r['classes'])!=5: errors.append(f"{r['id']}: class record count")
        except Exception as e: errors.append(f"{r['id']}: {e}")
    batch('Raw vs UI-source metrics, confusion matrices and class results',errors,metric_checks)
    check('Test prediction and class record counts',total==121296 and class_count==210,f'{total:,} predictions; {class_count} class records')
    print('\n--- Training histories and resource coverage ---',flush=True)
    histories={}; originals={}; training={}; validation={}; issues=[]
    for r in rows:
        uid=r['id']
        try:
            h=training_history(r); histories[uid]=not h.empty; originals[uid]=not original_training_history(r).empty
            training[uid]=training_values(r); validation[uid]=advanced_metrics(r)[0].get('validation_accuracy')
            best=r['metrics'].get('validation_macro_f1')
            if 'eval_macro_f1' not in h or not same(pd.to_numeric(h['eval_macro_f1'],errors='coerce').max(),best): issues.append(f'{uid}: history vs validation Macro-F1')
            if 'eval_accuracy' in h and 'eval_macro_f1' in h:
                matched=h.loc[pd.to_numeric(h['eval_macro_f1'],errors='coerce').sub(best).abs()<1e-6,'eval_accuracy'].dropna()
                if len(matched) and not any(same(v,validation[uid]) for v in matched): issues.append(f'{uid}: best-checkpoint validation accuracy')
            if r['method']!='baseline':
                conf=json_file(experiment_dir(r)/'run_config.json',{})
                if not conf: issues.append(f'{uid}: run_config missing')
                for name in ('classification_report.json','confusion_matrix.csv','per_class_metrics.csv'):
                    if not (experiment_dir(r)/name).is_file(): issues.append(f'{uid}: {name} missing')
            t=training[uid]
            if t.get('total_parameters') is not None and t.get('trainable_parameters') is not None:
                if not 0<t['trainable_parameters']<=t['total_parameters']: issues.append(f'{uid}: invalid parameter count')
                if not same(t.get('trainable_percent'),100*t['trainable_parameters']/t['total_parameters'],0.01): issues.append(f'{uid}: inconsistent trainable percent')
        except Exception as e: issues.append(f'{uid}: {e}')
    batch('Training logs and run metadata consistency',issues,len(rows))
    check('Training histories (original or recovered)',sum(histories.values())==42,f'{sum(histories.values())}/42')
    check('Original training histories',sum(originals.values())==42,f'{sum(originals.values())}/42')
    check('Validation accuracy',sum(v is not None for v in validation.values())==42,f'{sum(v is not None for v in validation.values())}/42')
    for key,title in TRAINING.items():
        missing=[r for r in rows if training.get(r['id'],{}).get(key) is None]
        unrecorded=[r for r in missing if training_missing_label(r,key)=='Not recorded']
        unexpected=[r['id'] for r in missing if training_missing_label(r,key)!='Not recorded']
        check(title,not unexpected and len(rows)==42,f'{len(rows)-len(missing)}/42' + (f'; {len(unrecorded)} Not recorded' if unrecorded else '') + (f'; unavailable: {", ".join(unexpected)}' if unexpected else ''))
    print('\n--- Dataset, figures and notebook exports ---',flush=True)
    issues=[]; figure_counts=Counter(); original_paths=set()
    for fig in c['figures']:
        try:
            src=inside(fig['source']); dst=ROOT/'static/figures'/Path(fig['url']).name
            original_paths.add(src.resolve()); figure_counts[fig['group']]+=1
            if not src.is_file() or not dst.is_file(): raise ValueError('original or web copy missing')
            expected_name=hashlib.sha256(src.relative_to(ROOT).as_posix().encode()).hexdigest()[:16]+'.png'
            if dst.name!=expected_name or fig['url']!='app/static/figures/'+dst.name: raise ValueError('unexpected gallery URL')
            with Image.open(src) as im:
                source_size=im.size
                im.verify()
            with Image.open(dst) as im:
                web_size=im.size
                im.verify()
            scale=min(1,3600/max(source_size))
            if any(abs(w-o*scale)>1 for w,o in zip(web_size,source_size)):
                raise ValueError('web-copy dimensions differ from expected resize')
            if not same(round(dst.stat().st_size/1024,1),fig['size_kb'],0.11):
                raise ValueError('web-copy file size differs from catalog')
        except Exception as e: issues.append(f"{fig.get('source')}: {e}")
    expected_counts={'Dataset EDA':34,'Baseline evaluation':7,'LoRA evaluation':5,'Improvement experiments':10}
    raw_images={p.resolve() for directory in (EDA,ROOT/'Results/Baseline_Results',ROOT/'Results/LoRA_Results',IMP) for p in directory.rglob('*') if p.is_file() and p.suffix.lower() in ('.png','.jpg','.jpeg','.webp')}
    batch('Gallery images: file integrity, URL, dimensions and catalog size',issues,len(c['figures']))
    check('All 56 expected figures mapped',dict(figure_counts)==expected_counts and len(c['figures'])==56 and raw_images==original_paths,str(dict(figure_counts)))
    for name,key in [('dataset_overview','overview'),('class_distribution','distribution'),('data_quality_report','quality')]:
        try: check('EDA catalog vs '+name,read_rows(EDA/'tables'/f'{name}.csv')==c[key])
        except Exception as e: result('FAIL',name,str(e))
    required=[EDA/'eda_summary.json']+[EDA/'tables'/f'{n}.csv' for n in ['train_test_class_balance','label_mapping','text_feature_summary_overall','text_feature_medians_by_class','top_unigrams_train','top_bigrams_train','top_trigrams_train','cross_split_repeated_abstracts','conflicting_label_abstracts']]
    required += [IMP/'tables'/f'{n}.csv' for n in ['split_overlap_audit','training_sample_counts','all_experiment_results','final_comparison','best_configuration_per_model','original_baselines','accuracy_improvement','macro_f1_improvement','remaining_experiments']+[f'{m}_comparison' for m in METHODS if m!='baseline']]
    required += [LORA/n for n in ['biomedbert_lora_test_metrics.json','biomedbert_lora_fp16_test_metrics.json','model_comparison_before_quantization.csv','model_comparison.csv']]
    required += [AUDIT/n for n in ['experiment_inventory.csv','shared_output_inventory.csv','recovered_successful_metrics.csv','validation_ranking.csv','export_summary.json']]
    missing=[]
    for p in required:
        try:
            if p.name=='remaining_experiments.csv':
                remaining=pd.read_csv(p)
                ok={'method_id','model_name'}<=set(remaining.columns) and remaining.empty
            else:
                ok=bool(json_file(p,{})) if p.suffix=='.json' else not csv_file(p).empty
            if not ok: missing.append(str(p.relative_to(ROOT)))
        except Exception as e: missing.append(f'{p.name}: {e}')
    batch('Supplementary sources readable (remaining experiments must be empty)',missing,len(required))
    try:
        counts=csv_file(IMP/'tables/training_sample_counts.csv'); check('Training sample counts',counts[['original','oversample','augment']].sum().tolist()==[9817,16335,13125])
        tokens=token_audit(rows); check('Tokenizer length audits',len(tokens)==6 and set(tokens.Architecture)==set(ARCHITECTURES))
        ex=csv_file(AUDIT/'experiment_inventory.csv'); sh=csv_file(AUDIT/'shared_output_inventory.csv')
        check('Notebook 05 experiment audit',len(ex)==36 and ex.audit_pass.astype(str).str.lower().eq('true').all())
        check('Notebook 05 shared output audit',len(sh)==27 and sh.present.astype(str).str.lower().eq('true').all(), 'Historical audit, not a fresh export')
    except Exception as e: result('FAIL','Shared experiment tables',str(e))
    notebooks=list((ROOT/'kaggle').glob('*.ipynb'))
    check('Five expected notebooks present',len(notebooks)==5 and {p.name[:2] for p in notebooks}=={'01','02','03','04','05'},str(len(notebooks)))
    for p in sorted(notebooks):
        try: check('Notebook JSON: '+p.name,isinstance(json_file(p,{}).get('cells'),list)) if p.name[:2]!='01' else result('PASS' if isinstance(json_file(p,{}).get('cells'),list) else 'WARN','Notebook 01 JSON','If incomplete, exported EDA resources checked above; source notebook not fully verifiable.')
        except Exception as e: result('FAIL','Notebook '+p.name,str(e))
    print('\n--- Local model artifacts and smoke tests ---',flush=True)
    issues=[]
    for r in rows:
        try:
            folder=inside(r['model_path']); adapter=r['model_type']=='lora_adapter'
            if not folder.is_dir(): raise ValueError('local model folder missing')
            config=folder/('adapter_config.json' if adapter else 'config.json')
            if not json_file(config,{}): raise ValueError('missing/invalid model config')
            weights=list(folder.glob('adapter_model*.safetensors' if adapter else 'model*.safetensors'))
            if not weights: raise ValueError('no safetensors weights')
            from safetensors import safe_open
            for w in weights:
                with safe_open(str(w),framework='np') as f:
                    if not list(f.keys()): raise ValueError('empty safetensors index')
            if not any((folder/n).is_file() for n in ('tokenizer.json','vocab.txt','tokenizer.model','spiece.model')): raise ValueError('no tokenizer vocabulary')
            if not available(r): raise ValueError('app marks model unavailable')
        except Exception as e: issues.append(f"{r['id']}: {e}")
    batch('Local model artifact files, safetensors headers and availability',issues,len(rows))
    smoke=csv_file(ROOT/'Results/Reports/inference_smoke_test.csv')
    try: check('Historical inference checks',len(smoke)==42 and set(smoke.id)==expected and smoke.ok.astype(str).str.lower().eq('true').all(),'Not fresh inference')
    except Exception as e: result('FAIL','Saved smoke tests',str(e))
    print('\n--- Existing unit tests ---',flush=True)
    proc=subprocess.run([sys.executable,'-B','-m','unittest','discover','-s','tests','-v'],cwd=ROOT,env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'},capture_output=True,text=True)
    print(proc.stdout,proc.stderr,sep='\n',flush=True)
    check('Unit tests',proc.returncode==0 and 'Ran 0 tests' not in proc.stderr and 'skipped=' not in proc.stderr)
    if args.ui:
        print('\n--- Streamlit automated default-state execution ---',flush=True)
        try:
            from streamlit.testing.v1 import AppTest
            # Home is run via entrypoint for navigation registration; internal comparison pages run directly.
            for name in ['app.py','app_pages/prediction.py','app_pages/eda.py','app_pages/experiments.py','app_pages/results.py','app_pages/leaderboard.py','app_pages/classwise.py','app_pages/resources.py','app_pages/about.py']:
                try:
                    app=AppTest.from_file(str(ROOT/name),default_timeout=180).run(timeout=180)
                    errors=[x.message for x in app.exception]
                    check('AppTest '+name,not errors,'; '.join(errors))
                except Exception as e: result('FAIL','AppTest '+name,str(e))
        except ImportError as e: result('FAIL','Streamlit AppTest',str(e))
    else: result('SKIP','Streamlit automated page execution','Use --ui; browser appearance still requires manual inspection.')
    if args.inference:
        print('\n--- Fresh offline inference (42 models sequentially) ---',flush=True)
        from utils.inference import predict_many
        text='This study investigated the association between tumor progression and treatment response in patients with breast cancer. The findings describe clinical outcomes and tumor characteristics.'
        for r in rows:
            if not inside(r['model_path']).is_dir(): result('FAIL','Fresh inference '+r['id'],'Local model missing; remote download disabled'); continue
            try:
                out=predict_many([r],text)[0]; p=out.get('probabilities',{})
                valid=out.get('ok') and set(p)==set(CLASSES) and all(math.isfinite(v) and 0<=v<=1 for v in p.values()) and same(sum(p.values()),1,1e-5) and out.get('label')==max(p,key=p.get)
                check('Fresh inference '+r['id'],valid,out.get('error','') if not valid else out['label'])
            except Exception as e: result('FAIL','Fresh inference '+r['id'],str(e))
    else: result('SKIP','Fresh model inference','Use --inference; no new inference was performed.')
    print('\n=== FINAL AUDIT SUMMARY ===',flush=True)
    print(' | '.join(f'{s}: {COUNTS[s]}' for s in ('PASS','FAIL','WARN','SKIP')),flush=True)
    print('RESULT:', 'CHECK FAILED - review issues above' if COUNTS['FAIL'] else 'ALL EXECUTED CHECKS PASSED - review warnings/skips and manually inspect browser',flush=True)
    print('Scope: exported resources and saved results; source-to-UI data and default-state execution when requested. Image checks validate files and metadata, not pixel equivalence. Not proof of every interactive state, historical training reproducibility, or clinical validity.')
    return int(COUNTS['FAIL']>0)

if __name__=='__main__':
    sys.exit(main())
