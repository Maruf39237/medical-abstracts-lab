from utils.common import *
from collections import Counter
import csv
import hashlib
import re
import argparse
from PIL import Image


def rows(path):
    if not path.is_file(): return []
    with path.open(encoding='utf-8-sig', newline='') as f: return list(csv.DictReader(f))


def category(filename):
    n = filename.lower()
    for label, keys in [('Dataset & class balance', ('split','class_distribution','class_counts','class_share','balance','class_count')),('Data quality',('duplicate','missing','quality','overlap','empty')),('Text characteristics',('length','word_vs','character','feature','sentence','token')),('Vocabulary & language',('gram','term','wordcloud','word_cloud','lexical','vocab','frequen')),('Confusion matrices',('confusion',)),('ROC & precision-recall',('roc','precision_recall','pr_curve')),('Training history',('history','loss','learning')),('Model comparison',('comparison','ranking','f1','accuracy','metric','heatmap'))]:
        if any(k in n for k in keys): return label
    return 'Other figures'


def run(samples=False):
    warnings=[]
    inventory=rows(ROOT/'Results/Reports/model_inventory.csv')
    if not inventory: raise SystemExit('Results/Reports/model_inventory.csv not found. Run from the organized project.')
    label_data=read_json(ROOT/'Results/Improvement_Results/tables/label_map.json') or read_json(ROOT/'Results/Baseline_Results/tables/label_map.json') or {}
    mapping=label_data.get('id2label')
    if not mapping or set(map(int,mapping))!=set(range(5)) or [str(mapping[str(i)]).casefold() for i in range(5)]!=CLASSES:
        raise SystemExit('Missing or unexpected label map. Verify label IDs in the exported tables before continuing.')
    labels=[mapping[str(i)] for i in range(5)]
    result=[]; seen=set()
    for inv in inventory:
        arch=inv['model_name']; method=inv['method']; uid=f'{arch}::{method}'
        if arch not in ARCHITECTURES or method not in METHODS or uid in seen: raise ValueError(f'Unexpected or duplicate variant: {uid}')
        seen.add(uid)
        folder=inside(inv['model_path'])
        lora=arch==ARCHITECTURES[-1] and method=='baseline'
        if lora:
            adapter=inv['model_type']=='lora_adapter'
            t=ROOT/'Results/LoRA_Results/tables'; p=t/('biomedbert_lora_test_metrics.json' if adapter else 'biomedbert_lora_fp16_test_metrics.json')
            raw=read_json(p,{}) or {}
            hist=read_json(t/'training_history.json',[]) or []
            val=[num(x.get('eval_macro_f1')) for x in hist if isinstance(x,dict)]
            val=[x for x in val if x is not None]
            if val: raw['best_validation_macro_f1']=max(val)
            pred=None if adapter else t/'fp16_test_predictions.csv'
        elif method=='baseline':
            p=folder/'metrics.json'; raw=read_json(p,{}) or {}
            pred=ROOT/'Results/Baseline_Results/tables/test_predictions'/f'{folder.name}_test_predictions.csv'
        else:
            t=ROOT/'Results/Improvement_Results/experiments'/method/arch
            p=t/'metrics.json'; raw=read_json(p,{}) or {}; pred=t/'test_predictions.csv'
        metrics={k:num(raw.get(k)) for k in SCORES if k not in ('validation_macro_f1','correct_cases')}
        metrics['validation_macro_f1']=num(raw.get('validation_macro_f1',raw.get('best_validation_macro_f1')))
        for k in ('total_parameters','trainable_parameters','training_minutes_this_session','training_minutes','peak_gpu_memory_mb','model_files_mb','num_train','num_test','epochs_configured','epochs_completed'):
            metrics[k]=num(raw.get(k))
        cm=raw.get('confusion_matrix'); classes=[]
        try:
            if len(cm)!=5 or any(len(row)!=5 for row in cm): raise ValueError('shape')
            if any(not isinstance(x,(int,float)) or x<0 or int(x)!=x for row in cm for x in row): raise ValueError('counts')
            cm=[[int(x) for x in row] for row in cm]; total=sum(map(sum,cm)); correct=sum(cm[i][i] for i in range(5))
            if total<=0: raise ValueError('empty matrix')
            if metrics['accuracy'] is not None and abs(correct/total-metrics['accuracy'])>0.0002: raise ValueError('accuracy mismatch')
            metrics['correct_cases']=correct; metrics['test_cases']=total
            for i,label in enumerate(labels):
                tp=cm[i][i]; support=sum(cm[i]); predicted=sum(row[i] for row in cm); recall=tp/support if support else None; precision=tp/predicted if predicted else 0.0
                classes.append({'class':label,'correct':tp,'support':support,'missed':support-tp,'false_positive':predicted-tp,'precision':precision,'recall':recall,'f1':2*tp/(support+predicted) if support+predicted else None})
        except (TypeError,ValueError,IndexError,OverflowError) as e:
            warnings.append(f'{uid}: missing or invalid confusion matrix ({e})'); cm=None
        if raw.get('status','success')!='success' or (raw.get('model_name') and raw['model_name']!=arch) or (method!='baseline' and raw.get('method_id')!=method):
            warnings.append(f'{uid}: metrics identity or status mismatch'); metrics={}; classes=[]; cm=None
        if not raw: warnings.append(f'{uid}: saved metrics missing at {p.relative_to(ROOT)}')
        if cm and pred and pred.is_file():
            pairs=rows(pred); true=[0]*5; actual=[[0]*5 for _ in range(5)]
            try:
                for r in pairs:
                    a=int(r['true_label_id']); b=int(r['predicted_label_id']); assert 0<=a<5 and 0<=b<5; actual[a][b]+=1
                if actual!=cm: raise ValueError('prediction counts disagree')
            except (ValueError,KeyError,AssertionError): warnings.append(f'{uid}: predictions and confusion matrix disagree'); metrics={}; classes=[]; cm=None
        artifact_ok=inv['files_present'].lower()=='true' and folder.is_dir()
        if not artifact_ok: warnings.append(f'{uid}: inventory or model directory failed')
        result.append({'id':uid,'architecture':arch,'method':method,'method_name':METHODS[method],'tier':TIERS[arch],'model_path':inv['model_path'],'model_type':inv['model_type'],'max_length':int(inv['max_length']),'artifact_ok':artifact_ok,'size_mb':num(inv['size_mb']),'metrics':metrics,'classes':classes,'confusion_matrix':cm,'metric_source':p.relative_to(ROOT).as_posix(),'evaluation_precision':'FP16 saved evaluation; CPU serving uses FP32' if lora and not adapter else 'Original saved test evaluation','label_map':labels})
    expected={f'{a}::{m}' for a in ARCHITECTURES for m in METHODS}
    if expected-seen: warnings.append('Missing variants: '+', '.join(sorted(expected-seen)))
    groups={'Results/EDA':'Dataset EDA','Results/Baseline_Results':'Baseline evaluation','Results/LoRA_Results':'LoRA evaluation','Results/Improvement_Results':'Improvement experiments'}
    figures=[]; hashes=set(); out=ROOT/'static'/'figures'; out.mkdir(parents=True,exist_ok=True)
    for dirname,group in groups.items():
        for p in sorted((ROOT/dirname).rglob('*')):
            if p.suffix.lower() not in ('.png','.jpg','.jpeg','.webp') or not p.is_file(): continue
            rel=p.relative_to(ROOT).as_posix(); key=hashlib.sha256(rel.encode()).hexdigest()[:16]; dst=out/f'{key}.png'
            try:
                with Image.open(p) as im:
                    im.thumbnail((3600,3600),Image.Resampling.LANCZOS)
                    if im.mode=='RGBA':
                        bg=Image.new('RGB',im.size,'white'); bg.paste(im,mask=im.getchannel('A')); im=bg
                    else: im=im.convert('RGB')
                    # im.save(dst,optimize=True)
                    im.save(dst, dpi=(600, 600), optimize=True)
                digest=hashlib.sha256(dst.read_bytes()).hexdigest()
                if digest in hashes: dst.unlink(); continue
                hashes.add(digest)
                title=re.sub(r'^\d+[_-]+','',p.stem).replace('_',' ').strip().capitalize()
                figures.append({'group':group,'category':category(p.stem),'title':title,'url':'app/static/figures/'+dst.name,'source':rel,'size_kb':round(dst.stat().st_size/1024,1)})
            except Exception as e: warnings.append(f'Figure skipped: {rel} ({e})')
    overview=rows(ROOT/'Results/EDA/tables/dataset_overview.csv')
    quality=rows(ROOT/'Results/EDA/tables/data_quality_report.csv')
    distribution=rows(ROOT/'Results/EDA/tables/class_distribution.csv')
    examples=[]
    if samples:
        from datasets import load_dataset
        ds=load_dataset('TimSchopf/medical_abstracts',split='test',streaming=True)
        counts=Counter()
        original=label_data.get('original_to_id') or label_data.get('original_label_to_model_id',{})
        if not original: raise ValueError('No original_to_id mapping for held-out examples')
        for item in ds:
            lab=int(original[str(item['condition_label'])]); text=str(item['medical_abstract']).strip()
            if counts[lab]<3 and text: examples.append({'text':text,'label':labels[lab]});counts[lab]+=1
            if len(examples)>=15: break
    payload={'dataset':'TimSchopf/medical_abstracts','models':result,'figures':figures,'samples':examples,'labels':labels,'warnings':warnings,'overview':overview,'quality':quality,'distribution':distribution}
    CATALOG.parent.mkdir(exist_ok=True); tmp=CATALOG.with_suffix('.tmp'); tmp.write_text(json.dumps(payload,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(CATALOG)
    keep={Path(f['url']).name for f in figures}
    for stale in out.glob('*.png'):
        if re.fullmatch(r'[0-9a-f]{16}\.png',stale.name) and stale.name not in keep: stale.unlink()
    print(f'Catalog: {len(result)}/42 variants; {sum(r["artifact_ok"] for r in result)} file-ready; {len(figures)} web figures; {len(warnings)} warnings.')
    for w in warnings: print('WARNING:',w)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--samples',action='store_true',help='Optional: download 15 public labeled test abstracts for demo');run(parser.parse_args().samples)
