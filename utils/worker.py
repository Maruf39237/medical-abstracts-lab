import os
import sys
import json
import time
import tempfile
from pathlib import Path
from contextlib import ExitStack
from utils.common import ROOT, inside, remote_spec, local_model_ready

BASE_ID='microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext'


def run(request):
    start=time.perf_counter()
    row=request['model']; text=request['text']; labels=row['label_map']
    os.environ.setdefault('HF_HUB_DISABLE_XET','1')
    os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoConfig
    import torch
    torch.set_num_threads(max(1,min(4,int(os.getenv('APP_CPU_THREADS','2')))))
    torch.set_num_interop_threads(1)
    with ExitStack() as stack:
        folder=inside(row['model_path'])
        if not local_model_ready(row):
            spec=remote_spec(row)
            if not spec: raise FileNotFoundError('Model directory is missing and no remote source configured.')
            import re
            if not re.fullmatch(r'[0-9a-fA-F]{40}',spec.get('revision','')): raise ValueError('Remote revision must be a 40-character commit SHA.')
            from huggingface_hub import snapshot_download
            sub=spec.get('subfolder','').strip('/')
            if '..' in Path(sub).parts or '\\' in sub: raise ValueError('Invalid remote subfolder')
            names=['*.json','*.safetensors','*.txt','*.model','*.vocab','merges.txt']
            downloaded=snapshot_download(repo_id=spec['repo_id'],revision=spec['revision'],allow_patterns=[f'{sub}/{name}' if sub else name for name in names],max_workers=1)
            folder=Path(downloaded)/sub
        tokenizer=AutoTokenizer.from_pretrained(str(folder),local_files_only=True,trust_remote_code=False,use_fast=True)
        if row['model_type']=='lora_adapter':
            from peft import PeftModel, PeftConfig
            adapter=PeftConfig.from_pretrained(str(folder),local_files_only=True)
            if adapter.base_model_name_or_path!=BASE_ID: raise ValueError('Unexpected LoRA base model; verify adapter configuration.')
            if 'classifier' not in (adapter.modules_to_save or []): raise ValueError('Adapter lacks the saved classification head.')
            base=os.environ.get('BIOMEDBERT_BASE_DIR',BASE_ID)
            if base!=BASE_ID: base=str(Path(base).expanduser().resolve())
            base_kwargs={'local_files_only':base!=BASE_ID or os.getenv('HF_HUB_OFFLINE')=='1','trust_remote_code':False}
            revision=os.getenv('BIOMEDBERT_BASE_REVISION') or getattr(adapter,'revision',None)
            if revision and base==BASE_ID: base_kwargs['revision']=revision
            cfg=AutoConfig.from_pretrained(base,**base_kwargs)
            cfg.num_labels=len(labels);cfg.id2label=dict(enumerate(labels));cfg.label2id={v:i for i,v in enumerate(labels)};cfg.problem_type='single_label_classification';cfg.pad_token_id=tokenizer.pad_token_id
            model=AutoModelForSequenceClassification.from_pretrained(base,config=cfg,torch_dtype=torch.float32,low_cpu_mem_usage=True,weights_only=True,**base_kwargs)
            if model.get_input_embeddings().num_embeddings!=len(tokenizer): model.resize_token_embeddings(len(tokenizer))
            model=PeftModel.from_pretrained(model,str(folder),is_trainable=False,local_files_only=True)
        else:
            model=AutoModelForSequenceClassification.from_pretrained(str(folder),local_files_only=True,trust_remote_code=False,use_safetensors=True,torch_dtype=torch.float32,low_cpu_mem_usage=True)
            actual=[str(model.config.id2label[i]).casefold() for i in range(len(labels))]
            if actual!=[x.casefold() for x in labels]: raise ValueError('Checkpoint class IDs disagree with the exported label map.')
        if model.config.num_labels!=len(labels): raise ValueError('Unexpected classifier output dimension.')
        model.eval()
        encoded=tokenizer(text,truncation=False,padding=False,verbose=False)
        token_count=len(encoded['input_ids']);del encoded
        batch=tokenizer(text,truncation=True,max_length=row['max_length'],return_tensors='pt')
        ready=time.perf_counter()
        with torch.inference_mode():
            logits=model(**batch).logits.float()
            p=torch.softmax(logits,dim=-1)[0].tolist()
        elapsed=time.perf_counter()-ready
        if len(p)!=len(labels) or not all(__import__('math').isfinite(v) for v in p): raise ValueError('Invalid probabilities.')
        return {'label':labels[max(range(len(p)),key=p.__getitem__)],'probabilities':dict(zip(labels,p)),'token_count':token_count,'truncated':token_count>row['max_length'],'inference_ms':round(elapsed*1000,2),'load_seconds':round(ready-start,2),'precision':'FP32 CPU'}

if __name__=='__main__':
    try:
        data=json.load(sys.stdin); result=run(data); print(json.dumps({'ok':True,**result},allow_nan=False))
    except Exception as error:
        print(json.dumps({'ok':False,'error':str(error)[:600]}));sys.exit(1)
