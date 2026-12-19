"""Single-GPU LoRA loop. No Trainer, DDP, DeepSpeed or bitsandbytes."""
import csv, math, random, time, os, shutil, json
from pathlib import Path
from ..config import DATA, ART, BASE, atomic_json, digest,CHECKPOINTS
from ..dataset.splits import SPLITS
from ..audio.processing import audio_slice
from ..evaluation.asr_metrics import score, aggregate


def rows_for(split):
    with (DATA/'manifests'/f'{split}_manifest.csv').open(encoding='utf-8') as f:
        rows=list(csv.DictReader(f))
    if not rows or {r['meeting_id'] for r in rows} != set(SPLITS[split]):
        raise ValueError(f'Missing eligible meetings in {split} manifest')
    if any(r['split']!=split or not 0<float(r['duration'])<=30.00001 for r in rows):
        raise ValueError('Invalid split or duration')
    return rows


def batches(rows, batch, seed=42):
    # Deterministic order and batch boundaries permit exact restart at a saved step.
    order=list(range(len(rows))); random.Random(seed).shuffle(order)
    return [order[i:i+batch] for i in range(0,len(order),batch)]


def mask_labels(input_ids, attention_mask, decoder_start):
    ids=input_ids.masked_fill(attention_mask.ne(1),-100)
    if ids.shape[1] and (ids[:,0]==decoder_start).all(): ids=ids[:,1:]
    return ids


def save_directory(path, writer):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.partial')
    if tmp.exists(): shutil.rmtree(tmp)
    tmp.mkdir(); writer(tmp)
    if path.exists(): shutil.rmtree(path)
    tmp.rename(path)


def checkpoint_valid(path):
    try:
        marker=json.loads((path/'COMPLETE.json').read_text())
        return bool(marker) and all((path/name).is_file() and digest(path/name)==value for name,value in marker.items()) and {'state.pt','adapter_model.safetensors','adapter_config.json'}<=set(marker)
    except (OSError,ValueError): return False


def latest(directory):
    paths=[p for p in directory.glob('step-*') if p.name[5:].isdigit()]
    return next((p for p in sorted(paths,key=lambda p:int(p.name[5:]),reverse=True) if checkpoint_valid(p)),None)


def fit(profile='colab_efficient', budget_minutes=240, batch_size=None, stop_after_steps=None):
    import numpy as np, torch
    from transformers import AutoProcessor, WhisperForConditionalGeneration, get_linear_schedule_with_warmup
    from peft import LoraConfig, get_peft_model, PeftModel
    from ..hardware import report
    if not torch.cuda.is_available(): raise RuntimeError('Enable a Kaggle GPU accelerator before training.')
    if profile not in ('smoke_test','colab_efficient'): raise ValueError('Invalid profile')
    smoke=profile=='smoke_test'; root=CHECKPOINTS/profile; root.mkdir(parents=True,exist_ok=True)
    if not smoke and not (CHECKPOINTS/'smoke_test'/'smoke_verified.json').exists(): raise RuntimeError('Smoke training must succeed first')
    hw=report(); device=torch.device('cuda:0'); torch.set_num_threads(min(4,os.cpu_count() or 1)); torch.manual_seed(42); random.seed(42); np.random.seed(42)
    tr=rows_for('train'); va=rows_for('validation')
    if smoke: tr=tr[:2]; va=va[:2]
    saved=root/'run_config.json'
    prior=json.loads(saved.read_text()) if saved.exists() else None
    batch=int(prior['batch'] if prior else (1 if smoke else (batch_size or min(2,hw['recommended_batch']))))
    accum=1 if smoke else max(1,16//batch)
    micro=batches(tr,batch); total=math.ceil(len(micro)/accum)
    lr=1e-4 if smoke else 2e-5
    sig={'protocol':'retrain-v3','learning_rate':lr,'base':BASE,'profile':profile,'batch':batch,'accum':accum,'steps':total,'train_sha':digest(DATA/'manifests'/'train_manifest.csv'),'validation_sha':digest(DATA/'manifests'/'validation_manifest.csv'),'seed':42,'precision':'fp16','rank':8,'versions':{p:hw['versions'][p] for p in ('torch','transformers','peft')}}
    if prior is not None and prior!=sig: raise RuntimeError('Resume settings differ; use the same dependency versions and manifests.')
    atomic_json(saved,sig)
    processor=AutoProcessor.from_pretrained(BASE)
    # Explicitly train without timestamp tokens, same decoding task used for scoring.
    processor.tokenizer.set_prefix_tokens(predict_timestamps=False)
    base=WhisperForConditionalGeneration.from_pretrained(BASE)
    base.config.use_cache=False
    # Frozen encoder, decoder query/value projections only. Generic PEFT avoids input_ids injection.
    targets=[n for n,_ in base.named_modules() if '.decoder.' in n and n.endswith(('.q_proj','.v_proj'))]
    cp=latest(root)
    model=PeftModel.from_pretrained(base,str(cp),is_trainable=True) if cp else get_peft_model(base,LoraConfig(r=8,lora_alpha=16,lora_dropout=.05,target_modules=targets))
    model.to(device)
    params=[p for p in model.parameters() if p.requires_grad]
    trainable_count=sum(p.numel() for p in params); total_count=sum(p.numel() for p in model.parameters())
    if not params or any(p.requires_grad != ('lora_' in n) for n,p in model.named_parameters()): raise RuntimeError('Unexpected trainable parameters')
    opt=torch.optim.AdamW(params,lr=lr,weight_decay=.01)
    sched=get_linear_schedule_with_warmup(opt,num_warmup_steps=int(.05*total),num_training_steps=total)
    scaler=torch.amp.GradScaler('cuda',init_scale=1024.0); step=0; history=[]
    if cp:
        # Only load checkpoints created by this run, not untrusted third-party .pt files.
        state=torch.load(cp/'state.pt',map_location='cpu',weights_only=False)
        if state['signature']!=sig: raise RuntimeError('Checkpoint configuration mismatch')
        opt.load_state_dict(state['optimizer']); sched.load_state_dict(state['scheduler']); scaler.load_state_dict(state['scaler']); step=state['step']; history=state['history']
        random.setstate(state['python_rng']); np.random.set_state(state['numpy_rng']); torch.set_rng_state(state['torch_rng']); torch.cuda.set_rng_state(state['cuda_rng'],0)
        print('Resumed optimizer step',step,flush=True)
        if smoke and step==1: atomic_json(root/'resume_verified.json',{'resumed_from_step':1})
    def make_batch(items, labels=True):
        audio=[audio_slice(DATA/r['audio_path'],float(r['start_time']),float(r['end_time'])) for r in items]
        features=processor.feature_extractor(audio,sampling_rate=16000,return_tensors='pt',return_attention_mask=True)
        result={'input_features':features.input_features.to(device),'attention_mask':features.attention_mask.to(device)}
        if labels:
            tokens=processor.tokenizer([r['text'] for r in items],padding=True,truncation=True,max_length=448,return_tensors='pt')
            ids=mask_labels(tokens.input_ids,tokens.attention_mask,base.config.decoder_start_token_id)
            result['labels']=ids.to(device)
        return result
    def save(step):
        dst=root/f'step-{step:06d}'
        if checkpoint_valid(dst): return dst
        def writer(p):
            model.save_pretrained(p); processor.save_pretrained(p)
            torch.save(dict(signature=sig,step=step,optimizer=opt.state_dict(),scheduler=sched.state_dict(),scaler=scaler.state_dict(),history=history,python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(0)),p/'state.pt')
            atomic_json(p/'COMPLETE.json',{n:digest(p/n) for n in ('state.pt','adapter_model.safetensors','adapter_config.json')})
        save_directory(dst,writer)
        protected={math.ceil(total/2),total} if not smoke else {1,total}
        others=[p for p in root.glob('step-*') if p.name[5:].isdigit() and int(p.name[5:]) not in protected]
        for p in sorted(others,key=lambda p:int(p.name[5:]))[:-2]: shutil.rmtree(p)
        return dst
    start=time.monotonic(); initial_step=step; model.train(); opt.zero_grad(set_to_none=True)
    print(f'{profile}: {len(tr)} train clips, {len(va)} validation clips, {total} optimizer steps, batch={batch}, accumulation={accum}',flush=True)
    for i in range(step,total):
        group=micro[i*accum:(i+1)*accum]
        for retry in range(5):
            running=0.
            for ids in group:
                inputs=make_batch([tr[j] for j in ids])
                with torch.autocast('cuda',dtype=torch.float16): loss=model(**inputs,use_cache=False).loss
                if not torch.isfinite(loss): raise RuntimeError('Nonfinite loss')
                running+=float(loss.detach()); scaler.scale(loss/len(group)).backward()
            scaler.unscale_(opt)
            finite=all(p.grad is None or torch.isfinite(p.grad).all() for p in params)
            if finite and not any(p.grad is not None and p.grad.abs().sum()>0 for p in params): raise RuntimeError('No nonzero LoRA gradient')
            if finite: torch.nn.utils.clip_grad_norm_(params,1.0)
            previous_scale=scaler.get_scale(); scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
            if scaler.get_scale()>=previous_scale and finite:
                sched.step(); break
            print('FP16 overflow; retrying same optimizer step with lower loss scale',flush=True)
        else: raise RuntimeError('Repeated FP16 overflow')
        step=i+1; history.append({'step':step,'loss':running/len(group)})
        elapsed=time.monotonic()-start
        if step%10==0 or step==1 or step==total: print(f'Step {step}/{total} | loss={history[-1]["loss"]:.4f} | observed ETA {(total-step)*elapsed/max(1,step-initial_step)/60:.1f} min',flush=True)
        stop=bool((budget_minutes and elapsed>=budget_minutes*60) or (stop_after_steps and step>=stop_after_steps))
        if step%25==0 or step in (math.ceil(total/2),total) or stop or smoke: save(step)
        if stop and step<total:
            atomic_json(root/'training_status.json',{'complete':False,'profile':profile,'steps':step,'total_steps':total,'epoch':step/total,'history':history,'hardware':hw}); return False
    save(step)
    if not smoke:
        from scripts.kaggle_run import recovery_zip
        print('Optimizer checkpoint recovery:',recovery_zip(),flush=True)
    # Load independently saved adapters for full validation. No test data accessed here.
    del model,base,opt,sched,scaler,params
    import gc; gc.collect(); torch.cuda.empty_cache()
    candidates=[root/f'step-{i:06d}' for i in sorted({math.ceil(total/2),total})]
    selection=[]; best=float('inf'); best_predictions=None; baseline_validation=None
    if not smoke:
        from ..evaluation.validation import evaluate_validation
        baseline_validation=evaluate_validation(None)['summary']['wer']
        print('Baseline validation meeting WER',baseline_validation,flush=True)
    for candidate in candidates:
        if not checkpoint_valid(candidate): raise RuntimeError(f'Invalid selection checkpoint: {candidate}')
        if not smoke:
            report=evaluate_validation(candidate)
            predictions=report['meetings']
            wer=report['summary']['wer']
            atomic_json(root/(candidate.name+'-validation.json'),report)
        else:
            val_path=root/(candidate.name+'-validation.json')
            candidate_hash=digest(candidate/'adapter_model.safetensors')
            cached=json.loads(val_path.read_text()) if val_path.exists() else {}
            predictions=cached.get('predictions',[]) if cached.get('adapter_sha')==candidate_hash and cached.get('validation_sha')==sig['validation_sha'] else []
            if len(predictions)!=len(va):
                base=WhisperForConditionalGeneration.from_pretrained(BASE,torch_dtype=torch.float16)
                model=PeftModel.from_pretrained(base,str(candidate)).merge_and_unload().to(device).eval()
                for j in range(len(predictions),len(va),max(1,min(batch,4))):
                    part=va[j:j+max(1,min(batch,4))]; inputs=make_batch(part,False)
                    inputs['input_features']=inputs['input_features'].half()
                    with torch.inference_mode(): output=model.generate(**inputs,num_beams=1,do_sample=False,max_new_tokens=440,return_timestamps=False)
                    predictions.extend({'meeting_id':r['meeting_id'],'reference':r['text'],'hypothesis':h} for r,h in zip(part,processor.batch_decode(output,skip_special_tokens=True)))
                    if len(predictions)%100==0 or len(predictions)==len(va): atomic_json(val_path,{'adapter_sha':candidate_hash,'validation_sha':sig['validation_sha'],'predictions':predictions})
                del model,base; gc.collect(); torch.cuda.empty_cache()
            wer=aggregate([score(r['reference'],r['hypothesis']) for r in predictions])['wer']
        if wer is None: raise RuntimeError('No validation reference words')
        selection.append({'checkpoint':candidate.name,'wer':wer}); print('Validation WER',candidate.name,wer,flush=True)
        if wer<best:
            best=wer; best_predictions=predictions
            def write_adapter(p):
                for f in candidate.iterdir():
                    if f.is_file() and f.name not in ('state.pt','COMPLETE.json'): shutil.copyfile(f,p/f.name)
            save_directory(root/'final_adapter',write_adapter)
    atomic_json(root/'validation_predictions.json',{'references':[r['reference'] for r in best_predictions],'hypotheses':[r['hypothesis'] for r in best_predictions],'rows':best_predictions})
    atomic_json(root/'training_status.json',{'complete':True,'profile':profile,'steps':total,'epoch':1,'history':history,'validation':{'validation_wer':best,'baseline_validation_wer':baseline_validation,'protocol':'clip_smoke' if smoke else 'full_validation_meetings'},'adapter_sha256':digest(root/'final_adapter'/'adapter_model.safetensors'),'selection':selection,'hardware':hw,'trainable':trainable_count,'total':total_count})
    if smoke:
        if not any(r['hypothesis'].strip() for r in best_predictions): raise RuntimeError('Reloaded smoke model produced empty validation text')
        if initial_step!=1 and not (root/'resume_verified.json').exists(): raise RuntimeError('Smoke resume not exercised; remove only smoke checkpoints and retry')
        atomic_json(root/'resume_verified.json',{'resumed_from_step':1,'final_step':total})
        atomic_json(root/'smoke_verified.json',{'steps':total,'reload_generation':True,'validation_wer':best})
    return True
