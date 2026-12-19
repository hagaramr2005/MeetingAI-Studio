import numpy as np
from ..audio.processing import load_audio
from ..audio.vad import detect
from ..audio.features import extract

def chart(path,result,sensitivity=2.5):
    import matplotlib
    matplotlib.use('Agg'); import matplotlib.pyplot as plt
    y,sr=load_audio(path); vad,t,e,th=detect(y,sr,sensitivity=sensitivity,max_chunk=15); spec,mel,mfcc,hop=extract(y,sr)
    fig,ax=plt.subplots(6,1,figsize=(12,13),layout='constrained'); fig.patch.set_facecolor('#101827'); colors=['#29d3e2','#ad8cf5','#ffb35d','#7ce7a3']
    for a in ax:
        a.set_facecolor('#172235'); a.tick_params(colors='#d3deed'); a.title.set_color('white'); a.xaxis.label.set_color('#d3deed'); a.yaxis.label.set_color('#d3deed')
    step=max(1,len(y)//120000); ax[0].plot(np.arange(0,len(y),step)/sr,y[::step],color=colors[0],lw=.6); ax[0].set(title='Waveform · full recording',ylabel='Amplitude')
    ax[1].plot(t,e,color=colors[0]); ax[1].axhline(th,color=colors[2],ls='--'); ax[1].set(title='RMS energy and adaptive threshold',ylabel='RMS')
    for v in vad: ax[1].axvspan(v['start'],v['end'],alpha=.12,color=colors[0])
    for i,(z,title,extent) in enumerate([(spec,'STFT · first 60 s',[0,spec.shape[1]*hop,0,sr/2]),(mel,'Log-Mel · first 60 s',[0,mel.shape[1]*hop,0,64]),(mfcc,'MFCC · first 60 s',[0,mfcc.shape[1]*hop,0,13])],2):
        ax[i].imshow(z,origin='lower',aspect='auto',extent=extent,cmap='magma'); ax[i].set_title(title)
    ax[2].set_ylabel('Hz'); ax[3].set_ylabel('Mel bin'); ax[4].set_ylabel('Coefficient')
    names=sorted({s['speaker'] for s in result['speaker_turns']})
    for s in result['speaker_turns']:
        i=names.index(s['speaker']); ax[5].broken_barh([(s['start'],s['end']-s['start'])],(i-.35,.7),facecolors=colors[i%4])
    ax[5].set(yticks=list(range(len(names))),yticklabels=names,xlim=(0,max(.1,len(y)/sr)),title='Speaker timeline')
    for a in ax: a.set_xlabel('Seconds')
    return fig

def evaluation_chart(result,training):
    import matplotlib.pyplot as plt
    if 'baseline' not in result and not training.get('history'): return None
    fig,ax=plt.subplots(2,2,figsize=(11,7),layout='constrained'); axes=ax.ravel()
    if 'baseline' in result:
        baseline=result['baseline']; tuned=result['fine_tuned']; ids=[r['meeting'] for r in baseline['meetings']]; x=np.arange(len(ids)); axes[0].bar(x-.19,[100*r['wer'] for r in baseline['meetings']],.38,label='Baseline'); axes[0].bar(x+.19,[100*r['wer'] for r in tuned['meetings']],.38,label='LoRA'); axes[0].set(xticks=x,xticklabels=ids,ylabel='WER (%)',title='Held-out meeting WER'); axes[0].tick_params(axis='x',rotation=45); axes[0].legend()
        axes[1].bar(['Baseline','LoRA'],[baseline['summary']['rtf'],tuned['summary']['rtf']]); axes[1].set(title='Real-time factor',ylabel='Processing seconds / audio seconds')
        m=result.get('speakers',{}).get('meetings',[])
        if m and m[0].get('matrix') and m[0].get('predicted_labels'):
            axes[3].imshow(m[0]['matrix'],cmap='viridis'); axes[3].set(title=f"{m[0]['meeting']} · overlap duration (s)",xticks=range(len(m[0]['predicted_labels'])),xticklabels=m[0]['predicted_labels'],yticks=range(len(m[0]['reference_labels'])),yticklabels=m[0]['reference_labels']); axes[3].tick_params(axis='x',rotation=30)
    history=[h for h in training.get('history',[]) if 'loss' in h and 'step' in h]
    if history: axes[2].plot([h['step'] for h in history],[h['loss'] for h in history]); axes[2].set(title='Observed training loss',xlabel='Optimizer step',ylabel='Loss')
    for a in axes:
        if not a.has_data(): a.set_axis_off(); a.text(.5,.5,'Not evaluated',ha='center',va='center',transform=a.transAxes)
    return fig

def dataset_chart(stats):
    import matplotlib.pyplot as plt
    if not all(k in stats for k in ('train','validation','test')): return None
    fig,ax=plt.subplots(1,3,figsize=(12,3.5),layout='constrained'); splits=['train','validation','test']; ax[0].bar(splits,[stats[s]['accepted_clips'] for s in splits]); ax[0].set(title='Accepted clips',ylabel='Clips')
    durations=[stats[s].get('recording_durations',[]) for s in splits]; ax[1].hist([d/60 for ds in durations for d in ds],bins=12); ax[1].set(title='Recording duration',xlabel='Minutes',ylabel='Recordings')
    h=stats['train'].get('clip_duration_histogram',{}); ax[2].bar(list(h),list(h.values())); ax[2].set(title='Training clip duration',ylabel='Clips'); ax[2].tick_params(axis='x',rotation=45)
    return fig
