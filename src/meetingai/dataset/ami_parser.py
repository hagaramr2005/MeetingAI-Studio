import xml.etree.ElementTree as ET
import re,math
from pathlib import Path

def tag(e): return e.tag.rsplit('}',1)[-1]
def attr(e,key,default=None): return next((v for k,v in e.attrib.items() if k.rsplit('}',1)[-1]==key),default)
def times(e):
    try:
        a,b=float(attr(e,'starttime',attr(e,'transcriber_start'))),float(attr(e,'endtime',attr(e,'transcriber_end')))
        if math.isfinite(a) and math.isfinite(b) and 0<=a<b: return a,b
    except (ValueError,TypeError): pass
    return None

def read_words(path):
    result=[]
    for e in ET.parse(path).getroot().iter():
        if tag(e) not in ('w','word','vocalsound','disfmarker','gap','nonword','punc'): continue
        text=''.join(e.itertext()).strip(); t=times(e); ident=attr(e,'id')
        if ident: result.append(dict(id=ident,start=t[0] if t else None,end=t[1] if t else None,text=text if tag(e) in ('w','word') and re.search(r'\w',text) else ''))
    return result

def resolve(href,words):
    ids=re.findall(r'id\(([^)]+)\)',href); index={w['id']:i for i,w in enumerate(words)}
    if not ids or any(i not in index for i in ids): raise ValueError('missing_word_reference')
    a,b=index[ids[0]],index[ids[-1]]
    if b<a: raise ValueError('reversed_word_reference')
    return words[a:b+1]
def parse_speaker(words_path,segments_path,speaker):
    words=read_words(words_path); segments=[]; rejects=[]
    for e in ET.parse(segments_path).getroot().iter():
        if tag(e) not in ('segment','seg'): continue
        ident=attr(e,'id','unknown'); t=times(e)
        if not t: rejects.append(dict(id=ident,reason='invalid_duration')); continue
        try:
            refs=[attr(c,'href') for c in e.iter() if attr(c,'href')]; selected=[]
            if not refs: raise ValueError('missing_word_reference')
            for ref in refs: selected.extend(resolve(ref,words))
            selected=list({w['id']:w for w in selected}.values())
            lexical=[w for w in selected if w['text']]
            if any(w['start'] is None for w in lexical): raise ValueError('missing_word_timestamp')
            lexical.sort(key=lambda w:(w['start'],w['end']))
            if not lexical: raise ValueError('empty_text')
            segments.append(dict(id=ident,speaker=speaker,start=min(t[0],lexical[0]['start']),end=max(t[1],max(w['end'] for w in lexical)),words=lexical))
        except ValueError as ex: rejects.append(dict(id=ident,reason=str(ex))); segments.append(dict(id=ident,speaker=speaker,start=t[0],end=t[1],words=[]))
    return segments,[dict(w,speaker=speaker) for w in words if w['text'] and w['start'] is not None],rejects

def overlap(a,b): return max(0,min(a['end'],b['end'])-max(a['start'],b['start']))
def eligible_words(segment,all_segments):
    others=[s for s in all_segments if s['speaker']!=segment['speaker'] and overlap(s,segment)>0]
    return [w for w in segment['words'] if not any(overlap(w,s)>0 for s in others)]
def clips(segment,all_segments,duration,filter_overlap=True,max_seconds=30):
    if segment['start']<0 or segment['end']>duration+0.01: return [],'audio_boundary'
    if not segment['words']: return [],'empty_or_invalid_words'
    others=[s for s in all_segments if s['speaker']!=segment['speaker'] and overlap(s,segment)>0] if filter_overlap else []
    groups=[]; current=[]; removed=0
    for w in segment['words']:
        if w['end']-w['start']>max_seconds or w['end']>duration: return [],'word_boundary'
        if any(overlap(w,s)>0 for s in others):
            if current: groups.append(current); current=[]
            removed+=1; continue
        if current and (w['end']-current[0]['start']>max_seconds or any(overlap({'start':current[-1]['end'],'end':w['start']},s)>0 for s in others)):
            groups.append(current); current=[]
        current.append(w)
    if current: groups.append(current)
    rows=[dict(start_time=g[0]['start'],end_time=max(w['end'] for w in g),text=' '.join(w['text'] for w in g),word_count=len(g)) for g in groups]
    return rows,('partial_cross_speaker_overlap' if rows else 'cross_speaker_overlap') if removed else None

def combine_compatible(rows,segments,max_gap=.35,max_seconds=30):
    result=[]
    for r in sorted(rows,key=lambda x:(x['start_time'],x['end_time'])):
        if result:
            last=result[-1]; gap=r['start_time']-last['end_time']; interval={'start':last['start_time'],'end':r['end_time']}
            if last['speaker_id']==r['speaker_id'] and 0<=gap<=max_gap and r['end_time']-last['start_time']<=max_seconds and not any(s['speaker']!=r['speaker_id'] and overlap(s,interval)>0 for s in segments):
                last['end_time']=r['end_time']; last['duration']=last['end_time']-last['start_time']; last['text']+=' '+r['text']; last['word_count']+=r['word_count']; continue
        result.append(dict(r))
    return result

def meeting(annotation_root,m):
    root=Path(annotation_root); segments=[]; words=[]; rejected=[]
    for speaker in 'ABCD':
        a=root/'words'/f'{m}.{speaker}.words.xml'; b=root/'segments'/f'{m}.{speaker}.segments.xml'
        s,w,r=parse_speaker(a,b,speaker); segments.extend(s); words.extend(w); rejected.extend(dict(x,speaker=speaker) for x in r)
    return segments,sorted(words,key=lambda w:(w['start'],w['end'],w['speaker'],w['id'])),rejected
