"""Reference evaluator. Does not send keys or evidence to a model."""
import json,re,unicodedata,argparse
from collections import Counter,defaultdict
from pathlib import Path
INPUT_KEYS=('id','question','description','options','question_type')
def project(q):
    return {k:q.get(k) for k in INPUT_KEYS}
def normalize(s):
    return unicodedata.normalize('NFC',s).strip().casefold()
def parse(raw,q):
    kind=q['question_type']; allowed=set(q['options'])
    labels=''.join(sorted(k for k in allowed if re.fullmatch('[A-Z]',k)))
    pat='['+labels+labels.lower()+']' if labels else '(?!)'
    if not isinstance(raw,str):
        if kind=='true_false' and type(raw) is bool: return raw
        if kind=='multi_answer' and isinstance(raw,list):
            parts=raw
        else: return None
    else:
        s=re.sub(r"(?:<\|im_end\|>|<\|endoftext\|>)\s*$", "", raw.strip())
        s=re.sub(r"(?:<\|im_end\|>|<\|endoftext\|>)\s*$", "", s).strip()
        # Only use an explicitly marked final answer, never harvest letters from reasoning.
        matches=list(re.finditer(r'(?im)^\s*(?:ANSWER|ĐÁP ÁN)\s*:\s*([^\r\n]+)\s*$',s))
        if matches:
            if s[matches[-1].end():].strip(): return None
            s=matches[-1].group(1).strip()
        s=s.replace('<|im_end|>','').replace('<|endoftext|>','').strip()
        if kind=='true_false':
            v=normalize(s).rstrip('.')
            if v in ('true','đúng'): return True
            if v in ('false','sai'): return False
            for label,option in q['options'].items():
                value=normalize(option)
                if v in (label.casefold(),label.casefold()+'. '+value):
                    if value in ('true','đúng'):return True
                    if value in ('false','sai'):return False
            return None
        if kind=='single_choice':
            m=re.fullmatch(rf'({pat})\.?',s)
            if m and m[1].upper() in allowed: return m[1].upper()
            # Permit label + exact option text; reject misleading or extra content.
            m=re.fullmatch(rf'({pat})[.):]\s*(.+)',s)
            if m and m[1].upper() in allowed and normalize(m[2])==normalize(q['options'][m[1].upper()]): return m[1].upper()
            return None
        if kind!='multi_answer': return None
        if s.startswith('['):
            try: parts=json.loads(s)
            except ValueError: return None
        else:
            s=s[:-1].rstrip() if s.endswith('.') else s
            if not re.fullmatch(rf'{pat}(?:\s*[,;]\s*{pat})*',s): return None
            parts=re.split(r'\s*[,;]\s*',s)
    if not isinstance(parts,list) or not all(isinstance(x,str) and re.fullmatch(pat,x.strip()) for x in parts): return None
    parts=[x.strip().upper() for x in parts]
    if not 1<=len(parts)<=len(allowed) or len(set(parts))!=len(parts) or not set(parts)<=allowed: return None
    return sorted(parts)
def is_correct(parsed,q):
    if parsed is None: return False
    a=q['answer']; return parsed==sorted(a) if q['question_type']=='multi_answer' else type(parsed)==type(a) and parsed==a
def evaluate(qs,preds):
    expected={q['id'] for q in qs}; unknown=set(preds)-expected
    if unknown: raise ValueError(f'Unknown prediction IDs: {len(unknown)}')
    stats=defaultdict(Counter)
    for q in qs:
        missing=q['id'] not in preds; parsed=None if missing else parse(preds[q['id']],q)
        for k in ('overall',q['question_type']):
            c=stats[k];c['total']+=1;c['correct']+=is_correct(parsed,q);c['invalid']+=parsed is None and not missing;c['missing']+=missing
    return {k:{**v,'accuracy':v['correct']/v['total'],'invalid_rate':v['invalid']/v['total']} for k,v in stats.items()}
def main():
    ap=argparse.ArgumentParser();ap.add_argument('questions');ap.add_argument('predictions');args=ap.parse_args()
    qs=json.loads(Path(args.questions).read_text());preds=json.loads(Path(args.predictions).read_text())
    if isinstance(preds,list):
        ids=[x['id'] for x in preds]
        if len(ids)!=len(set(ids)): raise ValueError('Duplicate prediction IDs')
        preds={x['id']:x['prediction'] for x in preds}
    print(json.dumps(evaluate(qs,preds),indent=2,ensure_ascii=False))
if __name__=='__main__': main()
