from pathlib import Path
from functools import lru_cache
import hashlib,json
from .retrieval import load_rows

def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

class ContextBuilder:
    TOP_K=4
    SEM_CAP=650
    VISION_CAP=512
    CONTEXT_CAP=1800
    def __init__(self,root,tokenizers):
        self.KB=Path(root)
        self.tokenizers=tokenizers
        byid=lambda f:{r['id']:r for r in load_rows(self.KB/f)}
        self.PARENTS=byid('structure/parents.jsonl')
        self.BLOCKS=byid('D1_draft/blocks.jsonl')
        self.SEM=byid('D3/semantic_parents.jsonl')
        self.VIEWS={'K0_baseline':byid('D1/search_views.jsonl'),'D3':byid('D3/semantic_search_views.jsonl')}
        self.CAT={r['asset_id']:r for r in load_rows(self.KB/'D3/resolution_catalog.jsonl') if r['kind']=='full'}
    @staticmethod
    def sha(p):return sha(p)
    @lru_cache(maxsize=16384)
    def count(self,s):
        return max(len(t.encode(s,add_special_tokens=False)) for t in self.tokenizers) if s else 0
    def build(self,text_ranking,semantic_ranking):
        s,sm=self.make_sem(semantic_ranking)
        budget=self.CONTEXT_CAP-self.count(s)-16 if s else self.CONTEXT_CAP
        t,st=self.make_text(text_ranking,'K0_baseline',budget,sm['exclude'] if sm else [])
        comb=self.join([t,s])
        if self.count(comb)>self.CONTEXT_CAP:raise ValueError('Context overflow')
        return dict(context=comb,context_sha256=hashlib.sha256(comb.encode()).hexdigest(),context_tokens_max=self.count(comb),selected=st,semantic=sm,image=self.image_spec(sm['asset_id']) if sm else None)

    def join(self, parts):
        return '\n\n'.join((x for x in parts if x))
    
    def fitting(self, parts, s, cap):
        return bool(s) and self.count(self.join(parts + [s])) <= cap
    
    def pg(self, x):
        return ','.join(map(str, x.get('pdf_pages', [])))
    
    def text_candidates(self, view, exclude):
        p = self.PARENTS[view['parent_id']]
        ids = p['block_ids']
        title = ' > '.join(p.get('heading_path', []))
        kept = [b for b in ids if b not in exclude and b in self.BLOCKS]
        if not kept:
            return []
        prefix = f"[D1 | PDF {self.pg(p)} | {p['id']}]\n{title}\n"
        body = p['text'] if len(kept) == len(ids) else self.join([self.BLOCKS[b]['text'] for b in kept])
        result = [(prefix + body, kept, 'parent')]
        if len(kept) == len(ids):
            result.append((prefix + view['body_text'], kept, 'view'))
        return result
    
    def make_text(self, ranking, index, cap, exclude=()):
        parts = []
        selected = []
        seen = set()
        excluded = set(exclude)
        for vid in ranking:
            v = self.VIEWS[index][vid]
            pid = v['parent_id']
            if pid in seen:
                continue
            seen.add(pid)
            for body, ids, scope in self.text_candidates(v, excluded):
                if self.fitting(parts, body, cap):
                    parts.append(body)
                    selected.append({'parent_id': pid, 'view_id': vid, 'scope': scope, 'block_ids': ids})
                    excluded.update(ids)
                    break
            if len(selected) >= self.TOP_K:
                break
        return (self.join(parts), selected)
    
    def make_sem(self, ranking):
        for vid in ranking:
            v = self.VIEWS['D3'][vid]
            p = self.SEM[v['parent_id']]
            section = next((u for u in p['sections'] if u['id'] == v['section_id']))
            warning = p.get('warning') or ''
            prefix = f"[D3 | {p['asset_id']}]\n"
            title = p['title']
            cases = [('parent', p['text'], p['sections']), ('section', self.join([title, section['text'], warning]), [section]), ('view', self.join([title, v['body_text'], '[Trích đoạn, không coi là toàn bộ bảng/sơ đồ.]', warning]), [section])]
            for scope, body, units in cases:
                s = prefix + body
                if self.count(s) <= self.SEM_CAP:
                    excluded = [u['block_id'] for u in units if u.get('block_id') and u['kind'].startswith('source_')] if scope != 'view' else []
                    return (s, {'asset_id': p['asset_id'], 'view_id': vid, 'scope': scope, 'section_ids': [u['id'] for u in units], 'exclude': excluded})
        return ('', None)
    
    def image_spec(self, aid):
        r = self.CAT[aid]
        v = next((v for v in r['variants'] if v['budget'] == self.VISION_CAP))
        assert self.sha(self.KB / v['path']) == v['sha256']
        return {'path': v['path'], 'sha256': v['sha256'], 'asset_id': aid, 'width': v['width'], 'height': v['height'], 'estimated_visual_tokens': v['estimated_visual_tokens'], 'pdf_pages': r['pdf_pages'], 'kind': 'retrieved'}
