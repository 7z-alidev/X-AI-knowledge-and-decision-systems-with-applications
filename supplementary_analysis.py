"""Supplementary Tables S5-S7: RRF vs interleaved / BM25, sensitivity to kappa and lambda, 15-candidate pool.
Run from the repository root: python supplementary_analysis.py"""
import os
ROOT = os.path.dirname(os.path.abspath(__file__))
import sys, json, math
sys.path.insert(0, ROOT)
from utils.data_utils import load_dataset, build_pool, build_bm25_index, legacy_pool, task_type, normalize_text, tokenize, rank_positions
from utils.metrics_calculator import paired_mcnemar, passage_contains_any, has_span_answer, first_hit_rank, paired_difference_ci, coverage_and_mrr
from utils.prompt_utils import format_evidence_pool
from utils.calculate_tokens import count_tokens
sys.path.insert(0, ROOT)
from paper_assets import holm
DS=['triviaqa','nq','hotpotqa','wikimultihopqa']
root=ROOT
def ans(q): return q['answer'] if isinstance(q['answer'],list) else [q['answer']]
def h3(r): return 1 if (r or 99)<=3 else 0
def reorder(pool,kappa,lam):
    return sorted(pool,key=lambda p:(-(2*(1-lam)/(kappa+p['source_rank'])+2*lam/(kappa+p['bm25_rank'])),p['concat_rank']))
out={}
for d in DS:
    data=load_dataset(d,data_root=root)
    B=build_bm25_index(data,5,5); B15=build_bm25_index(data,10,5)
    R={'rrf':[],'inter':[],'bm25':[],'orig':[]}
    kap={k:[] for k in [1,5,10,30,60,100,300,1000]}; topset={k:[] for k in kap}
    lam={l:[] for l in [0,0.25,0.5,0.75,1.0]}
    s15_cov=[]; spec_cov=[]; s15_h=[]; tok15=0; tokx=0; n=0
    for q in data:
        A=ans(q)
        pool,_=build_pool(q['question'],q['wiki_retrieval'],q['google_retrieval'],w=5,g=5,bm25_index=B)
        # 15-candidate variant
        p15,_=build_pool(q['question'],q['wiki_retrieval'],q['google_retrieval'],w=10,g=5,bm25_index=B15)
        p15=p15[:10]
        tok15+=count_tokens(format_evidence_pool(p15)); tokx+=count_tokens(format_evidence_pool(pool))
        if not has_span_answer(A): continue
        n+=1
        txt=lambda P:[p['contents'] for p in P]
        lp,_=legacy_pool(q['wiki_retrieval'],q['google_retrieval'])
        R['rrf'].append(first_hit_rank(txt(pool),A))
        R['orig'].append(first_hit_rank(txt(lp),A))
        R['inter'].append(first_hit_rank(txt(sorted(pool,key=lambda p:(p['source_rank'],0 if p['source']=='wiki' else 1))),A))
        R['bm25'].append(first_hit_rank(txt(sorted(pool,key=lambda p:p['bm25_rank'])),A))
        base=set(p['concat_rank'] for p in reorder(pool,60,0.5)[:3])
        for k in kap:
            P=reorder(pool,k,0.5); kap[k].append(first_hit_rank(txt(P),A))
            topset[k].append(set(p['concat_rank'] for p in P[:3])!=base)
        for l in lam: lam[l].append(first_hit_rank(txt(reorder(pool,60,l)),A))
        spec_cov.append(1 if any(passage_contains_any(p['contents'],A) for p in pool) else 0)
        s15_cov.append(1 if any(passage_contains_any(p['contents'],A) for p in p15) else 0)
        s15_h.append(first_hit_rank(txt(p15),A))
    o={'n':n}
    for other in ['inter','bm25','orig']:
        a=[h3(r) for r in R[other]]; b=[h3(r) for r in R['rrf']]
        mc=paired_mcnemar(a,b)
        o['rrf_vs_'+other]=dict(diff=100*(sum(b)-sum(a))/n, rrf_only=mc['c_b_only'], other_only=mc['b_a_only'], p=mc['p_value'], ci=paired_difference_ci(a,b,n_boot=1000,seed=0), other_cov3=100*sum(a)/n, rrf_cov3=100*sum(b)/n)
    o['kappa']={k:dict(cov3=100*sum(h3(r) for r in v)/n, mrr=coverage_and_mrr(v)['mrr'], changed=sum(topset[k])) for k,v in kap.items()}
    o['lambda']={l:dict(cov3=100*sum(h3(r) for r in v)/n, cov1=coverage_and_mrr(v)['cov@1'], mrr=coverage_and_mrr(v)['mrr']) for l,v in lam.items()}
    mc=paired_mcnemar(spec_cov,s15_cov)
    a=[h3(r) for r in R['rrf']]; b=[h3(r) for r in s15_h]; mc3=paired_mcnemar(a,b)
    o['s7']=dict(cov_spec=100*sum(spec_cov)/n, cov15=100*sum(s15_cov)/n, diff=100*(sum(s15_cov)-sum(spec_cov))/n, only15=mc['c_b_only'], onlyspec=mc['b_a_only'], p=mc['p_value'],
                 cov3_spec=100*sum(a)/n, cov3_15=100*sum(b)/n, p3=mc3['p_value'], tok_x=tokx/len(data), tok15=tok15/len(data))
    out[d]=o
    print(d, json.dumps({k:v for k,v in o.items() if k!='lambda'},default=str)[:900])
for key in ['rrf_vs_inter','rrf_vs_bm25','rrf_vs_orig']:
    adj=holm([out[d][key]['p'] for d in DS])
    for d,a in zip(DS,adj): out[d][key]['p_holm']=a
adj=holm([out[d]['s7']['p'] for d in DS])
for d,a in zip(DS,adj): out[d]['s7']['p_holm']=a
json.dump(out,open(os.path.join(ROOT,'results','offline','supplementary.json'),'w'),indent=1,default=str)
