import json,pathlib
root=pathlib.Path('../../outputs/retrieval-results')
for name in ['minilm','e5-large','e5-base','bge-m3']:
 d=json.loads((root/(name+'.json')).read_text()); rows=d['rows']
 pos=[r['best_score'] for r in rows if r['expected_action']=='answer' and r['rank'] and r['rank']<=5]
 neg=[r['best_score'] for r in rows if r['class']=='K4']
 candidates=sorted(set([0.,1.]+pos+neg+[min(x+0.00005,1.) for x in pos+neg]))
 def stat(t): return (sum(x>=t for x in pos),sum(x>=t for x in neg))
 feasible=[t for t in candidates if stat(t)[1]<=len(neg)*.2]
 best=max(feasible,key=lambda t:(stat(t)[0],-stat(t)[1],-t))
 print(name,'threshold',round(best,5),'answer',f'{stat(best)[0]}/{len(pos)}','K4',f'{stat(best)[1]}/{len(neg)}','default',stat(.5))
