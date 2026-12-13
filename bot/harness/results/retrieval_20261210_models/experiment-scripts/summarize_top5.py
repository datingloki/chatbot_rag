import json,pathlib,shutil
out=pathlib.Path('../../outputs/retrieval-results')
for name in ['minilm','e5base','e5large','bgem3']:
 lines=pathlib.Path('experiment_data/top5_'+name+'.log').read_text().splitlines(); path=pathlib.Path(next(x.split('Отчёт: ',1)[1] for x in lines if x.startswith('Отчёт: ')))
 d=json.loads(path.read_text()); assert d['meta']['top_k']==5
 shutil.copy(path,out/(name+'-top5.json'))
 pos=[r['best_score'] for r in d['rows'] if r['expected_action']=='answer' and r['rank'] and r['rank']<=5]
 neg=[r['best_score'] for r in d['rows'] if r['class']=='K4']
 cand=sorted(set([0.,1.]+pos+neg+[min(x+0.00005,1.) for x in pos+neg]))
 def stat(t):return sum(x>=t for x in pos),sum(x>=t for x in neg)
 best=max((t for t in cand if stat(t)[1]<=6),key=lambda t:(stat(t)[0],-stat(t)[1],-t))
 print(name,'t',round(best,5),'answer',str(stat(best)[0])+'/'+str(len(pos)),'K4',str(stat(best)[1])+'/'+str(len(neg)),'t=0.5',stat(.5))
