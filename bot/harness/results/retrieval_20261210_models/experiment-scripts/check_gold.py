import json
from collections import Counter
from harness.retrieval_eval import DEV,gold,group,words
from ingest.documents import load_manual
from ingest.chunking import chunk_document as chars
from experiments_local.token_chunks import chunk_document as tokens
from functools import reduce
D=load_manual(); cs=[words(c.text) for d in D for c in chars(d)]; ts=[words(c.text) for d in D for c in tokens(d)]
counts=Counter()
for c in map(json.loads,DEV.open()):
 d,e=gold(c)
 if group(c,d,e,None)!='manual': continue
 def reachable(chunks): return any(len(x & w)/len(x)>=.75 for x in e for w in chunks)
 a,b=reachable(cs),reachable(ts); counts[(a,b)]+=1
print(dict(counts),flush=True)
