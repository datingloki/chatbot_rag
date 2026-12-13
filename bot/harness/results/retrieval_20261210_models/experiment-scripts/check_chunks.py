from ingest.documents import load_all
from experiments_local.token_chunks import chunk_document,tok,prefix,limit
from collections import Counter
chunks=[c for d in load_all() for c in chunk_document(d)]
lengths=[len(tok.encode(prefix+c.embed_text,add_special_tokens=True).ids) for c in chunks]
assert max(lengths)<=limit
print('chunks',len(chunks),'sources',dict(Counter(c.source for c in chunks)),'max_tokens',max(lengths),'budget',limit,flush=True)
