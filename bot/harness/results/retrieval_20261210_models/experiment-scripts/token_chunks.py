"""Experimental tokenizer-aware chunks, with full embedding-text budget."""
import glob,os
from tokenizers import Tokenizer
from ingest.chunking import ChunkRecord

paths=glob.glob(os.environ['TOKENIZER_FILE'])
if len(paths)!=1: raise RuntimeError(f'expected exactly one tokenizer, found {len(paths)}')
tok=Tokenizer.from_file(paths[0]); tok.no_truncation(); tok.no_padding()
limit=int(os.environ.get('TOKEN_BUDGET','128')); overlap=int(os.environ.get('TOKEN_OVERLAP','20'))
prefix='passage: ' if 'e5' in os.environ.get('RETRIEVAL__DENSE_MODEL','').lower() else ''

def chunk_document(doc,max_chars=900,overlap_chars=150):
    section=' → '.join(p for p in doc.section_path if p)
    header=doc.title if not section else (f'{section}\n{doc.title}' if doc.source!='manual' else section)
    text=doc.text; enc=tok.encode(text,add_special_tokens=False); offsets=[(a,b) for a,b in enc.offsets if b>a]
    result=[]; start=0
    while start<len(offsets):
        lo=start+1; hi=len(offsets); best=start
        while lo<=hi:
            mid=(lo+hi)//2
            s=offsets[start][0]; e=offsets[mid-1][1]
            n=len(tok.encode(prefix+header+'\n'+text[s:e],add_special_tokens=True).ids)
            if n<=limit: best=mid; lo=mid+1
            else: hi=mid-1
        if best==start: raise ValueError(f'header leaves no token budget for {doc.doc_id}')
        s=offsets[start][0]; e=offsets[best-1][1]; body=text[s:e]; i=len(result)
        result.append(ChunkRecord(chunk_id=f'{doc.doc_id}#{i}',doc_id=doc.doc_id,source=doc.source,title=doc.title,url=doc.url,section=section,text=body,embed_text=header+'\n'+body,title_text=header,index=i,meta={k:v for k,v in doc.meta.items() if v is not None}))
        if best==len(offsets): break
        start=max(start+1,best-overlap)
    return result
