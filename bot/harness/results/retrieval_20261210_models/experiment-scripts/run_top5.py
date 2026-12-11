import os,subprocess,sys
runs=[('minilm','experiment_data/minilm/qdrant','exp_minilm_128','sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2','128'),('e5base','experiment_data/e5base/qdrant','exp_e5base_512','intfloat/multilingual-e5-base','512'),('e5large','experiment_data/e5large/qdrant','exp_e5large_512','intfloat/multilingual-e5-large','512'),('bgem3','experiment_data/bgem3/qdrant','exp_bgem3_512','BAAI/bge-m3','512')]
for name,path,coll,model,limit in runs:
 env=os.environ.copy();env.update({'PYTHONPATH':'.','RETRIEVAL__QDRANT_PATH':path,'RETRIEVAL__COLLECTION':coll,'RETRIEVAL__DENSE_MODEL':model,'RETRIEVAL__DENSE_MAX_TOKENS':limit,'RETRIEVAL__BM25_WEIGHT':'2','RETRIEVAL__TITLE_WEIGHT':'1','PYTHONUNBUFFERED':'1'})
 print('START',name,flush=True)
 with open('experiment_data/top5_'+name+'.log','w') as f:
  subprocess.run([sys.executable,'experiments_local/run_custom.py','harness.retrieval_eval','--top-k','5','--note','top5 threshold '+name],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
 print('DONE',name,flush=True)
