import os,runpy,sys
from fastembed import TextEmbedding
from fastembed.common.model_description import PoolingType, ModelSource
TextEmbedding.add_custom_model(model='intfloat/multilingual-e5-base',pooling=PoolingType.MEAN,normalization=True,sources=ModelSource(hf='Xenova/multilingual-e5-base'),dim=768,model_file='onnx/model.onnx')
TextEmbedding.add_custom_model(model='BAAI/bge-m3',pooling=PoolingType.CLS,normalization=True,sources=ModelSource(hf='Xenova/bge-m3'),dim=1024,model_file='onnx/model.onnx',additional_files=['onnx/model.onnx_data'])
if len(sys.argv)<2: raise SystemExit('module required')
module=sys.argv[1]; sys.argv=sys.argv[1:]
if os.environ.get("TOKEN_CHUNKING"):
    import ingest.chunking as chunks
    from experiments_local.token_chunks import chunk_document
    chunks.chunk_document=chunk_document
runpy.run_module(module,run_name='__main__')
if os.environ.get('TOKEN_CHUNKING') and module=='ingest.build_index':
    import hashlib,json
    from polybot.settings import Settings
    from polybot.retrieval.store import manifest_path
    path=manifest_path(Settings().retrieval)
    manifest=json.loads(path.read_text())
    from experiments_local.token_chunks import tok,limit,overlap,paths
    manifest['token_chunking']={'budget':limit,'overlap':overlap,'tokenizer_sha256':hashlib.sha256(open(paths[0],'rb').read()).hexdigest(),'algorithm':'full embedding text, offset windows v1'}
    manifest['version']=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()[:12]
    path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    print('Token index manifest updated:',manifest['version'],flush=True)
