"""Pin public MPNet assets in a separate resource-qualified C-drive project store."""
from pathlib import Path
import hashlib,json,os,shutil,urllib.request
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'Phase6C_MPNet'
ARTIFACTS=Path('artifacts/Phase6C_MPNet')
REPO='sentence-transformers/all-mpnet-base-v2';REV='e8c3b32edf5434bc2275fc9bab85f82640a19130'
NAMES=['config.json','model.safetensors','tokenizer.json','tokenizer_config.json','special_tokens_map.json','vocab.txt','modules.json','1_Pooling/config.json','config_sentence_transformers.json','sentence_bert_config.json','README.md']
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        while b:=f.read(4*1024**2):h.update(b)
    return h.hexdigest()
def main():
    OUT.mkdir(exist_ok=True)
    for folder in ['src/tests','logs','local','tables','figures']:(OUT/folder).mkdir(parents=True,exist_ok=True)
    assert shutil.disk_usage(ARTIFACTS.anchor).free>55*2**30,'MPNet storage budget requires55GiB free; no protocol reduction'
    ARTIFACTS.mkdir(parents=True,exist_ok=True);model=ARTIFACTS/'model';model.mkdir(exist_ok=True)
    os.environ['HF_XET_CACHE']=str(ARTIFACTS/'xet_cache')
    from huggingface_hub import hf_hub_download,HfApi
    info=HfApi().model_info(REPO,revision=REV,files_metadata=True,token=False)
    assert info.sha==REV
    for name in NAMES:
        blob=Path(hf_hub_download(REPO,name,revision=REV,cache_dir=ARTIFACTS/'hub_cache',token=False));dest=model/name;dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():os.link(blob,dest)
        assert sha(blob)==sha(dest)
        print('ASSET',name,dest.stat().st_size,flush=True)
    expected=next(x.lfs.sha256 for x in info.siblings if x.rfilename=='model.safetensors');assert sha(model/'model.safetensors')==expected
    licensefile=model/'UPSTREAM_DECLARED_APACHE-2.0.txt'
    if not licensefile.exists():licensefile.write_bytes(urllib.request.urlopen('https://www.apache.org/licenses/LICENSE-2.0.txt',timeout=40).read())
    config=json.loads((model/'config.json').read_text());pool=json.loads((model/'1_Pooling/config.json').read_text())
    assert config['hidden_size']==768 and pool['pooling_mode_mean_tokens'] and not pool['pooling_mode_cls_token'] and not pool['pooling_mode_max_tokens']
    plan={'scientific_workspace':str(OUT),'artifact_root':str(ARTIFACTS),'model_directory':str(model),'run_directory':str(ARTIFACTS/'runs'),'D_free_bytes':shutil.disk_usage(ROOT).free,'C_free_bytes_after_model':shutil.disk_usage(ARTIFACTS).free,'required_headroom_before_training_GiB':55,'estimate':'25finalFP32states~11GB +25model/AdamWresume~33GB +atomicwriteheadroom/index/queryembeddings/baseassets~5GB; budget55GiB. No oldfiledeletion, no trainingprotocol/precision/budget change.','model_cache_policy':'PinnedHFcache blob and model asset useNTFShardlinks onC, no duplicateweightcopy; checkpoints/cache pathsencoder-specific.'}
    provenance={'repository':REPO,'revision':REV,'model_card':f'https://huggingface.co/{REPO}/blob/{REV}/README.md','declared_license':info.card_data.get('license') if info.card_data else None,'license_source':'Repositorymodelcard declaresApache2.0; no LICENSE file in pinnedrepo. Standardtext copiedfromhttps://www.apache.org/licenses/LICENSE-2.0.txt andnamed explicitly, not claimed as repo file.','configuration':config,'pooling_configuration':pool,'weight_remote_lfs_sha256':expected,'files':{p.relative_to(model).as_posix():{'bytes':p.stat().st_size,'sha256':sha(p)} for p in model.rglob('*') if p.is_file()},'pooling':'Attention-maskmean thenL2, including nonpad specialtokens per modelcard; training/eval maxlen64 retained instead of modelcarddefault384','precision':'BF16train/FP32evaluation; allmodelstatesFP32; dimensions768'}
    (OUT/'storage_plan.json').write_text(json.dumps(plan,indent=2)+'\n',encoding='utf-8');(OUT/'MODEL_PROVENANCE.json').write_text(json.dumps(provenance,indent=2)+'\n',encoding='utf-8')
    print('PINNED',REV,'weightSHA',expected,'CfreeGiB',shutil.disk_usage(ARTIFACTS).free/2**30,flush=True)
if __name__=='__main__':main()
