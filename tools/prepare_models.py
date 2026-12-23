"""Download pinned public files and reconstruct local inference artifacts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
PI="22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0"
SMOL="5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6"
VLM="4cde9d208e19519c36917aa170fffc7e381aa0ad"
TOKEN_URL="https://storage.googleapis.com/big_vision/paligemma_tokenizer.model"
FINETUNED="23cc461689082b979748c8f9e95d36ef22fe46e3fd147ee3b183ba6393f2a35c"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def check(path,digest):
    if not path.is_file() or sha(path)!=digest:
        raise ValueError(f"Missing or mismatched file: {path}. Check the revision and available space.")


def fetch(repo,revision,folder,name,digest=None):
    target=folder/name
    if not target.is_file():
        from huggingface_hub import hf_hub_download
        print("Downloading",repo,name,flush=True)
        hf_hub_download(repo,filename=name,revision=revision,local_dir=folder)
    if digest:
        check(target,digest)
    return target


def install(path,writer,digest):
    if path.exists():
        check(path,digest)
        return
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        stage=Path(tmp)/path.name
        with stage.open("wb") as f:
            writer(f)
        check(stage,digest)
        stage.replace(path)


def pi05(download_only=False):
    base=ROOT/"models/pi05_base"
    tok=base/"tokenizer"
    tok.mkdir(exist_ok=True,parents=True)
    def download(f):
        with urllib.request.urlopen(TOKEN_URL,timeout=120) as stream:
            shutil.copyfileobj(stream,f)
    def convert(f):
        os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION","python")
        from transformers.utils import sentencepiece_model_pb2
        from transformers.convert_slow_tokenizer import generate_merges
        from tokenizers import Tokenizer
        data=json.loads((ROOT/"tools/tokenizer-template.json").read_bytes())
        proto=sentencepiece_model_pb2.ModelProto.FromString((tok/"tokenizer.model").read_bytes())
        pieces=[("\t",0.0) if p.piece=="<0x09>" else (p.piece,p.score) for p in proto.pieces]
        vocab={s:i for i,(s,_) in enumerate(pieces)}
        data["model"].update(vocab=vocab,merges=generate_merges(vocab,pieces))
        tokenizer=Tokenizer.from_str(json.dumps(data,ensure_ascii=False))
        f.write(tokenizer.to_str(pretty=True).encode("utf8"))
    install(tok/"tokenizer.model",download,"8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6")
    if not download_only:
        install(tok/"tokenizer.json",convert,"b6582269707de71b7c478645a62438356a8be0081b9974f3acb2141e071f67a8")
    install(tok/"tokenizer_config.json",
            lambda f: f.write((ROOT/"tools/pi05-tokenizer-config.json").read_bytes()),
            "a9586f75121aedb041219078158fa41f7e734223aa88009817576c5b9ff7bf1b")
    fetch("lerobot/pi05_base",PI,base,"config.json","367869712a2847c27e95c431ecb03f17bec4eee01a63995e2fb2d91940752b53")
    fetch("lerobot/pi05_base",PI,base,"model.safetensors","0eb11ca9587678c1d2ef8cf32807c29f8ce53a2bfdfc1aa4a4c96f16fca59b0f")
    print("PI05 source files verified" if download_only else "Verified PI05 and tokenizer")


def header(f):
    n=int.from_bytes(f.read(8),"little")
    if not 1<=n<=10000000:
        raise ValueError("Bad safetensors header")
    data=f.read(n)
    return json.loads(data),n+8,n.to_bytes(8,"little")+data


def tensor(f,index,offset,key):
    start,end=index[key]["data_offsets"]
    f.seek(offset+start)
    return f.read(end-start)


def make_patch(base,tuned,folder):
    """Packaging only. Store exactly the local tensors that changed."""
    check(tuned,FINETUNED)
    sizes={}
    with base.open("rb") as src,tuned.open("rb") as dst,(folder/"updated.bin").open("wb") as out:
        original,pos,_=header(src)
        result,off,raw=header(dst)
        out.write(raw)
        for k in result:
            if k=="__metadata__":
                continue
            data=tensor(dst,result,off,k)
            if data!=tensor(src,original,pos,k):
                sizes[k]=len(data)
                out.write(data)
    (folder/"updated.json").write_text(json.dumps(sizes),encoding="utf8")


def smol():
    folder=ROOT/"models/so101_smolvla"
    vlm=ROOT/"models/smolvlm2-500m"
    for name in ("config.json","generation_config.json","added_tokens.json","special_tokens_map.json",
                 "chat_template.json","merges.txt","vocab.json","preprocessor_config.json",
                 "processor_config.json","tokenizer_config.json","tokenizer.json","model.safetensors"):
        digest="b9bfd456c9472c0acd5719d6e514c4b859891af205ee1a736552fd3497b8b0c3" if name=="model.safetensors" else None
        fetch("HuggingFaceTB/SmolVLM2-500M-Video-Instruct",VLM,vlm,name,digest)
    def reconstruct(out):
        base=fetch("lerobot/smolvla_base",SMOL,ROOT/"models/smolvla_base","model.safetensors",
                   "7cd549ac2351fb069c0ddb3c34ad2d09cfc92b56a15dccdfc2e41467aaca01eb")
        sizes=json.loads((folder/"updated.json").read_bytes())
        with base.open("rb") as src,(folder/"updated.bin").open("rb") as patch:
            original,pos,_=header(src)
            result,_,raw=header(patch)
            out.write(raw)
            offsets={}
            for key,n in sizes.items():
                offsets[key]=patch.tell()
                patch.seek(n,1)
            keys=sorted(set(result)-{"__metadata__"},key=lambda k:result[k]["data_offsets"][0])
            for key in keys:
                if key in offsets:
                    patch.seek(offsets[key])
                    out.write(patch.read(sizes[key]))
                else:
                    out.write(tensor(src,original,pos,key))
    install(folder/"model.safetensors",reconstruct,FINETUNED)
    print("Verified SO-101 SmolVLA")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("model",choices=["pi05","smol","all"])
    parser.add_argument("--download-only", action="store_true",
                        help="Defer PI05 tokenizer conversion to the Linux training environment")
    args=parser.parse_args()
    if args.model in ("smol","all"):
        smol()
    if args.model in ("pi05","all"):
        pi05(args.download_only)
