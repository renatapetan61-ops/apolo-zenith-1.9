"""Coletor incremental de materiais com licença aberta (Internet Archive)."""
import os,json,time,hashlib,re,urllib.parse,sys
from pathlib import Path
import requests,boto3
from botocore.config import Config
ROOT=Path("data/education")
UA="ApoloZenith/1.9 education-harvester (+https://github.com/renatapetan61-ops/apolo-zenith-1.9)"
EXT={".pdf",".epub",".txt",".html",".htm",".docx",".odt"}
ALLOW=("creativecommons.org/publicdomain","creativecommons.org/licenses/by/","creativecommons.org/licenses/by-sa/")
DENY=("-nc","-nd","noncommercial","noderivatives")
def get(url,params=None,stream=False):
    for n in range(6):
        try:
            r=requests.get(url,params=params,headers={"User-Agent":UA},timeout=(20,180),stream=stream)
            if r.status_code==429 or r.status_code>=500: time.sleep(min(2**n,60)); continue
            r.raise_for_status(); return r
        except requests.RequestException:
            if n==5: raise
            time.sleep(min(2**n,60))
def main():
    cat=json.loads((ROOT/"materials-360.json").read_text(encoding="utf-8"))
    assert len(cat["subjects"])==360
    required=["EDU_S3_BUCKET","EDU_S3_ACCESS_KEY_ID","EDU_S3_SECRET_ACCESS_KEY"]
    missing=[k for k in required if not os.getenv(k)]
    if missing: raise RuntimeError("Configure secrets: "+", ".join(missing))
    bucket=os.environ["EDU_S3_BUCKET"]
    s3=boto3.client("s3",endpoint_url=os.getenv("EDU_S3_ENDPOINT") or None,region_name=os.getenv("EDU_S3_REGION","us-east-1"),aws_access_key_id=os.environ["EDU_S3_ACCESS_KEY_ID"],aws_secret_access_key=os.environ["EDU_S3_SECRET_ACCESS_KEY"],config=Config(retries={"max_attempts":8,"mode":"standard"}))
    try: state=json.loads(s3.get_object(Bucket=bucket,Key="education/state/progress.json")["Body"].read())
    except Exception as e:
        if getattr(e,"response",{}).get("ResponseMetadata",{}).get("HTTPStatusCode")!=404: raise
        state={"topic":0,"pages":{},"downloaded":0,"skipped":0,"failed":0}
    target=int(os.getenv("EDU_TARGET_FILES","100000000")); batch=int(os.getenv("EDU_BATCH_FILES","1000"))
    if not 1<=batch<=10000: raise ValueError("Lote deve estar entre 1 e 10000")
    def save(): s3.put_object(Bucket=bucket,Key="education/state/progress.json",Body=json.dumps(state).encode(),ContentType="application/json")
    topics=cat["subjects"]; done=0; empty=0
    while done<batch and state["downloaded"]<target and empty<len(topics):
        idx=state["topic"]%len(topics); item=topics[idx]; page=int(state["pages"].get(str(idx),1))
        q=f'mediatype:texts AND (title:"{item["query"]}" OR description:"{item["query"]}")'
        try:
            data=get("https://archive.org/advancedsearch.php",{"q":q,"fl[]":["identifier","title","licenseurl"],"rows":40,"page":page,"output":"json"}).json()
            docs=data.get("response",{}).get("docs",[])
            if not docs:
                state["pages"][str(idx)]=1; state["topic"]=(idx+1)%360; empty+=1; save(); continue
            for d in docs:
                if done>=batch or state["downloaded"]>=target: break
                ident=d.get("identifier")
                if not ident: continue
                try:
                    md=get("https://archive.org/metadata/"+urllib.parse.quote(ident,safe="")).json()
                    lic=(md.get("metadata",{}).get("licenseurl") or d.get("licenseurl") or "").lower()
                    if not any(x in lic for x in ALLOW) or any(x in lic for x in DENY): state["skipped"]+=1; continue
                    candidates=[]
                    for f in md.get("files",[]):
                        name=f.get("name",""); ext=Path(name).suffix.lower()
                        try: size=int(f.get("size",0))
                        except: size=0
                        if ext in EXT and 0<size<=250_000_000: candidates.append((0 if ext==".pdf" else 1 if ext==".epub" else 2,size,name))
                    if not candidates: state["skipped"]+=1; continue
                    filename=sorted(candidates)[0][2]
                    url="https://archive.org/download/"+urllib.parse.quote(ident,safe="")+"/"+urllib.parse.quote(filename,safe="/")
                    response=get(url,stream=True); digest=hashlib.sha256(); chunks=[]; size=0
                    for chunk in response.iter_content(1024*1024):
                        if chunk:
                            size+=len(chunk)
                            if size>250_000_000: raise ValueError("Arquivo maior que 250 MB")
                            digest.update(chunk); chunks.append(chunk)
                    response.close(); sha=digest.hexdigest()
                    hkey=f"education/hashes/{sha[:2]}/{sha}.json"
                    try: s3.head_object(Bucket=bucket,Key=hkey); state["skipped"]+=1; continue
                    except Exception as e:
                        if getattr(e,"response",{}).get("ResponseMetadata",{}).get("HTTPStatusCode")!=404: raise
                    safe=re.sub(r"[^a-z0-9]+","-",item["area"].lower()).strip("-")
                    key=f"education/materials/{idx:03d}-{safe}/{ident}/{Path(filename).name}"
                    s3.put_object(Bucket=bucket,Key=key,Body=b"".join(chunks),ContentType="application/octet-stream")
                    record={"source":"Internet Archive","identifier":ident,"title":d.get("title",""),"area":item["area"],"topic":item["topic"],"level":item["level"],"source_url":"https://archive.org/details/"+ident,"download_url":url,"license":lic,"filename":filename,"size_bytes":size,"sha256":sha}
                    s3.put_object(Bucket=bucket,Key=key+".metadata.json",Body=json.dumps(record,ensure_ascii=False).encode(),ContentType="application/json")
                    s3.put_object(Bucket=bucket,Key=hkey,Body=json.dumps({"key":key}).encode(),ContentType="application/json")
                    state["downloaded"]+=1; done+=1; empty=0
                    print(f'{state["downloaded"]}/{target}: {item["topic"]} — {ident}')
                except Exception as e: state["failed"]+=1; print(f"Falha {ident}: {e}",file=sys.stderr)
                if done%10==0: save()
            state["pages"][str(idx)]=page+1; state["topic"]=(idx+1)%360; save(); time.sleep(1)
        except Exception as e:
            state["failed"]+=1; print(f"Falha na busca {item['topic']}: {e}",file=sys.stderr)
            state["pages"][str(idx)]=page+1; state["topic"]=(idx+1)%360; save(); time.sleep(3)
    save()
    print(json.dumps({"meta":target,"total_baixado":state["downloaded"],"neste_lote":done,"ignorados":state["skipped"],"falhas":state["failed"],"faltam":max(0,target-state["downloaded"])},ensure_ascii=False,indent=2))
if __name__=="__main__": main()
