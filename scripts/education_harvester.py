"""Download incremental de materiais com licença aberta do Internet Archive.
Os arquivos são publicados como artefatos do GitHub Actions; sem Secrets ou serviços externos.
"""
import hashlib,json,os,re,sys,time,urllib.parse
from pathlib import Path
import requests

ROOT=Path("data/education")
OUT=Path("education-downloads")
MANIFEST=OUT/"batch-manifest.jsonl"
UA="ApoloZenith-Education-Harvester/1.9 (public open educational resources)"
EXT={".pdf",".epub",".txt",".html",".htm",".docx",".odt"}
ALLOWED=("creativecommons.org/publicdomain","creativecommons.org/licenses/by/","creativecommons.org/licenses/by-sa/")

def get(url,params=None,stream=False):
    for attempt in range(6):
        try:
            r=requests.get(url,params=params,stream=stream,headers={"User-Agent":UA},timeout=(20,180))
            if r.status_code==429 or r.status_code>=500:
                r.close(); time.sleep(min(2**attempt,60)); continue
            r.raise_for_status(); return r
        except requests.RequestException:
            if attempt==5: raise
            time.sleep(min(2**attempt,60))
    raise RuntimeError("Servidor indisponível")

def main():
    topics=json.loads((ROOT/"materials-360.json").read_text(encoding="utf-8"))["subjects"]
    if len(topics)!=360: raise RuntimeError("Catálogo precisa conter 360 tópicos")
    target=int(os.getenv("EDU_TARGET_FILES","100000000"))
    limit=int(os.getenv("EDU_BATCH_FILES","250"))
    if not 1<=limit<=10000: raise ValueError("Lote deve estar entre 1 e 10000")
    ROOT.mkdir(parents=True,exist_ok=True); OUT.mkdir(parents=True,exist_ok=True)
    state_file=ROOT/"progress.json"
    state=json.loads(state_file.read_text()) if state_file.exists() else {"target":target,"downloaded":0,"topic_index":0,"pages":{},"failed":0,"skipped":0}
    if state["target"]!=target: raise RuntimeError("Meta do progresso incompatível")
    seen=set()
    if MANIFEST.exists():
        for line in MANIFEST.read_text(encoding="utf-8").splitlines():
            try: seen.add(json.loads(line)["sha256"])
            except (ValueError,KeyError): pass
    count=0; empty=0
    with MANIFEST.open("a",encoding="utf-8") as manifest:
        while count<limit and state["downloaded"]<target and empty<len(topics):
            ti=state["topic_index"]%len(topics); topic=topics[ti]; page=int(state["pages"].get(str(ti),1))
            qtext=topic["query"].replace('"'," ")
            query=f'mediatype:texts AND (title:"{qtext}" OR description:"{qtext}")'
            try:
                data=get("https://archive.org/advancedsearch.php",{"q":query,"fl[]":["identifier","title","licenseurl"],"rows":50,"page":page,"output":"json"}).json()
                docs=data.get("response",{}).get("docs",[])
                if not docs:
                    state["pages"][str(ti)]=1; state["topic_index"]=(ti+1)%len(topics); empty+=1
                else:
                    for doc in docs:
                        if count>=limit or state["downloaded"]>=target: break
                        ident=doc.get("identifier")
                        if not ident: continue
                        try:
                            md=get("https://archive.org/metadata/"+urllib.parse.quote(ident,safe="")).json()
                            info=md.get("metadata",{})
                            lic=(info.get("licenseurl") or doc.get("licenseurl") or "").lower()
                            if not any(x in lic for x in ALLOWED):
                                state["skipped"]+=1; continue
                            candidates=[]
                            for f in md.get("files",[]):
                                name=f.get("name",""); ext=Path(name).suffix.lower()
                                try: size=int(f.get("size",0))
                                except (TypeError,ValueError): size=0
                                if ext in EXT and 0<size<=100_000_000:
                                    candidates.append((0 if ext==".pdf" else 1 if ext==".epub" else 2,name))
                            if not candidates: state["skipped"]+=1; continue
                            filename=sorted(candidates)[0][1]
                            url="https://archive.org/download/"+urllib.parse.quote(ident,safe="")+"/"+urllib.parse.quote(filename,safe="/")
                            response=get(url,stream=True)
                            area=re.sub(r"[^a-z0-9]+","-",topic["area"].lower()).strip("-")
                            folder=OUT/f"{ti:03d}-{area}"; folder.mkdir(parents=True,exist_ok=True)
                            dest=folder/(re.sub(r"[^A-Za-z0-9._-]","_",Path(filename).name))
                            digest=hashlib.sha256(); size=0
                            try:
                                with dest.open("wb") as out:
                                    for chunk in response.iter_content(1024*1024):
                                        if not chunk: continue
                                        size+=len(chunk)
                                        if size>100_000_000: raise ValueError("Arquivo excede 100 MB")
                                        digest.update(chunk); out.write(chunk)
                            finally: response.close()
                            sha=digest.hexdigest()
                            if sha in seen:
                                dest.unlink(missing_ok=True); state["skipped"]+=1; continue
                            seen.add(sha)
                            record={"source":"Internet Archive","identifier":ident,"title":doc.get("title",""),"area":topic["area"],"topic":topic["topic"],"level":topic["level"],"source_url":"https://archive.org/details/"+ident,"download_url":url,"license":lic,"filename":filename,"size_bytes":size,"sha256":sha,"local_path":str(dest)}
                            manifest.write(json.dumps(record,ensure_ascii=False)+"\n"); manifest.flush()
                            state["downloaded"]+=1; count+=1; empty=0
                            print(f'{state["downloaded"]}/{target}: {topic["topic"]} — {ident}')
                        except Exception as e:
                            state["failed"]+=1; print(f"Falha {ident}: {e}",file=sys.stderr)
                        time.sleep(.25)
                    state["pages"][str(ti)]=page+1; state["topic_index"]=(ti+1)%len(topics)
            except Exception as e:
                state["failed"]+=1; print(f"Falha na busca {topic['topic']}: {e}",file=sys.stderr)
                state["pages"][str(ti)]=page+1; state["topic_index"]=(ti+1)%len(topics)
            state_file.write_text(json.dumps(state,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    state_file.write_text(json.dumps(state,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"target":target,"total_downloaded":state["downloaded"],"downloaded_this_batch":count,"skipped":state["skipped"],"failed":state["failed"],"remaining":max(0,target-state["downloaded"])},ensure_ascii=False,indent=2))

if __name__=="__main__": main()
