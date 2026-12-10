import requests,concurrent.futures,pathlib,time,hashlib
root=pathlib.Path('/mnt/local/i_Angus/lalm_reasoning/omni64')
root.mkdir(parents=True,exist_ok=True)
def fetch(args):
 repo,rev,file,dest,sha=args
 u='https://huggingface.co/'+repo+'/resolve/'+rev+'/'+file
 p=root/dest/pathlib.Path(file).name
 p.parent.mkdir(exist_ok=True)
 for i in range(4):
  try:
   with requests.get(u,stream=True,timeout=(15,60),params={'download':'true','t':int(time.time())}) as r:
    r.raise_for_status()
    h=hashlib.sha256()
    with p.with_suffix('.part'+p.suffix).open('wb') as w:
     for b in r.iter_content(2**20):w.write(b);h.update(b)
   if sha: assert h.hexdigest()==sha
   p.with_suffix('.part'+p.suffix).replace(p);print(p.name,p.stat().st_size,flush=True);return
  except Exception as e:print(str(e)[:150],flush=True);time.sleep(1)
 raise RuntimeError(file)
jobs=[]
for kind,name,d,rev in [('models','Qwen/Qwen2.5-Omni-3B','model','f75b40e3da2003cdd6e1829b1f420ca70797c34e'),('datasets','uoft-cs/cifar10','image','0b2714987fa478483af9968de7c934580d0bb9a2'),('datasets','ashraq/esc50','audio','e3e2a63ffff66b9a9735524551e3818e96af03ee')]:
 j=requests.get('https://huggingface.co/api/'+kind+'/'+name+'/revision/'+rev,params={'blobs':'true'},timeout=20).json()
 for f in j['siblings']:
  n=f['rfilename']
  if (d=='model' and n not in ('.gitattributes','spk_dict.pt')) or (d=='image' and 'test-' in n) or (d=='audio' and n.endswith('.parquet')):
   jobs.append((('datasets/' if kind=='datasets' else '')+name,rev,n,d,f.get('lfs',{}).get('sha256')))
with concurrent.futures.ThreadPoolExecutor(max_workers=9) as e:list(e.map(fetch,jobs))
