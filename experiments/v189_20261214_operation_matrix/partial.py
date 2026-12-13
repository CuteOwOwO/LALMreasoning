from analyze import ROOT, read, build, np
for mode in ['text','sound']:
    data=[]
    rec=[]
    for b in build():
        path=ROOT/f"omni{b['id']%2}"/f"{b['id']:03}.json"
        if b['mode']!=mode or not path.exists():continue
        z=read(path)['rows']
        hit=np.array([r['gold']+32==s['top'][1] for r,s in zip(b['rows'],z)])
        rec.extend(hit[:2])
        data.append(hit[2:].reshape(2,3,2,8))
    if data:
        a=np.array(data)
        print(mode,a.shape[0],'recognition',np.mean(rec),'accuracy',a.mean((0,4)).round(3).tolist(),flush=True)
