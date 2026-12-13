from extract import ROOT,read
s=read(ROOT/'summary.json')
for head in ['fp','bf']:
    beh=s[head]['behavior']
    for k in ['S','swap','both','swap_rate']:
        for mode in ['sound','text']:
            print(head,k,mode,[[round(v,3) for v in row] for row in beh[k][mode]])
    for k,d in s[head]['comparison'].items():
        if head=='bf' and k!='projection_24_post':continue
        print(k,*[(round(t['concordance'],3),round(t['r'],3) if t['r']!=None else None) for t in d['S'].values()])
    for key,vals in s[head]['comparison']['projection_24_post'].items():
        for a,x in vals.items():
            print(head,key,a,*[round(x[t],4) for t in ('r','concordance','p')],x['ci'],x['ties'])
