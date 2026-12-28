import zipfile,io,numpy as np,glob,hashlib,sys
from collections import defaultdict
sys.path.insert(0,'/home/user/work');sys.argv=['x']
from train import *; import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
z=np.load('/home/user/work/final2.npz');P={k:jnp.array(z[k]) for k in z.files}
M=dict(kesakitan='PAIN / PAINFUL',tolong='HELP / ASSIST',mana='WHERE',tidur='SLEEP',minum='DRINK',makan='EAT / FOOD',berjalan='WALK',masalah='PROBLEM',sejuk='COLD')
from vocab import V; tg=[N.index(v[0]) for v in V]
D={}
import os
U=[u[:-4] for u in sorted(os.listdir('/home/user/data/cam/luar'))]
for c in list(M)+U:
    f=zipfile.ZipFile(f'/home/user/data/cam/luar/{c}.zip' if c in U else f'/home/user/data/cam/zip/{c}.zip');s=defaultdict(dict)
    for n in f.namelist():
        if n.endswith('.npy'): a,b=n.split('/')[-2:]; s[a][int(b[:-4])]=np.load(io.BytesIO(f.read(n)),allow_pickle=False)
    sq=[np.stack([v[k] for k in sorted(v)]) for v in s.values()]; h={hashlib.md5(q.tobytes()).hexdigest():q for q in sq}
    D[c]=list(h.values()); print(c,'seq',len(sq),'unique',len(h),'frames',{len(q) for q in sq})
def conv_(q,asp):
    p=q[:,:132].reshape(-1,33,4);l=q[:,-126:-63].reshape(-1,21,3);r=q[:,-63:].reshape(-1,21,3)
    ok=(p[:,11,:2]!=0).any(-1); a=np.concatenate([p[:,[11,12],:2],p[:,[2,5],:2].mean(1,keepdims=True),p[:,[13,14],:2],l[...,:2],r[...,:2]],1)*[asp,1]
    return a[ok],np.stack([(l!=0).any((1,2)),(r!=0).any((1,2))],-1).astype(float)[ok]
def cut(a,v):
    c=np.median(a[:,:2].mean(1),0);w=np.median(np.linalg.norm(a[:,0]-a[:,1],axis=-1))
    u=((a[:,5,1]<c[1]+w)&(v[:,0]>0))|((a[:,26,1]<c[1]+w)&(v[:,1]>0)); k=np.flatnonzero(u); return (a[k],v[k]) if len(k)>=4 else None

sm=lambda l:np.exp(l-l.max(-1,keepdims=True))/np.exp(l-l.max(-1,keepdims=True)).sum(-1,keepdims=True)
for TH in(.2,.3,.4):
    print('TH',TH)
    T=[0,0]
    for c in list(M)+U:
        X_=[]
        for q in D[c]:
            r=cut(*conv_(q,4/3))
            if r: i=np.floor(np.linspace(0,len(r[0])-1,32)+.5).astype(int);X_.append(np.asarray(feat(jnp.array(r[0][i]),jnp.array(r[1][i]))))
        p=sm(np.asarray(fwd(P,jnp.array(np.stack(X_)))))[:,tg];y=p.max(1)>=TH;o=p.argmax(1)
        if c in('kesakitan','mana'): k=tg.index(N.index(M[c]));print('IN',c,len(X_),'confident',y.sum(),'confident&right',(y&(o==k)).sum(),'top3',(np.argsort(-p,1)[:,:3]==k).any(1).sum())
        else: T[0]+=y.sum();T[1]+=len(y);print('OUT',c,len(y),'accepted',y.sum(),end=' ; ')
    print(T)
