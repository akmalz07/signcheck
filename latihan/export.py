import sys;sys.path.insert(0,'/home/user/work');sys.argv=['x']
from train import *; from vocab import V
from collections import Counter
O='/home/user/isyaratklinik/data/'
z=np.load('/home/user/work/final2.npz');P={k:z[k] for k in z.files}
order=['w1','b1','w2','b2','w3','b3','wo','bo'];off=0;m=[]
with open(O+'model.bin','wb') as f:
    for k in order: a=P[k].astype('<f4');f.write(a.tobytes());m.append(dict(nama=k,bentuk=list(a.shape),mula=off));off+=a.size
tg=[N.index(v[0]) for v in V]
# per-sign held-out scores (simulated camera)
sm=lambda l:np.exp(l-l.max(-1,keepdims=True))/np.exp(l-l.max(-1,keepdims=True)).sum(-1,keepdims=True)
T1={i:[] for i in range(18)};T3={i:[] for i in range(18)};n=Counter()
c1=[];c3=[]
for s in range(1,6):
    f=np.load(f'/home/user/work/fold2_{s}.npz')
    for j,t in enumerate(f['te']):
        if Y[t] not in tg: continue
        k=tg.index(Y[t]);n[k]+=1
        for r in range(20):
            o=np.argsort(-sm(f['la'][r][j])[tg]);T1[k].append(o[0]==k);T3[k].append(k in o[:3])
        o=np.argsort(-sm(f['lg'][j])[tg]);c1.append(o[0]==k);c3.append(k in o[:3])
json.dump(dict(lapisan=m,isyarat=[dict(id=v[0],bm=v[1],kumpulan=v[2],keluaran=tg[i],klip=n[i],tepat=round(float(np.mean(T1[i])),2),tiga=round(float(np.mean(T3[i])),2)) for i,v in enumerate(V)],ujian=dict(klip=len(c1),tepat=round(float(np.mean(c1)),3),tiga=round(float(np.mean(c3)),3),tepatKamera=round(float(np.mean(sum(T1.values(),[]))),3),tigaKamera=round(float(np.mean(sum(T3.values(),[]))),3))),open(O+'model.json','w'),ensure_ascii=False,indent=1)
# example clips: 2D stick figures, 40 frames
ex={};fx=[]
for v,g in zip(V,tg):
    t=int(np.flatnonzero(Y==g)[0]); ix=np.linspace(0,63,40).round().astype(int);x=np.asarray(X[t])[ix]
    p=x[...,:2]/(x[...,2:]+4);p=p/np.linalg.norm(p[:,0]-p[:,1],axis=-1).mean();p=p-p[:,:2].mean((0,1))
    q=(p*1000).round().astype(int);vis=np.stack([p[:,5,1]<1.5,p[:,26,1]<1.5],-1).astype(int)
    ex[v[0]]=dict(penutur=int(S[t]),titik=q.reshape(40,-1).tolist(),tangan=vis.tolist())
    i32=np.linspace(0,39,32);i32=np.floor(i32+.5).astype(int)
    l=np.asarray(fwd({k:jnp.array(a) for k,a in P.items()},feat(jnp.array(q[i32]/1000.),jnp.array(vis[i32],jnp.float32))[None]))[0]
    fx.append(dict(id=v[0],logit=[round(float(a),4) for a in l])); print(v[1],N[int(l.argmax())]==v[0],round(float(sm(l)[g]),2),end=' | ')
json.dump(ex,open(O+'contoh.json','w'),separators=(',',':'));json.dump(fx,open('/home/user/isyaratklinik/scripts/rujukan.json','w'))
