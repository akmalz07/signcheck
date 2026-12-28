# tracks -> 45 camera-like 3D points (x right in image, y down, z away), 64 frames of the active part
import numpy as np,glob
F=['thumb','index','middle','ring','pinky']
X=[];Y=[];S=[];names=[];seen={};dups=[];act=[]
fs=sorted(glob.glob('/home/user/data/tracks2/*.npz'))
for f in fs:
    d=np.load(f); n=list(d['names']);P=d['P'];R=d['R'];i=n.index;h=P.tobytes()
    g=str(d['gloss'])
    if g not in names: names.append(g)
    if h in seen: dups.append((g,f[-5],seen[h])); continue
    seen[h]=(g,f[-5])
    def hand(s):
        o=[P[:,i(s+'_wrist')]]
        for k in F:
            j=[i(f'{s}_{k}{q}') for q in(1,2,3)]; o+=[P[:,q] for q in j]
            # tip: continue the last bone, in the frame of the last joint
            v=np.einsum('nji,nj->ni',R[:,j[1]],P[:,j[2]]-P[:,j[1]])*(1.15 if k!='thumb' else 1.2)
            o.append(P[:,j[2]]+np.einsum('nij,nj->ni',R[:,j[2]],v))
        return o
    eye=(P[:,i('left_eye_smplhf')]+P[:,i('right_eye_smplhf')])/2
    pts=[P[:,i('left_shoulder')],P[:,i('right_shoulder')],eye,P[:,i('left_elbow')],P[:,i('right_elbow')]]+hand('left')+hand('right')
    Q=np.stack(pts,1); Q=np.stack([Q[...,0],-Q[...,2],Q[...,1]],-1)
    c=Q[:,:2].mean((0,1)); sw=np.linalg.norm(Q[:,0]-Q[:,1],axis=-1).mean(); Q=(Q-c)/sw
    up=np.minimum(Q[:,5,1],Q[:,26,1])<1.0
    w=np.flatnonzero(up); a,b=(w[0],w[-1]) if len(w)>5 else (0,len(Q)-1)
    act.append((g,f[-5],a,b,len(Q)))
    t=np.linspace(a,b,64); lo=np.floor(t).astype(int);hi=np.minimum(lo+1,len(Q)-1);fr=(t-lo)[:,None,None]
    X.append(Q[lo]*(1-fr)+Q[hi]*fr);Y.append(names.index(g));S.append(int(f[-5]))
np.savez('/home/user/work/set2.npz',X=np.array(X,'f4'),Y=Y,S=S,names=names)
print(len(X),'unique;',len(dups),'dups; cross-gloss:',[d for d in dups if d[0]!=d[2][0]]); 
u=np.bincount(Y); print({n:int(k) for n,k in zip(names,u) if k<4})
print('active frac',np.mean([(b-a)/l for *_,a,b,l in act]), 'whole-clip never up:',[x for x in act if x[2]==0 and x[3]==x[4]-1][:8])
Z=np.array(X); print('nearest non-identical same-gloss distance percentiles'); 
Yv=np.array(Y); D=[]
for g in range(len(names)):
    k=np.flatnonzero(Yv==g)
    for p in range(len(k)):
        for q in range(p): D.append((np.abs(Z[k[p]]-Z[k[q]]).mean(),names[g],S[k[p]],S[k[q]]))
D.sort(); print([(round(float(d[0]),3),)+d[1:] for d in D[:10]])
