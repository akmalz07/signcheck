import sys,json,time,numpy as np,jax,jax.numpy as jnp,optax
from jax import random as jr
d=np.load('/home/user/work/set2.npz'); X=jnp.array(d['X']);Y=np.array(d['Y']);S=np.array(d['S']);N=list(d['names'])
LH=jnp.arange(5,26);RH=jnp.arange(26,47);T=32
SW=jnp.array([1,0,2,4,3]+list(range(26,47))+list(range(5,26)))
def feat(p,vis):  # p (T,47,2) image coords (isotropic), vis (T,2) hands -> (T,F). Mirrored exactly in js/model.js
    sh=p[:,:2]; c=jnp.median(sh.mean(1),0); w=jnp.median(jnp.linalg.norm(sh[:,0]-sh[:,1],axis=-1))+1e-6
    q=(p-c)/w; lh=q[:,5:26];rh=q[:,26:47]
    body=q[:,2:5].reshape(len(q),-1)
    out=[body]
    for h,k in((lh,0),(rh,1)):
        v=vis[:,k:k+1]; out+=[v,h[:,0]*v,((h[:,1:]-h[:,:1])*3).reshape(len(q),-1)*v]
    return jnp.concatenate(out,-1)
def aug(k,x):
    K=jr.split(k,14)
    a=jr.uniform(K[0],(3,),minval=jnp.array([-.4,-.25,-.12]),maxval=jnp.array([.4,.25,.12]))
    cy,sy,cp,sp,cr,sr=jnp.cos(a[0]),jnp.sin(a[0]),jnp.cos(a[1]),jnp.sin(a[1]),jnp.cos(a[2]),jnp.sin(a[2])
    R=jnp.array([[cr,-sr,0],[sr,cr,0],[0,0,1]])@jnp.array([[1,0,0],[0,cp,-sp],[0,sp,cp]])@jnp.array([[cy,0,sy],[0,1,0],[-sy,0,cy]])
    # body proportions + time warp
    x=x*jr.uniform(K[1],(3,),minval=.88,maxval=1.12)
    # hand size / hand offset (signer and tracker differences)
    for ix,kk in((LH,K[2]),(RH,K[3])):
        k1,k2,k3=jr.split(kk,3); w=x[:,ix[0]][:,None]; h=(x[:,ix]-w)*jr.uniform(k1,(),minval=.8,maxval=1.2)
        x=x.at[:,ix].set(h+w+jr.normal(k2,(1,1,3))*.07)
    s=jr.uniform(K[4],(2,),minval=jnp.array([-6.,-6.]),maxval=jnp.array([8.,8.])); g=jr.uniform(K[5],(),minval=.75,maxval=1.33)
    u=jnp.linspace(0,1,T)**g; t=jnp.clip(s[0]+u*(63-s[1]-s[0]),0,63); lo=jnp.floor(t).astype(int);hi=jnp.minimum(lo+1,63);f=(t-lo)[:,None,None]
    x=x[lo]*(1-f)+x[hi]*f
    x=x@R.T; z=x[...,2:]+jr.uniform(K[6],(),minval=2.5,maxval=6.); p=x[...,:2]/z
    w=jnp.linalg.norm(p[:,0]-p[:,1],axis=-1).mean(); p=p/w
    p=p+jr.normal(K[7],p.shape)*.012+jr.normal(K[8],(T,47,1))*0
    c=p[:,:2].mean((0,1)); cut=jr.uniform(K[9],(),minval=.95,maxval=2.2)
    vis=jnp.stack([p[:,5,1]-c[1]<cut,p[:,26,1]-c[1]<cut],-1).astype(jnp.float32)
    vis=vis*(jr.uniform(K[10],(T,2))>jr.uniform(K[11],(),maxval=.25))
    flip=jr.uniform(K[12])<.15
    pf=(p*jnp.array([-1.,1.]))[:,SW]; p=jnp.where(flip,pf,p); vis=jnp.where(flip,vis[:,::-1],vis)
    return feat(p,vis)
def clean(x):
    t=jnp.linspace(0,63,T);lo=jnp.floor(t).astype(int);hi=jnp.minimum(lo+1,63);f=(t-lo)[:,None,None];x=x[lo]*(1-f)+x[hi]*f
    p=x[...,:2]/(x[...,2:]+4.); w=jnp.linalg.norm(p[:,0]-p[:,1],axis=-1).mean();p=p/w; c=p[:,:2].mean((0,1))
    return feat(p,jnp.stack([p[:,5,1]-c[1]<1.5,p[:,26,1]-c[1]<1.5],-1).astype(jnp.float32))
FD=clean(X[0]).shape[-1]; H=96;C=len(N)
def init(k):
    k=jr.split(k,5); g=lambda k,s,fan:jr.normal(k,s)*jnp.sqrt(2/fan)
    return dict(w1=g(k[0],(5,FD,H),5*FD),b1=jnp.zeros(H),w2=g(k[1],(5,H,H),5*H),b2=jnp.zeros(H),w3=g(k[2],(3,H,H),3*H),b3=jnp.zeros(H),wo=g(k[3],(4*H,C),4*H)*.3,bo=jnp.zeros(C))
def conv(x,w,b,s): return jax.lax.conv_general_dilated(x,w,(s,),'SAME',dimension_numbers=('NWC','WIO','NWC'))+b
def fwd(p,x,key=None):
    D=lambda h,i,r:h if key is None else h*jr.bernoulli(jr.fold_in(key,i),1-r,(h.shape[0],1,h.shape[-1]))/(1-r)
    h=D(jax.nn.relu(conv(x,p['w1'],p['b1'],1)),0,.2)
    h=h+D(jax.nn.relu(conv(h,p['w2'],p['b2'],1)),1,.2)
    h=jax.nn.relu(conv(h,p['w3'],p['b3'],2))              # 16 steps
    # keep coarse order: max over 3 thirds + mean over all
    z=jnp.concatenate([h[:,:6].max(1),h[:,5:11].max(1),h[:,10:].max(1),h.mean(1)],-1)
    if key is not None: z=z*jr.bernoulli(jr.fold_in(key,9),.6,z.shape)/.6
    return z@p['wo']+p['bo']
def fit(tr,seed=0,steps=2400,B=128):
    P=init(jr.PRNGKey(seed)); op=optax.adamw(optax.cosine_onecycle_schedule(steps,4e-3),weight_decay=1e-2);o=op.init(P)
    Xt,Yt=X[tr],jnp.array(Y[tr]); cnt=np.bincount(Y[tr],minlength=C); pr=jnp.array(1/cnt[Y[tr]]);pr=pr/pr.sum()
    @jax.jit
    def step(P,o,k):
        a,b,c=jr.split(k,3); i=jr.choice(a,len(tr),(B,),p=pr); x=jax.vmap(aug)(jr.split(b,B),Xt[i])
        def L(P): return optax.softmax_cross_entropy(fwd(P,x,c),optax.smooth_labels(jax.nn.one_hot(Yt[i],C),.05)).mean()
        l,g=jax.value_and_grad(L)(P); u,o=op.update(g,o,P); return optax.apply_updates(P,u),o,l
    for s in range(steps): P,o,l=step(P,o,jr.PRNGKey(seed*10**6+s))
    return P,float(l)
if __name__=='__main__':
    sg=int(sys.argv[1]); te=np.flatnonzero(S==sg)
    tr=np.flatnonzero(S!=sg)
    t0=time.time();Ls=0
    P,l=fit(tr)
    lg=np.asarray(fwd(P,jax.vmap(clean)(X[te])))
    # harder: simulated camera on the held-out signer
    la=np.stack([np.asarray(fwd(P,jax.vmap(aug)(jr.split(jr.PRNGKey(77+r),len(te)),X[te]))) for r in range(20)])
    np.savez(f'/home/user/work/fold2_{sg}.npz',te=te,lg=lg,la=la); print(sg,'loss',round(l,3),'acc50 clean',(lg.argmax(1)==Y[te]).mean().round(3),'aug',(la.argmax(-1)==Y[te]).mean().round(3),round(time.time()-t0),'s')
