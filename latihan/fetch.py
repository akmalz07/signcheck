import sys,csv,os,urllib.parse,subprocess
sys.path.insert(0,'/home/user/work')
from fbx import *
from concurrent.futures import ProcessPoolExecutor
G='''PAIN / PAINFUL|FEVER|COUGH|ASTHMA|DIARRHOEA|UPSET STOMACH / BLOATING|INJURY|BLOOD|BREATHE|PREGNANT|MENSTRUATION|TIRED|WEAK|INFECTION|DOCTOR|NURSE|DRUG|OPERATION|APPOINTMENT|REGISTER|INSURANCE|HELP / ASSIST|NO|UNDERSTAND|DON'T UNDERSTAND|1 DAY|1 WEEK|1 MONTH|WATER|DRINK|EAT / FOOD|SLEEP|WAIT|WHERE|DEAF|FELL / FALL DOWN|ACCIDENT|WALK|COLD|STRESS|WORRIED|SWEAT|PATIENT|CANCER|BURN|THIRSTY|HUNGRY|PROBLEM|DEFECATE|SIGN LANGUAGE'''.split('|')
import random as _r
_all=sorted({r['gloss'] for r in csv.DictReader(open('/home/user/data/mysign/metadata.csv'))}-set(G)); _r.Random(0).shuffle(_all); G=G+_all[:100]
OUT='/home/user/data/tracks2'; os.makedirs(OUT,exist_ok=True)
T=46186158000
def rot(e):
    x,y,z=np.radians(e).T; c,s=np.cos,np.sin; O=np.zeros_like(x);I=np.ones_like(x)
    m=lambda a:np.stack(a,-1).reshape(-1,3,3)
    X=m([I,O,O,O,c(x),-s(x),O,s(x),c(x)]);Y=m([c(y),O,s(y),O,I,O,-s(y),O,c(y)]);Z=m([c(z),-s(z),O,s(z),c(z),O,O,O,I])
    return Z@Y@X
def tracks(b,fps=30):
    v,r=parse(b); o=[n for n in r if n[0]=='Objects'][0]; c=[n for n in r if n[0]=='Connections'][0]
    ms={n[1][0]:n for n in o[2] if n[0]=='Model' and n[1][2]==b'LimbNode'}
    nm={i:m[1][1].split(b'\0')[0].decode() for i,m in ms.items()}
    cv={n[1][0]:(arr(get(n,'KeyTime')[0][1][0])/T,arr(get(n,'KeyValueFloat')[0][1][0]).astype(float)) for n in o[2] if n[0]=='AnimationCurve'}
    par={};cn={};cc={}
    for x in c[2]:
        k,a,d=x[1][:3]
        if k==b'OO' and a in ms and d in ms: par[a]=d
        if k==b'OP' and d in ms and x[1][3] in(b'Lcl Rotation',b'Lcl Translation'): cn[a]=(d,x[1][3])
        if k==b'OP' and a in cv: cc.setdefault(d,{})[x[1][3][-1:]]=a
    end=max(t[-1] for t,_ in cv.values()); t0=min(t[0] for t,_ in cv.values())
    ts=np.arange(t0,end+1e-6,1/fps); N=len(ts); loc={}
    for i,m in ms.items():
        P={q[1][0]:q[1][4:] for q in get(m,'Properties70')[0][2]}
        loc[i]={b'Lcl Rotation':np.tile(np.array(P.get(b'Lcl Rotation',[0,0,0]),float),(N,1)),b'Lcl Translation':np.tile(np.array(P.get(b'Lcl Translation',[0,0,0]),float),(N,1))}
    for a,(d,p) in cn.items():
        for ax,q in cc.get(a,{}).items():
            t,val=cv[q]
            if p==b'Lcl Rotation': val=np.degrees(np.unwrap(np.radians(val)))
            loc[d][p][:,b'XYZ'.index(ax)]=np.interp(ts,t,val)
    W={}
    def w(i):
        if i in W: return W[i]
        R=rot(loc[i][b'Lcl Rotation']); p=loc[i][b'Lcl Translation']
        if i in par:
            RR,pp=w(par[i]); W[i]=(RR@R,pp+np.einsum('nij,nj->ni',RR,p))
        else: W[i]=(R,p)
        return W[i]
    names=sorted(nm.values()); inv={v:k for k,v in nm.items()}
    # root has no parent frame; undo its axis conversion
    P=np.stack([w(inv[n])[1] for n in names],1); R=np.stack([w(inv[n])[0] for n in names],1)
    return names,P.astype('f4'),R.astype('f4')
def job(a):
    f,g,s=a; o=f"{OUT}/{G.index(g):03d}_{s[-1]}.npz"
    if os.path.exists(o): return
    for _ in range(4):
        b=subprocess.run(['curl','-sSLf','https://huggingface.co/datasets/mysigner/MySign/resolve/main/'+urllib.parse.quote(f)],capture_output=True).stdout
        if b[:10]==b'Kaydara FB': break
    else: return 'FAIL '+f
    try: n,P,R=tracks(b)
    except Exception as e: return f'ERR {f} {e!r}'
    np.savez_compressed(o,names=n,P=P,R=R,gloss=g)
if __name__=='__main__':
    rows=[(r['file_name'],r['gloss'],r['signer_id']) for r in csv.DictReader(open('/home/user/data/mysign/metadata.csv')) if r['gloss'] in G]
    print(len(rows),set(G)-{r[1] for r in rows})
    with ProcessPoolExecutor(8) as ex:
        for r in ex.map(job,rows):
            if r: print(r)
