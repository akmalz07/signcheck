import struct,zlib,numpy as np
def parse(b):
    ver=struct.unpack_from('<I',b,23)[0]; big=ver>=7500
    def node(p):
        if big: end,n,pl=struct.unpack_from('<QQQ',b,p); p+=24
        else: end,n,pl=struct.unpack_from('<III',b,p); p+=12
        nl=b[p]; p+=1
        if end==0: return None,p
        name=b[p:p+nl].decode(); p+=nl; props=[]
        for _ in range(n):
            t=chr(b[p]); p+=1
            if t in 'YCIFDL':
                f={'Y':'<h','C':'<?','I':'<i','F':'<f','D':'<d','L':'<q'}[t]
                props.append(struct.unpack_from(f,b,p)[0]); p+=struct.calcsize(f)
            elif t in 'SR':
                l=struct.unpack_from('<I',b,p)[0]; p+=4; props.append(bytes(b[p:p+l])); p+=l
            else:
                l,enc,cl=struct.unpack_from('<III',b,p); p+=12
                raw=b[p:p+cl]; p+=cl
                props.append((t,enc,raw))
        ch=[]
        while p<end:
            c,p=node(p)
            if c is None: break
            ch.append(c)
        return (name,props,ch),end
    p=27; out=[]
    while p<len(b):
        n,p=node(p)
        if n is None: break
        out.append(n)
    return ver,out
def arr(x):
    t,enc,raw=x
    if enc: raw=zlib.decompress(raw)
    return np.frombuffer(raw,{'d':'<f8','f':'<f4','i':'<i4','l':'<i8','b':'?'}[t])
def get(n,name): return [c for c in n[2] if c[0]==name]
