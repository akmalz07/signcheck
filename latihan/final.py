import sys;sys.path.insert(0,'/home/user/work')
sys.argv=['x']; from train import *
P,l=fit(np.arange(len(Y)),seed=1); print(l); np.savez('/home/user/work/final2.npz',**{k:np.asarray(v) for k,v in P.items()})
