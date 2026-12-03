"""Milky Way One Weather map: cut a week of GFS + ECMWF AIFS cloud for Australia + NZ.

Usage: python scripts/build_map.py dist/wx/map   (needs eccodes, numpy, pillow; free open data on AWS)
Writes index.json plus cNN-cloud.png (RGB = low, mid, high cloud, 0-255, 50/50 blend) and
cNN-conf.png (grey, 255 = the two models agree) in 3-hourly chunks of 8 frames + 1 overlap.
Rows run north to south, 0.25 deg, lat -48..-9, lon 110..180. Read by tools/astro-weather/aw-map.js."""
import sys, os, json, time, numpy as np, concurrent.futures as cf
OUT=sys.argv[1] if len(sys.argv)>1 else "dist/wx/map"
sys.argv=[sys.argv[0],"/dev/null"]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # build_tiles.py sits beside this file
import build_tiles as B
from PIL import Image
B.LAT0,B.LAT1,B.LON0,B.LON1=-48.0,-9.0,110.0,180.0
os.makedirs(OUT,exist_ok=True)
def fetch(cyc,fn,steps):
    d,c=cyc;res={}
    with cf.ThreadPoolExecutor(8) as ex:
        fs={ex.submit(fn,d,c,s):s for s in steps}
        for f in cf.as_completed(fs):
            try: res[fs[f]]=f.result()
            except Exception as e: print("fail",fs[f],e,file=sys.stderr)
    t0=int(time.mktime(time.strptime(d+c,"%Y%m%d%H"))-time.timezone)
    return t0,res
gc=B.gfs_cycle(); ac=B.aifs_cycle(); print("GFS",gc,"AIFS",ac)
gt0,G=fetch(gc,B.gfs_step,list(range(0,121,3))+list(range(126,199,6)))
at0,Aq=fetch(ac,lambda d,c,s:B.aifs_step(d,c,s,None),list(range(0,205,6)))
def stack(t0,res):
    ks=sorted(s for s in res if all(k in res[s] for k in "lmh"))
    la,lo,_=res[ks[0]]["l"]; flip=la[0]<la[-1]
    arr=np.stack([np.stack([res[s][k][2] for k in "lmh"],-1) for s in ks]).astype(np.float32)
    if flip: arr=arr[:,::-1]
    return np.array([t0+s*3600 for s in ks]),np.clip(arr,0,100)/100,la,lo
gT,gA,la,lo=stack(gt0,G); aT,aA,_,_=stack(at0,Aq)
print(gA.shape,aA.shape)
def interp(T,Arr,t):
    if t<T[0] or t>T[-1]: return None
    k=np.searchsorted(T,t); 
    if T[min(k,len(T)-1)]==t: return Arr[min(k,len(T)-1)]
    f=(t-T[k-1])/(T[k]-T[k-1]); return Arr[k-1]*(1-f)+Arr[k]*f
start=max(gT[0],aT[0]); end=min(gT[-1],aT[-1])
times=[int(t) for t in gT if start<=t<=end]
tot=lambda x:1-(1-x[...,0])*(1-x[...,1])*(1-x[...,2]*.85)
chunks=[];CH=8
for ci in range(0,len(times),CH):
    ft=times[ci:ci+CH+1]   # overlap one frame so each chunk interpolates to the next
    cl=[];cf=[]
    for t in ft:
        g=interp(gT,gA,t); e=interp(aT,aA,t); bl=0.5*g+0.5*e
        cl.append(bl*255); cf.append((1-np.clip(np.abs(tot(g)-tot(e))*1.6,0,1))*255)
    n="c%02d"%(ci//CH)
    Image.fromarray(np.rint(np.concatenate(cl,0)).astype(np.uint8),"RGB").save(os.path.join(OUT,n+"-cloud.png"),optimize=True)
    Image.fromarray(np.rint(np.concatenate(cf,0)).astype(np.uint8),"L").save(os.path.join(OUT,n+"-conf.png"),optimize=True)
    chunks.append({"cloud":n+"-cloud.png","conf":n+"-conf.png","times":ft})
    print(n,len(ft),os.path.getsize(os.path.join(OUT,n+"-cloud.png")))
if len(chunks)<3: sys.exit("too few frames, keeping no map")
json.dump({"gfs":"%s %sZ"%gc,"aifs":"%s %sZ"%ac,"w":len(lo),"h":len(la),"north":-9.0,"south":-48.0,"west":110.0,"east":180.0,"chunks":chunks},open(os.path.join(OUT,"index.json"),"w"))
