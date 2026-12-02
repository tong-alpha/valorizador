import numpy as np, cv2
import os,sys
from PIL import Image
from paths import DATA
PAT={"madeira":4,"porcelanato":3,"ceramica":1,"rug":7,"cinza":3}
_cache={}
def load_pattern(idx):
    if idx in _cache: return _cache[idx]
    _cache[idx]=np.asarray(Image.open(os.path.join(DATA,f'pat_{idx}.png')).convert('RGB')).astype(np.float32)/255.; return _cache[idx]
    psd=PSDImage.open(PSD); d=psd._record.layer_and_mask_information.tagged_blocks[Tag.PATTERNS1].data
    p=d[idx]; t,l,b,r=p.data.rectangle; H,W=b-t,r-l
    pl=[np.frombuffer(c.get_data(),dtype=np.uint8).reshape(H,W) for c in p.data.channels[:3]]
    _cache[idx]=np.stack(pl,-1).astype(np.float32)/255.; return _cache[idx]
def lum(c): return 0.3*c[...,0]+0.59*c[...,1]+0.11*c[...,2]
def tile_pattern(pat,shape,scale,off=(0.,0.)):
    H,W=shape; pb=cv2.GaussianBlur(pat,(0,0),sigmaX=max(0.5/scale*0.6,0.01)) if scale<1 else pat
    ph,pw=pat.shape[:2]; ys,xs=np.mgrid[0:H,0:W].astype(np.float32)
    u=((xs-off[0])/scale)%pw; v=((ys-off[1])/scale)%ph
    big=cv2.copyMakeBorder(pb,2,2,2,2,cv2.BORDER_WRAP)
    return cv2.remap(big,(u+2).astype(np.float32),(v+2).astype(np.float32),cv2.INTER_LINEAR)
def find_phase(Lm,pat,scale,pad=None):
    H,W=Lm.shape; P=pat.shape[0]*scale; pad=pad or int(np.ceil(max(pat.shape[:2])*scale))+2
    B=lum(tile_pattern(pat,(H+pad,W+pad),scale)); B=B-B.mean(); N=(H+pad,W+pad)
    A=np.zeros(N,np.float32); A[:H,:W]=Lm
    cc=np.fft.irfft2(np.conj(np.fft.rfft2(A))*np.fft.rfft2(B),s=N)[:pad,:pad]
    ty,tx=np.unravel_index(cc.argmax(),cc.shape); z=(cc.max()-cc.mean())/cc.std()
    return ((P-tx)%P,(P-ty)%P,float(z))
def inner_shadow_a(alpha,op,ang,dist,size,k):
    a=np.deg2rad(ang); dx=-dist*np.cos(a); dy=dist*np.sin(a)
    hole=(1-alpha).astype(np.float32)
    hole=cv2.warpAffine(hole,np.float32([[1,0,dx],[0,1,dy]]),(alpha.shape[1],alpha.shape[0]),borderMode=cv2.BORDER_REPLICATE)
    hole=cv2.GaussianBlur(hole,(0,0),max(k*size,0.01))
    return np.clip(hole,0,1)*alpha*op
SH_COL=np.array([8.1,4.2,9.0],np.float32)/255
def apply_shadow(c,a):
    a=a[...,None]; return c*(1-a)+c*SH_COL*a
