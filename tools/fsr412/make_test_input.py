import numpy as np, sys, os
W,H=960,540
y,x=np.mgrid[0:H,0:W].astype(np.float32)
r=0.5+0.40*np.sin(x*0.021)*np.cos(y*0.017)
g=0.5+0.40*np.sin((x+y)*0.013)
b=0.5+0.40*np.cos((x-y)*0.019)
# checker + bars for edges
chk=(((x//12)+(y//12))%2).astype(np.float32)
sq=(x>320)&(x<640)&(y>150)&(y<390)
r=np.where(sq,0.08+0.84*chk,r)
g=np.where(sq,0.5+0.3*np.sin(x*0.15),g)
b=np.where(sq,0.9-0.8*chk,b)
# bright patch
circ=((x-740)**2+(y-120)**2)<70**2
r=np.where(circ,0.95,r); g=np.where(circ,0.15,g); b=np.where(circ,0.2,b)
a=np.ones((H,W),np.float32)
img=np.stack([r,g,b,a],axis=-1).astype(np.float16)
out=sys.argv[1] if len(sys.argv)>1 else '/tmp/ftest/vcol.rgba16f'
os.makedirs(os.path.dirname(out),exist_ok=True)
img.tofile(out)
print("wrote",out,img.shape,img.dtype,"nbytes",img.nbytes,"min/max",float(img[...,:3].min()),float(img[...,:3].max()),"mean",float(img[...,:3].mean()))
