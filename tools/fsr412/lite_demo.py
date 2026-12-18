import numpy as np, sys, os, json
from PIL import Image
out_fp16, in_fp16, outdir = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(outdir, exist_ok=True)
o=np.fromfile(out_fp16,dtype=np.float16).reshape(1080,1920,4).astype(np.float32)
inp=np.fromfile(in_fp16,dtype=np.float16).reshape(540,960,4).astype(np.float32)
nearest=inp.repeat(2,axis=0).repeat(2,axis=1)
def bilin(x):
    H,W,C=x.shape; out=np.zeros((H*2,W*2,C),np.float32)
    yy=np.arange(H*2)/2.0-0.25; xx=np.arange(W*2)/2.0-0.25
    y0=np.floor(yy).astype(int); x0=np.floor(xx).astype(int); fy=(yy-y0)[:,None,None]; fx=(xx-x0)[None,:,None]
    y1=np.clip(y0+1,0,H-1); x1=np.clip(x0+1,0,W-1); y0=np.clip(y0,0,H-1); x0=np.clip(x0,0,W-1)
    return (x[y0][:,x0]*(1-fx)+x[y0][:,x1]*fx)*(1-fy)+(x[y1][:,x0]*(1-fx)+x[y1][:,x1]*fx)*fy
bl=bilin(inp)
rgb=o[...,:3]; blrgb=bl[...,:3]; nst=nearest[...,:3]
def rmse(a,b): return float(np.sqrt(((a-b)**2).mean()))
def lapvar(im):
    g=im.mean(2); l=g[1:-1,1:-1]*4-g[:-2,1:-1]-g[2:,1:-1]-g[1:-1,:-2]-g[1:-1,2:]; return float(l.var())
stats={
 'out_min':float(o.min()),'out_max':float(o.max()),'out_mean':float(o.mean()),'nan':int(np.isnan(o).sum()),
 'rmse_vs_bilinear':rmse(rgb,blrgb),'rmse_vs_nearest':rmse(rgb,nst),'meanabs_vs_nearest':float(np.abs(rgb-nst).mean()),
 'lapvar_out':lapvar(rgb),'lapvar_bilinear':lapvar(blrgb),'lapvar_nearest':lapvar(nst),
 'corr_r_2x':float(np.corrcoef(o[::2,::2,0].ravel(),inp[...,0].ravel())[0,1]),
 'out_ch3_equals_ch2_frac':float((np.abs(o[...,3]-o[...,2])<1e-6).mean()),
}
print(json.dumps(stats,indent=1))
json.dump(stats,open(os.path.join(outdir,'stats.json'),'w'),indent=1)
def save(im,path):
    Image.fromarray((np.clip(im,0,1)*255.0+0.5).astype(np.uint8)).save(path)
save(inp[...,:3], os.path.join(outdir,'input_960x540.png'))
save(nst, os.path.join(outdir,'nearest_1080p.png'))
save(blrgb, os.path.join(outdir,'bilinear_1080p.png'))
save(rgb, os.path.join(outdir,'lite_o3_1080p.png'))
# center crop (checker box) 2x zoom side by side: bilinear | lite
x0,y0,cw,ch=560,260,800,600
def crop(im): return (np.clip(im[y0:y0+ch,x0:x0+cw],0,1)*255.0+0.5).astype(np.uint8)
a=crop(blrgb); b=crop(rgb)
sep=np.full((ch,8,3),255,np.uint8)
Image.fromarray(np.concatenate([a,sep,b],axis=1)).save(os.path.join(outdir,'crop_bilinear_vs_lite.png'))
print("saved",outdir)
