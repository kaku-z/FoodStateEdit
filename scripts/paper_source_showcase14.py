"""Source ambiguity. Fixed LTX plan, all three seeds and the earlier-support contrast."""
from paper_sources14 import *
from PIL import ImageDraw,ImageFont
k='sausage_fork'
_,tag=sys.argv
assert tag.isalnum()
out=P/'article/assets'/tag
out.mkdir()
source=read(P/'source/measure/cache1/sausage_fork.json')['inputs']
assert source['mask']['donors']==21
orig=np.load(P/'source/measure/cache1/sausage_fork.npz')
b=crop(orig['target'])
full=control_path('full',k)/'control.npz'
old=control_path('no_ambient',k)/'control.npz'
assert sha(full)==source['controls']['full'] and sha(old)==source['controls']['no_ambient']
controls=np.load(full)
lab=controls['labels']
p0=orig['target']
n=int(p0.sum())
exposure=[float((p0&(l==0)).sum()/n) for l in lab]
A=np.bitwise_xor.accumulate(controls['xor'],axis=0)
B=np.bitwise_xor.accumulate(np.load(old)['xor'],axis=0)
print('frames source >=90%',np.flatnonzero(np.asarray(exposure)>=.90).tolist())
print('active changes',np.mean(abs(A[-1,p0].astype(float)-B[-1,p0])))
cases=collect(['archive','p14m','p14r'])
seq={(r['task']['arm'],r['task']['seed']):r for r in cases if r['task']['model']=='ltx' and r['task']['key']==k}
r=[seq['full',s] for s in SEEDS]+[seq['no_ambient',11]]
assert all(sha(ROOT/q['raw'])==q['sha'] for q in r)
native=tuple(x*6//5 for x in b)
imgs=[A]+[decode(ROOT/q['raw'],'ltx',False) for q in r]+[B]
names=['Input','Solid 11','Solid 23','Solid 47','Earlier 11','Earlier input']
fnt=ImageFont.truetype('C:/Windows/Fonts/arialbd.ttf',17)
for idx,times in enumerate((list(range(32,49)),list(range(49,65)),[40,46,49,64])):
 sheet=Image.new('RGB',(93+len(imgs)*158,len(times)*158+38),'white')
 pen=ImageDraw.Draw(sheet)
 for j,col in enumerate(imgs):
  pen.text((101+158*j,9),names[j],fill='#243744',font=fnt)
  for i,t in enumerate(times):
   y=38+i*158
   im=Image.fromarray(col[t]).crop(b if j in (0,5) else native)
   if j in (0,5): im=im.resize((156,156),resample=Image.Resampling.LANCZOS)
   sheet.paste(im,(93+158*j,y))
   if j==0:
    pen.text((9,y+42),f'f{t:02}',fill='#243744',font=fnt)
    pen.text((9,y+67),'%.1f%%'%(100*exposure[t]),fill='#037366',font=fnt)
 sheet.save(out/f'{idx}.png')
save(out/'trace.json',dict(script=sha(Path(__file__)),hashes={f.name:sha(f) for f in out.glob('*.png')},exposure=exposure,input_sha=sha(full),old_sha=sha(old),decoded=[v['sha'] for v in r],view=names,box=b))
