"""Portable single-file plate demo, or a page beside the original MP4s."""
import sys,csv,json,base64,io
from pathlib import Path
from hashlib import sha256
def encode(b):
    return base64.b64encode(b).decode('ascii')
def render(root,folder,dest,standalone):
    data=json.loads((folder/'data.json').read_text('utf-8'))
    series=io.StringIO(newline='')
    tab=csv.writer(series)
    tab.writerow(['table','arm','id','request','t','frame_index','d_A','d_B','d_C','m_A','m_B','m_C'])
    for table,group in data['menu'].items():
        for arm,rows in group['arms'].items():
            for i,name in enumerate(rows['files']):
                for t,f in enumerate(group['frames']):
                    tab.writerow([table,arm,name,'ABC'[i],t,f,*rows['d']['series'][i][t],*rows['m']['series'][i][t]])
    data['embedded']=standalone
    data['csv']={k:encode((folder/(k+'.csv')).read_bytes()) for k in ['directions','counts']}
    data['csv']['series']=encode(series.getvalue().encode('utf-8-sig'))
    assert len(series.getvalue().splitlines())==65*len(data['files'])+1
    for uid,file in data['files'].items():
        p=root/file.pop('path') if standalone else dest.parent/'streams'/(uid+'.mp4')
        raw=p.read_bytes()
        assert sha256(raw).hexdigest()==file['sha']
        if standalone:
            file['content']=encode(raw)
    template=Path(__file__).with_name('paper_switch14.html').read_text('utf8')
    assert template.count('/*DATA*/null')==1
    s=json.dumps(data,separators=(',',':'),ensure_ascii=False,allow_nan=False).replace('<',r'\u003c')
    with dest.open('x',encoding='utf-8',newline='\n') as f:
        f.write(template.replace('/*DATA*/null',s))
    print(dest.name,len(data['files']),dest.stat().st_size,sha256(dest.read_bytes()).hexdigest())

if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ['embed','bundle']
    root=Path(__file__).resolve().parents[1]
    d=root/'outputs/pickup_paper_20261214'
    render(root,d/'switch'/sys.argv[2],d/sys.argv[3],sys.argv[1]=='embed')
