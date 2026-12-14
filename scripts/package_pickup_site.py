"""Package only completed offline viewing assets, with working local links and distinct raw pairs."""
import hashlib,json,sys
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit,unquote
from zipfile import ZipFile,ZIP_DEFLATED
from pickup_atlas import D, digest


class Links(HTMLParser):
    def __init__(self,base):
        super().__init__()
        self.base=base
        self.count=0

    def handle_starttag(self,tag,attrs):
        for name,ref in attrs:
            if name in {'src','href'} and ref:
                u=urlsplit(ref)
                if not u.path or u.scheme in {'https','http','data'}:
                    continue
                assert u.scheme=='',ref
                file=(self.base/unquote(u.path)).resolve()
                assert file.is_file(),(self.base,ref)
                self.count+=1


def package(folder):
    links=0
    for doc in folder.rglob('*.html'):
        scan=Links(doc.parent)
        scan.feed(doc.read_text('utf8'))
        links+=scan.count
    manifest={p.relative_to(folder).as_posix():digest(p) for p in sorted(folder.rglob('*')) if p.is_file()}
    metadata=(folder/'ray/records.js').read_text('utf8')
    study=json.loads(metadata.removeprefix('const report=').removesuffix(';'))
    assert len(study['cases'])==11
    movies=set()
    for item in study['cases']:
        assert 'panels/'+item['key']+'.jpg' in manifest
        assert 'ray/'+item['photo'] in manifest
        for model in ['ltx','vace','geometry']:
            paths=['ray/'+k for k in item['media'][model]]
            assert len(paths)==2 and manifest[paths[0]]!=manifest[paths[1]]
            if model!='geometry':
                movies.update(manifest[p] for p in paths)
    assert len(movies)==44 and links>20
    if (folder/'carry').is_dir():
        trio=json.loads((folder/'same_plate/result.json').read_text('utf8'))['rows']
        assert len(trio)==3 and len({r['receipt']['first_sha256'] for r in trio})==1
        assert len({r['receipt']['prompt'] for r in trio})==1 and len({r['receipt']['raw_sha256'] for r in trio})==3
        for r in trio:
            assert manifest["same_plate/"+r['key']+".mp4"]==r['receipt']['raw_sha256']
            assert all("same_plate/motion2/"+r['key']+"/"+str(i)+".jpg" in manifest for i in range(65))
        files=[]
        for backend in ('ltx','vace'):
            rows=json.loads((folder/'carry'/backend/'data.json').read_text('utf8'))
            assert len(rows)==10
            for item in rows:
                assert len(item['files'])==2
                for j,record in enumerate(item['files']):
                    name=f"carry/{backend}/{item['key']}/{j}.mp4"
                    assert record['raw_sha256']==manifest[name]
                    files.append(manifest[name])
        assert len(set(files))==40
        groups=json.loads((folder/'selection/runs.json').read_text('utf8'))
        assert sum(len(x['runs']) for x in groups)==11 and sum(len(x['failed']) for x in groups)==7
        for group in groups:
            for item in group['runs']:
                assert item['at_rest_xor']==0
                assert item['sha_raw']==manifest[f"selection/{group['id']}/{item['kind']}.mp4"]
        offsets=json.loads((folder/'clicks/summary.json').read_text('utf8'))
        assert offsets['pooled']['requests']==96
        for photo in offsets['photos']:
            assert len(photo['points'])==17
            for point in photo['points']:
                if 'rejected' not in point:
                    for arm in ['point','agreement']:
                        assert f"clicks/{photo['name']}/{point['idx']}_{arm}.png" in manifest
    for data in (folder/'parts').glob('*/data.json'):
        for row in json.loads(data.read_text('utf8')):
            for video in row['clips']:
                assert manifest['parts/'+data.parent.name+'/'+video['clip']]==video['receipt']['raw_sha256']
    assert all(Path(k).suffix.lower() in {'.md','.jpg','.png','.mp4','.webp','.js','.css','.json','.html','.csv','.svg','.txt','.jpeg'} for k in manifest),set(Path(k).suffix for k in manifest)
    zip_path=folder.with_suffix('.zip')
    with ZipFile(zip_path,'x',compression=ZIP_DEFLATED,compresslevel=3) as z:
        for path in manifest:
            z.write(folder/path,path)
        z.writestr('files.sha256',''.join(h+'  '+k+'\n' for k,h in manifest.items()))
    with ZipFile(zip_path) as z:
        assert z.testzip() is None and len(z.infolist())==len(manifest)+1
    info=dict(name=zip_path.name,bytes=zip_path.stat().st_size,sha256=digest(zip_path),pages=sum(p.endswith('.html') for p in manifest),
              files=len(manifest),links=links,main_raw_mp4_distinct=len(movies))
    with folder.with_suffix('.receipt.json').open('x',encoding='utf8') as fp:
        json.dump(info,fp,indent=2)
    print(info)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2
    folder=D/sys.argv[1]
    assert folder.is_dir() and folder.parent==D
    package(folder)
