"""Local web UI and durable SSH job queue for the category bite pipeline."""
import argparse
import asyncio
from contextlib import asynccontextmanager
from io import BytesIO
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import threading
import time
import uuid
import zipfile

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
REFERENCE = REPO / 'outputs/category_bite_sausage_compact_v7_20261010'
if not REFERENCE.is_dir():
    REFERENCE = REPO / 'results/category_bite_sausage_compact_v7_20261010'
EVIDENCE = REPO / 'outputs/material_transfer_20261011'
if not EVIDENCE.is_dir():
    EVIDENCE = REPO / 'results/material_transfer_20261011'
DATA = Path(os.environ.get('FOODSTATE_DEMO_DATA', REPO / 'outputs/web_demo'))
HOST = os.environ.get('FOODSTATE_DEMO_HOST', 'gp40')
REMOTE = os.environ.get('FOODSTATE_DEMO_REMOTE', '/host/space0/guo-z/tf-ufi/web_demo')
CODE = os.environ.get('FOODSTATE_DEMO_CODE', '/host/space0/guo-z/tf-ufi/category_bite_sausage_compact_v7_20261010/code')
MATERIAL_CODE = os.environ.get('FOODSTATE_MATERIAL_CODE','/host/space0/guo-z/tf-ufi/material_transfer_20261011/release_v7')
GPU = int(os.environ.get('FOODSTATE_DEMO_GPU', '0'))
MAX_GPUS = int(os.environ.get('FOODSTATE_DEMO_MAX_GPUS','6'))
TERMINAL = {'complete', 'failed', 'unsupported'}
STAGES = [('plan','识别材质与选择取食方式'),('observe', '识别食物与盘面'), ('geometry', '选取一口与构建空间关系'),
          ('finish', '重建取走后的盘面'), ('generate', '生成托起的第一口'),
          ('detail', '细化食物外观'), ('layers', '生成勺面与接触光影'),
          ('exposure', '补全新露出的区域'), ('harmonize', '统一材质与光照'),('measure','测量输出轮廓与承托关系')]
LOCK = threading.RLock()
STOP = threading.Event()
SSH = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=12', '-o', 'ServerAliveInterval=30', HOST]


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def job_dir(job_id):
    if not re.fullmatch(r'[0-9a-f]{32}', job_id):
        raise HTTPException(404, '任务不存在')
    folder = DATA / job_id
    if not (folder / 'job.json').exists():
        raise HTTPException(404, '任务不存在')
    return folder


def update(folder, **fields):
    with LOCK:
        job = read(folder / 'job.json') if (folder / 'job.json').exists() else {}
        job.update(fields, updated_at=time.time())
        temp = folder / 'job.tmp'
        temp.write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding='utf-8')
        temp.replace(folder / 'job.json')
        return job


def command(argv, *, timeout=90):
    result = subprocess.run(argv, capture_output=True, timeout=timeout,
                            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    if result.returncode:
        raise RuntimeError(result.stderr.decode('utf-8', 'replace').strip()[-2000:] or 'Command failed')
    return result.stdout.decode('utf-8', 'replace')


def ssh(*argv, timeout=90):
    return command(SSH + [shlex.join(map(str, argv))], timeout=timeout)


def upload(folder):
    job=read(folder/'job.json');mode=job.get('mode','legacy')
    remote = REMOTE + '/' + folder.name
    update(folder, status='uploading', stage='uploading', connection_issue=None)
    launch = shlex.join(['python3', remote + '/remote_runner.py', '--root', remote,
                         '--code', MATERIAL_CODE if mode=='material' else CODE, '--gpu', str(GPU),'--mode',mode,
                         '--max-gpus',str(MAX_GPUS),*(['--profile',job.get('profile','balanced')] if mode=='material' else [])])
    bundle=BytesIO()
    with zipfile.ZipFile(bundle,'w',zipfile.ZIP_DEFLATED) as archive:
        archive.write(folder/'upload.png','upload/input.png')
        archive.write(HERE/'remote_runner.py','remote_runner.py')
        archive.write(REFERENCE/'policy.json','policy.json')
    unpack='import io,sys,zipfile;zipfile.ZipFile(io.BytesIO(sys.stdin.buffer.read())).extractall('+repr(remote)+')'
    script=shlex.join(['python3','-c',unpack])+' && (nohup '+launch+' > '+shlex.quote(remote+'/runner.log')+' 2>&1 < /dev/null &)'
    result=subprocess.run(SSH+[script],input=bundle.getvalue(),capture_output=True,timeout=90,
                          creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    if result.returncode:raise RuntimeError(result.stderr.decode('utf-8','replace')[-2000:])
    update(folder, remote_started=True, status='waiting_gpu', stage='waiting_gpu', remote_root=remote)


def download(folder, remote):
    update(folder, status='downloading', stage='downloading')
    export = folder / 'export'
    export.mkdir(exist_ok=True)
    files = ['before.png', 'selected.png', 'policy.json', 'selection.json', 'run.json',
             'result_11.png', 'result_23.png', 'result_11.json', 'result_23.json']
    if read(folder/'job.json').get('mode')=='material':files+=['quality.json','source_plan.json']
    command(['scp','-q','-o','BatchMode=yes',HOST+':'+remote+'/export.zip',str(folder/'transfer.zip')],timeout=180)
    with zipfile.ZipFile(folder/'transfer.zip') as bundle:
        for name in files:(export/name).write_bytes(bundle.read('export/'+name))
        (folder/'pipeline.log').write_bytes(bundle.read('pipeline.log'))
    with zipfile.ZipFile(folder / 'results.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        for f in export.iterdir():
            archive.write(f, f.name)
    update(folder, status='complete', stage='complete', finished_at=time.time(), connection_issue=None)


def worker():
    while not STOP.is_set():
        with LOCK:
            pending = sorted((p.parent for p in DATA.glob('*/job.json') if read(p)['status'] not in TERMINAL),
                             key=lambda p: read(p / 'job.json')['created_at'])
        if not pending:
            STOP.wait(2)
            continue
        folder = pending[0]
        try:
            job = read(folder / 'job.json')
            if not job.get('remote_started'):
                upload(folder)
            remote = REMOTE + '/' + folder.name
            status = json.loads(ssh('cat', remote + '/status.json', timeout=30))
            fields = {k: v for k, v in status.items() if k not in ['status', 'stage', 'updated_at']}
            # Completion is published locally only after the actual outputs arrive.
            update(folder, **fields, status='downloading' if status['status'] == 'complete' else status['status'],
                   stage='downloading' if status['status'] == 'complete' else status['stage'], connection_issue=None)
            if status['status'] == 'complete':
                download(folder, remote)
            elif status['status'] in {'failed', 'unsupported'}:
                log = ssh('tail', '-n', '100', remote + '/pipeline.log')
                (folder / 'pipeline.log').write_text(log, encoding='utf-8')
        except Exception as exc:
            update(folder, connection_issue=str(exc)[-1200:], last_connection_attempt=time.time())
        STOP.wait(8)


@asynccontextmanager
async def lifespan(app):
    DATA.mkdir(parents=True, exist_ok=True)
    STOP.clear()
    thread = threading.Thread(target=worker, daemon=True, name='demo-jobs')
    thread.start()
    yield
    STOP.set()


app = FastAPI(title='FoodState · First Bite', lifespan=lifespan)
app.mount('/static', StaticFiles(directory=HERE / 'static'), name='static')
app.mount('/experiments', StaticFiles(directory=EVIDENCE,html=True,check_dir=False), name='experiments')


@app.middleware('http')
async def local_requests(request: Request, call_next):
    # Same-origin local app; do not let unrelated websites enqueue GPU work.
    if request.method == 'POST':
        origin = request.headers.get('origin')
        if origin and origin.rstrip('/') != str(request.base_url).rstrip('/'):
            from fastapi.responses import JSONResponse
            return JSONResponse({'detail': 'Only same-origin uploads are accepted'}, status_code=403)
    return await call_next(request)


@app.get('/')
def index():
    return FileResponse(HERE / 'static/index.html', headers={'Cache-Control': 'no-cache'})


@app.get('/api/config')
def config():
    return dict(category='material', version='material-transfer-v7',execution='parallel-v6',max_gpus=MAX_GPUS,
                stages=[dict(id=k, label=v) for k, v in STAGES], seeds=[11, 23], host=HOST)


@app.get('/api/health')
def health():
    try:
        gpu = ssh('nvidia-smi', '-i', str(GPU), '--query-gpu=name,memory.used,utilization.gpu',
                  '--format=csv,noheader,nounits', timeout=18).strip()
        return dict(online=True, host=HOST, gpu=gpu)
    except Exception as exc:
        return dict(online=False, host=HOST, reason=str(exc))


def public(job):
    result = dict(job)
    policy_file=DATA/job['id']/'export/policy.json'
    if policy_file.exists():result['algorithm_version']=read(policy_file).get('version')
    base = '/api/jobs/' + job['id']
    result['before'] = base + '/files/before.png' if job['status'] == 'complete' else base + '/files/upload.png'
    result['outputs'] = [dict(seed=s, url=base + '/files/result_%d.png' % s) for s in [11, 23]] if job['status'] == 'complete' else []
    return result


@app.get('/api/jobs')
def jobs():
    with LOCK:
        rows = [read(p) for p in DATA.glob('*/job.json')]
    return [public(j) for j in sorted(rows, key=lambda j: j['created_at'], reverse=True)]


@app.get('/api/jobs/{job_id}')
def get_job(job_id: str):
    with LOCK:
        return public(read(job_dir(job_id) / 'job.json'))


@app.post('/api/jobs', status_code=202)
async def create_job(request: Request, name: str = 'photo',mode: str='material',profile: str='balanced'):
    if mode not in ['material','legacy']:raise HTTPException(400,'未知处理模式')
    if profile not in ['balanced','full']:raise HTTPException(400,'未知生成质量设置')
    blob = bytearray()
    async for chunk in request.stream():
        blob.extend(chunk)
        if len(blob) > 20 * 1024 * 1024:
            raise HTTPException(413, '图片请小于 20 MB')
    try:
        photo = Image.open(BytesIO(blob))
        if photo.format not in {'JPEG', 'PNG', 'WEBP'}:
            raise ValueError('请上传 JPG、PNG 或 WebP 图片')
        if min(photo.size) < 128 or photo.width * photo.height > 40_000_000:
            raise ValueError('图片短边至少 128 像素，总像素不超过 4000 万')
        photo = ImageOps.exif_transpose(photo).convert('RGB')
        # Apply the exact pipeline input normalization before showing the preview.
        scale = min(1, 1024 / max(photo.size))
        size = tuple(max(32, round(v * scale / 32) * 32) for v in photo.size)
        photo = photo.resize(size, Image.Resampling.LANCZOS)
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        raise HTTPException(400, str(exc) or '无法读取图片') from exc
    job_id = uuid.uuid4().hex
    folder = DATA / job_id
    folder.mkdir(parents=True)
    photo.save(folder / 'upload.png')
    job = update(folder, id=job_id, name=Path(name.replace('\\', '/')).name[:160],
                 status='queued', stage='queued', created_at=time.time(),
                 completed_stages=[], size=list(size), remote_started=False,mode=mode,profile=profile)
    return public(job)


@app.get('/api/jobs/{job_id}/files/{filename}')
def job_file(job_id: str, filename: str):
    folder = job_dir(job_id)
    names = {'upload.png', 'results.zip', 'pipeline.log', 'before.png', 'selected.png',
             'result_11.png', 'result_23.png', 'run.json', 'policy.json', 'selection.json','quality.json','source_plan.json'}
    if filename not in names:
        raise HTTPException(404)
    path = folder / filename if filename in {'upload.png', 'results.zip', 'pipeline.log'} else folder / 'export' / filename
    if not path.exists():
        raise HTTPException(404, '文件尚未生成')
    return FileResponse(path, filename=filename if filename == 'results.zip' else None)


def example_rows():
    return read(REFERENCE / 'manifest.json')['cases']


@app.get('/api/examples')
def examples():
    return [dict(id=r['id'], name='示例 %02d' % (i + 1), before='/api/examples/' + r['id'] + '/before.png',
                 outputs=[dict(seed=s, url='/api/examples/' + r['id'] + '/result_%d.png' % s) for s in [11, 23]],
                 source=r.get('source_url'), attribution='Nutrition5k · CC BY 4.0', precomputed=True)
            for i, r in enumerate(example_rows())]


@app.get('/api/examples/{case}/{filename}')
def example_file(case: str, filename: str):
    row = next((r for r in example_rows() if r['id'] == case), None)
    if not row or filename not in {'before.png', 'result_11.png', 'result_23.png'}:
        raise HTTPException(404)
    path = REFERENCE / row['input'] if filename == 'before.png' else (
        REFERENCE / 'joint_final' / case / 'qwen_surface' /
        ('sigma0.95_seed' + filename.split('_')[1].split('.')[0]) / 'final.png')
    return FileResponse(path)


if __name__ == '__main__':
    import uvicorn
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=7860)
    args = parser.parse_args()
    uvicorn.run(app, host='127.0.0.1', port=args.port, log_level='info')
