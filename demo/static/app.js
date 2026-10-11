const $ = (id) => document.getElementById(id);
const state = {examples: [], jobs: [], config: null, selected: null, source: null, seed: 11, mode: 'slider', uploading: false};
const terminal = new Set(['complete', 'failed', 'unsupported']);
const statusNames = {queued: '等待处理', uploading: '上传至服务器', waiting_gpu: '等待计算资源', running: '正在生成', downloading: '接收结果', complete: '已完成', failed: '生成失败', unsupported: '未找到适合的一口'};
let objectURL = null;

async function api(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) {
    let message = `请求失败 (${response.status})`;
    try { message = (await response.json()).detail || message; } catch (_) {}
    throw new Error(message);
  }
  return response.json();
}
function message(text) { $('message').textContent = text || ''; $('message').hidden = !text; }
function duration(seconds) { const m = Math.floor(seconds / 60); return `${m} 分 ${Math.floor(seconds % 60)} 秒`; }
function stageName(id) { return state.config?.stages.find(s => s.id === id)?.label || ({prepare:'准备输入图片',export:'打包生成结果'})[id] || statusNames[id] || '正在准备'; }
function setImage(id, url) { if ($(id).getAttribute('src') !== url) $(id).src = url; }
function setSource(source, preview, name) {
  state.source = source;
  setImage('input-preview', preview); $('input-preview').hidden = false; $('drop-prompt').hidden = true;
  $('file-info').textContent = name; $('generate').disabled = state.uploading;
  $('generate').firstElementChild.textContent = source.example ? '用此示例重新生成' : '生成第一口';
}
function chooseFile(file) {
  if (!file) return;
  if (!['image/jpeg', 'image/png', 'image/webp'].includes(file.type)) { message('请选择 JPG、PNG 或 WebP 图片'); return; }
  if (file.size > 20 * 1024 * 1024) { message('图片请小于 20 MB'); return; }
  if (objectURL) URL.revokeObjectURL(objectURL);
  objectURL = URL.createObjectURL(file);
  state.selected = {type: 'upload', before: objectURL};
  localStorage.removeItem('foodstate-active'); message('');
  setSource({file, name: file.name}, objectURL, file.name);
  render();
}
function focusWorkspace() { document.querySelector('.result-card').scrollIntoView({behavior: window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth', block: 'start'}); }
function chooseExample(example, focus = false) {
  state.selected = {...example, type: 'example'}; state.seed = 11;
  localStorage.removeItem('foodstate-active'); message('');
  setSource({url: example.before, name: example.id + '.png', example: true}, example.before, example.name + ' · 预计算结果');
  render(); if (focus) focusWorkspace();
}
function chooseJob(job, focus = false) {
  state.selected = {...job, type: 'job'}; state.seed = 11;
  localStorage.setItem('foodstate-active', job.id); message('');
  setSource({url: job.before, name: job.name}, job.before, job.name);
  $('inference-profile').value = job.inference_profile || job.profile || 'full';
  $('generate').disabled = !terminal.has(job.status);
  $('generate').firstElementChild.textContent = terminal.has(job.status) ? '重新生成' : '任务已提交';
  render(); if (focus) focusWorkspace();
}
function renderProgress() {
  const selected = state.selected;
  const job = selected?.type === 'job' ? selected : null;
  const done = job?.completed_stages || [];
  const mode = job?.mode || (selected?.type === 'example' ? 'legacy' : $('algorithm-mode').value);
  const stages = (state.config?.stages || []).filter(stage => mode !== 'legacy' || !['plan', 'measure'].includes(stage.id));
  const completed = stages.filter(stage => done.includes(stage.id)).length;
  $('stages').replaceChildren(...stages.map(stage => {
    const li = document.createElement('li'); li.textContent = stage.label;
    li.className = done.includes(stage.id) ? 'done' : (job?.stage === stage.id || job?.active_stages?.includes(stage.id) ? 'current' : ''); return li;
  }));
  $('process-title').textContent = job ? (job.status === 'running' ? (job.active_stages?.length > 1 ? '同时生成食物、勺面与缺口' : stageName(job.stage)) : statusNames[job.status]) : (selected?.type === 'example' ? '示例已生成，可直接对比' : '等待开始');
  $('progress-bar').style.width = `${job && stages.length ? completed / stages.length * 100 : 0}%`;
  $('stage-progress').setAttribute('aria-valuemax', stages.length);
  $('stage-progress').setAttribute('aria-valuenow', job ? completed : 0);
  $('progress-note').textContent = !job ? '提交图片后，这里会显示完整流程的真实进度。' :
    job.connection_issue ? '与服务器的连接暂时中断，正在自动重连；已启动的计算仍在服务器继续。' :
    job.status === 'unsupported' ? (mode === 'legacy' ? '未找到适合当前香肠流程的一口，请换一张盘面与香肠更清晰的照片。' : '未找到能可靠定位并承托的一口。请使用食物边界与盘面清晰的照片；液体尚不支持。') :
    job.status === 'failed' ? `在「${stageName(job.failed_stage || job.stage)}」阶段停止，可查看日志。` :
    job.status === 'complete' ? `两个结果均已生成。${job.inference_profile === 'balanced' ? '已使用标准模式，按阶段分配计算。' : job.execution === 'parallel-v6' ? '已使用并行加速和完整采样。' : ''}请查看食物外观、承托和盘面变化。` :
    job.status === 'waiting_gpu' ? '任务已到达服务器，空闲后自动开始。' :
    job.status === 'queued' ? '任务已保存，队列按提交顺序执行。' :
    `已完成 ${completed} / ${stages.length} 个阶段。阶段耗时不同，不代表完成时间比例。`;
  $('elapsed').textContent = job ? duration(Math.max(0, (job.finished_at || Date.now() / 1000) - job.created_at)) : '';
  $('elapsed').title = '从提交图片到结果下载完成，包含排队与传输';
  $('log-link').hidden = !job || !['failed', 'complete'].includes(job.status);
  if (job) $('log-link').href = `/api/jobs/${job.id}/files/pipeline.log`;
}
function render() {
  const view = state.selected; if (!view) return;
  const ready = view.type === 'example' || (view.type === 'job' && view.status === 'complete');
  const output = ready ? view.outputs.find(o => o.seed === state.seed)?.url : null;
  $('result-title').textContent = view.type === 'example' ? '第一口预览' : (ready ? '你的第一口' : '原图与生成进度');
  $('result-badge').textContent = view.type === 'example' ? '预计算示例' : (view.type === 'job' ? '实时任务 · ' + statusNames[view.status] : '待生成');
  $('result-badge').classList.toggle('live', view.type === 'job');
  $('seed-buttons').hidden = !ready;
  $('slider-view').hidden = !ready || state.mode !== 'slider';
  $('pair-view').hidden = !ready || state.mode !== 'pair';
  $('pending-view').hidden = ready;
  $('mode-slider').classList.toggle('active', state.mode === 'slider');
  $('mode-pair').classList.toggle('active', state.mode === 'pair');
  document.querySelectorAll('[data-seed]').forEach(b => b.classList.toggle('active', +b.dataset.seed === state.seed));
  if (ready) {
    ['before-image', 'pair-before'].forEach(id => setImage(id, view.before));
    ['after-image', 'pair-after'].forEach(id => setImage(id, output));
    $('download-image').href = output; $('download-image').hidden = false;
    $('download-image').download = `first-bite-${state.seed}.png`;
  } else {
    setImage('pending-image', view.before);
    $('pending-caption').textContent = view.type === 'upload' ? '点击「生成第一口」开始' : (view.status === 'running' ? stageName(view.stage) : statusNames[view.status]);
    $('pending-view').classList.toggle('error-state', view.type === 'upload' || ['failed', 'unsupported'].includes(view.status));
    $('download-image').hidden = true;
  }
  $('download-all').hidden = !(ready && view.type === 'job');
  if (ready && view.type === 'job') $('download-all').href = `/api/jobs/${view.id}/files/results.zip`;
  $('result-caption').textContent = view.type === 'example' ? '预计算示例 · Nutrition5k。点击左侧按钮可从原图重新运行，不会直接返回已有结果。' :
    ready ? `${view.food_name ? view.food_name + ' · ' : ''}${view.algorithm_version ? view.algorithm_version + ' · ' : ''}${view.size.join(' × ')} 像素 · 同一输入的两个固定种子结果，均可下载。${view.quality_status === "needs_attention" ? "输出测量发现偏差，请检查轮廓与承托。" : view.quality?.length ? "测量结果不代表视觉合格。" : "该任务未进行输出测量。"}` :
    view.type === 'upload' ? '新流程将自动识别材质并选择取口方式；液体尚不支持。' :
    `${view.food_name ? '当前选取：' + view.food_name + '。' : ''}${view.alternative_from ? '原目标 ' + view.alternative_from + ' 未能定位，已改选另一种可见食物。' : ''}关闭或刷新页面不会中断已启动的服务器任务，可在下方生成记录中恢复查看。`;
  document.querySelectorAll('.example').forEach(el => el.classList.toggle('active', view.type === 'example' && el.dataset.id === view.id));
  const measurement = view.quality?.find(item => item.seed === state.seed);
  $('quality-panel').hidden = !measurement;
  if (measurement) {
    const labels = {food_not_measured:'未可靠分割出勺上食物', ingredient_identity_unconfirmed:'食物类别未获确认', spoon_not_measured:'未可靠分割出勺子', food_contour_drift:'食物轮廓偏离几何条件', food_scale_drift:'食物大小明显变化', visible_support_gap:'食物与勺面之间可能存在间隙', possible_source_refill:'原位置可能被重新补回'};
    const values = [
      ['轮廓重合度', `${Math.round(measurement.food_iou * 100)}%`],
      ['面积 / 几何条件', `${measurement.food_area_ratio.toFixed(2)} 倍`],
      ['可见承托间隙', measurement.support_gap_pixels == null ? '未测得' : `${measurement.support_gap_pixels.toFixed(1)} 像素`],
      ['需要关注', measurement.flags.length ? measurement.flags.map(flag => labels[flag] || flag).join('；') : '本次测量未触发标记']
    ];
    $('quality-details').replaceChildren(...values.map(([name, value]) => {
      const line = document.createElement('p'); const label = document.createElement('strong'); label.textContent = name + '：'; line.append(label, document.createTextNode(value)); return line;
    }));
  }
  renderProgress(); renderHistory();
}
function renderHistory() {
  $('history-section').hidden = !state.jobs.length;
  $('history').replaceChildren(...state.jobs.map(job => {
    const button = document.createElement('button'); button.className = 'history-item';
    button.classList.toggle('active', state.selected?.type === 'job' && state.selected.id === job.id);
    const img = document.createElement('img'); img.src = job.before; img.alt = ''; img.loading = 'lazy';
    const div = document.createElement('div'); const name = document.createElement('strong'); name.textContent = job.name;
    const label = document.createElement('span'); label.textContent = `${statusNames[job.status]} · ${new Date(job.created_at * 1000).toLocaleString('zh-CN', {month: 'numeric', day: 'numeric', hour: '2-digit', minute: '2-digit'})}`;
    div.append(name, label); button.append(img, div); button.onclick = () => chooseJob(job, true); return button;
  }));
}
async function refreshJobs() {
  state.jobs = await api('/api/jobs');
  if (state.selected?.type === 'job') {
    const current = state.jobs.find(j => j.id === state.selected.id);
    if (current) {
      state.selected = {...current, type: 'job'};
      if (terminal.has(current.status) && !state.uploading) {
        $('generate').disabled = false; $('generate').firstElementChild.textContent = '重新生成';
      }
      render();
    }
  }
  renderHistory();
}
async function poll() {
  try { await refreshJobs(); } catch (error) { if (state.selected?.type === 'job') $('progress-note').textContent = '本地服务连接暂时中断，正在重试。'; }
  setTimeout(poll, 5000);
}
async function generate() {
  if (!state.source || state.uploading) return;
  const source = {...state.source}; state.uploading = true; $('generate').disabled = true;
  $('generate').firstElementChild.textContent = '正在提交…'; message('');
  try {
    let blob = source.file;
    if (!blob) { const response = await fetch(source.url); if (!response.ok) throw new Error('无法读取原图'); blob = await response.blob(); }
    const job = await api('/api/jobs?mode=' + $('algorithm-mode').value + '&profile=' + $('inference-profile').value + '&name=' + encodeURIComponent(source.name), {method: 'POST', headers: {'Content-Type': blob.type || 'image/png'}, body: blob});
    state.uploading = false; state.jobs.unshift(job); chooseJob(job);
  } catch (error) { state.uploading = false; message(error.message); $('generate').disabled = false; $('generate').firstElementChild.textContent = '重新提交'; }
}
$('file').onchange = (event) => chooseFile(event.target.files[0]);
['dragenter', 'dragover'].forEach(name => $('dropzone').addEventListener(name, event => {event.preventDefault(); $('dropzone').classList.add('drag');}));
['dragleave', 'drop'].forEach(name => $('dropzone').addEventListener(name, event => {event.preventDefault(); $('dropzone').classList.remove('drag');}));
$('dropzone').addEventListener('drop', event => chooseFile(event.dataTransfer.files[0]));
$('generate').onclick = generate;
$('algorithm-mode').onchange = () => { $('inference-profile').disabled = $('algorithm-mode').value === 'legacy'; renderProgress(); };
$('compare-range').oninput = event => {const value = event.target.value; $('before-clip').style.clipPath = `inset(0 ${100 - value}% 0 0)`; $('divider').style.left = value + '%';};
$('after-image').onload = () => { $('compare').style.aspectRatio = `${$('after-image').naturalWidth} / ${$('after-image').naturalHeight}`; };
['slider', 'pair'].forEach(mode => $('mode-' + mode).onclick = () => {state.mode = mode; render();});
document.querySelectorAll('[data-seed]').forEach(button => button.onclick = () => {state.seed = +button.dataset.seed; render();});
$('refresh-history').onclick = () => refreshJobs().catch(error => message(error.message));
setInterval(renderProgress, 1000);
async function boot() {
  try {
    [state.config, state.examples, state.jobs] = await Promise.all([api('/api/config'), api('/api/examples'), api('/api/jobs')]);
    if (state.config.category !== 'material') {
      $('algorithm-mode').value = 'legacy'; $('algorithm-mode').options[0].disabled = true;
      $('algorithm-mode').options[0].textContent = '材质流程验证中';
      document.querySelector('.scope').textContent = '香肠 / 香肠肉饼 · 当前运行版本';
    }
    $('examples').replaceChildren(...state.examples.map(example => {
      const button = document.createElement('button'); button.className = 'example'; button.dataset.id = example.id;
      const img = document.createElement('img'); img.src = example.before; img.alt = example.name; img.loading = 'lazy';
      const label = document.createElement('span'); label.textContent = example.name;
      const small = document.createElement('small'); small.textContent = '2 个结果'; label.append(small);
      button.append(img, label); button.onclick = () => chooseExample(example, true); return button;
    }));
    const active = localStorage.getItem('foodstate-active');
    const restore = state.jobs.find(job => job.id === active) || state.jobs.find(job => !terminal.has(job.status));
    if (restore) chooseJob(restore); else chooseExample(state.examples[0]);
    poll();
  } catch (error) { message('页面初始化失败：' + error.message); }
  try {
    const health = await api('/api/health');
    $('server').className = 'server ' + (health.online ? 'online' : 'offline');
    $('server').lastElementChild.textContent = health.online ? `${health.host} 已连接` : '服务器暂不可达 · 提交后自动重试';
  } catch (_) { $('server').lastElementChild.textContent = '本地服务暂不可达'; }
}
boot();
