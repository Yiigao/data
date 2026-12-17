const $ = id => document.getElementById(id); let selected = null, busy = false, moving = false; let tasks = [];
async function api(path, body) { const r = await fetch(path, body === undefined ? {} : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }); if (!r.ok) { let data; try { data = await r.json() } catch { data = { detail: r.statusText } } throw Error(typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail)) } return r.json() }
function toast(message) { $('toast').textContent = message; $('toast').hidden = false; setTimeout(() => $('toast').hidden = true, 6000) }
function lock() { document.querySelectorAll('[data-dir]').forEach(b => b.disabled = busy || moving); $('start').disabled = busy || moving }
function file(t, path) { return '/files/' + encodeURIComponent(t.id) + '/' + path.split('/').map(encodeURIComponent).join('/') }
function render() { const t = tasks.find(x => x.id === selected); $('historyCount').textContent = tasks.length + ' 个任务'; $('history').replaceChildren(); for (const task of tasks) { let b = document.createElement('button'); b.className = 'historyItem' + (task.id === selected ? ' selected' : ''); b.textContent = task.id; let span = document.createElement('span'); span.textContent = task.stage + ' · ' + ({ running: '执行中', completed: '已完成', failed: '失败', interrupted: '已中断' }[task.status] || task.status); b.append(span); b.onclick = () => { selected = task.id; render() }; $('history').append(b) } if (!t) return; $('taskStage').textContent = t.stage; $('detCount').textContent = t.detections?.length ?? '—'; $('progress').textContent = t.completed + ' / ' + t.planned_ptz.length; $('count').textContent = t.count?.C ?? (t.params.count_enabled ? '待计算' : '未启用'); $('taskError').textContent = [t.error, t.restore_error, t.restored === false ? '相机未成功返回初始位置' : null].filter(Boolean).join('；'); $('classCounts').textContent = t.count ? '按类计数：' + JSON.stringify(t.count.per_class_count) : ''; if (t.detection_image) { const src = file(t, t.detection_image); if ($('detection').getAttribute('src') !== src) $('detection').src = src; $('detection').hidden = false; $('emptyResult').hidden = true } else { $('detection').hidden = true; $('emptyResult').hidden = false } $('gallery').replaceChildren(); for (const item of t.captures) { let a = document.createElement('a'); a.href = file(t, item.image); a.target = '_blank'; a.rel = 'noopener'; let img = document.createElement('img'); img.src = a.href; img.loading = 'lazy'; img.alt = '细节图 ' + (item.index + 1); a.append(img, document.createTextNode('PTZ ' + item.ptz.join(' / '))); $('gallery').append(a) } let a = document.createElement('a'); a.href = file(t, 'task.json'); a.target = '_blank'; a.textContent = '查看任务 PTZ 索引 ↗'; $('gallery').append(a); if (t.count) { let c = document.createElement('a'); c.href = file(t, 'count/summary.json'); c.target = '_blank'; c.textContent = '查看计数数据 ↗'; $('gallery').append(c) } }
let refreshTimer = null, refreshing = false;
async function refresh() {
    clearTimeout(refreshTimer);
    if (refreshing) return;
    refreshing = true;
    try {
        const [list, health] = await Promise.all([api('/api/tasks'), api('/api/health')]);
        tasks = list; busy = health.busy;
        $('connection').textContent = busy ? '● 相机作业中' : '● 服务已连接';
        if (!selected && tasks.length) selected = tasks[0].id;
        render(); lock();
    } catch (e) {
        $('connection').textContent = '服务连接失败'; toast(e.message);
    } finally {
        refreshing = false;
        if ($('autoRefresh').checked && !document.hidden) refreshTimer = setTimeout(refresh, 5000);
    }
}
// 所有小数参数允许任意步长；统一校验非空、有限数、范围和严格正数。
// imgsz保留整数要求；ratio严格大于0；去重阈值为0到1的面积比例。
function readNumber(id) {
    const input = $(id);
    input.setCustomValidity('');
    const value = input.valueAsNumber;
    let message = '';
    if (input.value.trim() === '' || !Number.isFinite(value)) message = '请输入有效数值';
    else if (id === 'imgsz' && !Number.isInteger(value)) message = '推理尺寸必须为整数';
    else if (id === 'ratio' && value <= 0) message = '请输入大于0的数值';
    else if (value < Number(input.min) || value > Number(input.max)) message = '请输入 ' + input.min + ' 至 ' + input.max + ' 范围内的数值';
    if (message) input.setCustomValidity(message);
    if (!input.reportValidity()) throw Error(message || '请检查输入值');
    return value;
}
// 修改输入后清除上次自定义错误，让浏览器重新按当前数值校验。
document.querySelectorAll('input').forEach(input => input.addEventListener('input', () => input.setCustomValidity('')));
$('params').onsubmit = async e => { e.preventDefault(); const raw = $('classes').value.trim(); const classes = raw ? raw.split(/[,，\s]+/).map(Number) : null; if (classes && classes.some(x => !Number.isSafeInteger(x) || x < 0)) { toast('类别请输入非负整数，以逗号分隔'); return } try { $('start').disabled = true; const t = await api('/api/tasks', { classes, confidence: readNumber('confidence'), iou: readNumber('iou'), imgsz: readNumber('imgsz'), min_imaging_ratio: readNumber('ratio'), count_enabled: $('countEnabled').checked, count_confidence: readNumber('countConfidence'), overlap_threshold: readNumber('dedup') }); selected = t.id; busy = true; $('formMessage').textContent = '任务已创建：' + t.id; lock() } catch (e) { toast(e.message); lock() } };
document.querySelectorAll('[data-dir]').forEach(b => b.onclick = async () => { moving = true; lock(); try { const r = await api('/api/ptz', { direction: b.dataset.dir, duration: readNumber('duration') }); $('position').textContent = '当前 PTZ：' + r.ptz.join(' / ') } catch (e) { toast(e.message) } finally { moving = false; lock() } });
// 默认仅查询一次任务状态，不启动视频或周期刷新。
$('refreshTasks').onclick = refresh;
$('autoRefresh').onchange = () => {
    clearTimeout(refreshTimer);
    if ($('autoRefresh').checked) refresh();
};
let frameURL = null, videoEnabled = false, videoTimer = null, videoController = null;
let failureStarted = null;
function stopVideo(message = '预览已关闭') {
    videoEnabled = false;
    clearTimeout(videoTimer);
    if (videoController) videoController.abort();
    $('toggleVideo').textContent = '开启预览';
    $('liveStatus').textContent = '预览已关闭';
    $('videoMessage').hidden = false; $('videoMessage').textContent = message;
    $('live').removeAttribute('src');
    if (frameURL) { URL.revokeObjectURL(frameURL); frameURL = null; }
}
async function video() {
    if (!videoEnabled || document.hidden) return;
    const controller = new AbortController();
    videoController = controller;
    let delay = 1000;
    const timeout = setTimeout(() => controller.abort(), 10000);
    try {
        const r = await fetch('/api/frame', { cache: 'no-store', signal: controller.signal });
        if (!r.ok) { const x = await r.json(); throw Error(x.detail || '视频不可用'); }
        const blob = await r.blob();
        if (!videoEnabled || controller.signal.aborted) return;
        const url = URL.createObjectURL(blob);
        $('live').src = url;
        if (frameURL) URL.revokeObjectURL(frameURL);
        frameURL = url; failureStarted = null;
        $('videoMessage').hidden = true; $('liveStatus').textContent = '● LIVE';
    } catch (e) {
        // 关闭预览或已有新请求时，不让旧请求修改界面。
        if (!videoEnabled || videoController !== controller) return;
        if (controller.signal.aborted) { stopVideo('视频请求超时，已停止重试'); return; }
        if (failureStarted === null) failureStarted = performance.now();
        if (performance.now() - failureStarted >= 15000) {
            stopVideo('视频不可用，已停止重试：' + e.message); return;
        }
        $('videoMessage').hidden = false;
        $('videoMessage').textContent = '等待视频启动：' + e.message;
        $('liveStatus').textContent = '视频未就绪';
        delay = 3000;
    } finally {
        clearTimeout(timeout);
        if (videoController === controller) {
            videoController = null;
            if (videoEnabled && !document.hidden) videoTimer = setTimeout(video, delay);
        }
    }
}
$('toggleVideo').onclick = () => {
    if (videoEnabled) { stopVideo(); return; }
    videoEnabled = true; failureStarted = performance.now();
    $('toggleVideo').textContent = '关闭预览'; video();
};
document.addEventListener('visibilitychange', () => {
    if (document.hidden) { clearTimeout(refreshTimer); stopVideo(); }
    else if ($('autoRefresh').checked) refresh();
});
refresh();
