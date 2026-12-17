from __future__ import annotations
import os
import sys
from typing import List, Optional
os.environ.setdefault('MPLBACKEND', 'Agg')
import json
import math
import threading
import time
from datetime import datetime
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, AliasChoices
import requests
# 直接运行本文件时，Python只默认加入web_console目录。
# 把项目根目录加入模块搜索路径，保证route及原抓拍模块都能导入。
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
from web_console.route import capture_path_from_cycle
from web_console.planner import build_planner_payload, request_planner

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.getenv('PTZ_TASK_ROOT', str(ROOT / 'tasks'))).resolve()
DATA.mkdir(parents=True, exist_ok=True)
STATIC = Path(__file__).resolve().parent / 'static'
camera_lock = threading.Lock()
state_lock = threading.RLock()
camera = None
# 预览线程和抓拍线程可能同时首次访问设备，登录初始化只允许执行一次。
device_init_lock = threading.Lock()

def clean(v):
    if hasattr(v, 'tolist'): return clean(v.tolist())
    if hasattr(v, 'item'): return clean(v.item())
    if isinstance(v, dict): return {str(k): clean(x) for k,x in v.items()}
    if isinstance(v, (list,tuple)): return [clean(x) for x in v]
    return v

def save(t, **values):
    with state_lock:
        t.update(values)
        p = DATA/t['id']/'task.json'
        tmp=p.with_suffix('.tmp')
        tmp.write_text(json.dumps(clean(t),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
        tmp.replace(p)

def get_camera():
    global camera
    with device_init_lock:
        if camera is None:
            from device_driver.new_device_instance import get_device
            candidate=get_device()
            if candidate.lUserID < 0: raise RuntimeError('相机登录失败')
            camera=candidate
        return camera

def metadata(device):
    from camera_contol import get_camera_info as info
    return list(info.pos_sdk(device)), info.getGisInfo(device)

def capture(device,path,attempts=3):
    """在当前位置抓取完整JPEG。瞬时接收失败最多尝试3次，不重新移动云台。"""
    from ctypes import c_long
    from uuid import uuid4
    from PIL import Image
    from device_driver.HCNetSDK import NET_DVR_JPEGPARA,LPNET_DVR_JPEGPARA
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    if attempts<1: raise ValueError('截图尝试次数必须大于0')
    reason='未收到截图'
    for attempt in range(1,attempts+1):
        # 每次使用新临时文件，避免把上次失败留下的残缺文件判为成功。
        temporary=path.with_name('.'+path.stem+'.'+uuid4().hex+'.jpg')
        try:
            p=NET_DVR_JPEGPARA()
            p.wPicSize,p.wPicQuality=0xff,0
            ok=device.Objdll.NET_DVR_CaptureJPEGPicture(
                c_long(device.lUserID),c_long(1),LPNET_DVR_JPEGPARA(p),os.fsencode(temporary))
            if not ok:
                # SDK错误码必须紧接失败调用读取。仅重试接收失败9/接收超时10。
                error=device.Objdll.NET_DVR_GetLastError()
                reason='SDK截图调用失败，错误码 %s' % error
                if error not in (9,10):
                    raise RuntimeError('%s，目标文件：%s' % (reason,path))
            elif not temporary.is_file() or temporary.stat().st_size==0:
                reason='SDK返回成功，但截图文件不存在或为空'
            else:
                try:
                    # verify检查结构，load检查像素能否完整解码，防止坏图进入后续检测。
                    with Image.open(temporary) as image:
                        if image.format!='JPEG': raise ValueError('截图内容不是JPEG')
                        image.verify()
                    with Image.open(temporary) as image:
                        image.load()
                except (OSError,ValueError) as exc:
                    reason='截图文件不完整或无法解码：%s' % exc
                else:
                    temporary.replace(path)
                    return
        finally:
            # 仅清理本次尝试创建的临时文件；成功文件已原子重命名到正式路径。
            if temporary.exists():
                try: temporary.unlink()
                except OSError as exc: print('清理截图临时文件失败：',exc,flush=True)
        print('截图第%s/%s次失败：%s；目标：%s' % (attempt,attempts,reason,path),flush=True)
        if attempt<attempts:
            time.sleep(min(attempt,2))
    raise RuntimeError('%s；连续%s次截图失败，目标文件：%s' % (reason,attempts,path))


class Params(BaseModel):
    # Python 3.9下Pydantic会求值类型注解，不能使用Python 3.10的 | 联合类型。
    # None表示检测所有类别；列表表示指定YOLO类别。
    classes: Optional[List[int]] = Field(default=[39])
    # classes: Optional[List[int]] = Field(default=None)
    confidence: float = Field(default=0.03,ge=0,le=1,allow_inf_nan=False)
    iou: float = Field(default=0.3,ge=0,le=1,allow_inf_nan=False)
    imgsz: int = Field(default=640,ge=320,le=4096)
    count_enabled: bool = False
    count_confidence: float = Field(default=0.25,ge=0,le=1,allow_inf_nan=False)
    # 球面面积重叠比例tau：无单位，沿用实验默认值0.1；兼容旧客户端字段名。
    overlap_threshold: float = Field(default=0.1,ge=0,le=1,allow_inf_nan=False,
        validation_alias=AliasChoices('overlap_threshold','dedup_degrees'))
    min_imaging_ratio: float = Field(default=0.02,gt=0,le=1,allow_inf_nan=False)

class Move(BaseModel):
    direction: str
    duration: float = Field(default=0.3,ge=0.05,le=5,allow_inf_nan=False)

def run(t,p):
    initial=device=None
    folder=DATA/t['id']
    try:
        print(111)
        import cv2
        import static_cap as model
        from camera_contol import get_camera_info as info
        from utils import oth
        device=get_camera()
        initial,view=metadata(device)
        save(t,initial_ptz=initial,initial_view=view,stage='广角截图')
        wide=folder/'wide'/(t['id']+'.jpg')
        print(222)
        capture(device,wide)
        print(333)
        model.YOLO_CLASSES=p.classes
        model.YOLO_CONF=p.confidence
        model.YOLO_IOU=p.iou
        model.YOLO_IMGSZ=p.imgsz
        model.MIN_IMAGING_RATIO=p.min_imaging_ratio
        model.SAVE_YOLO_ANNOTATED=False
        model.YOLO_JSON_PATH=str(folder/'wide'/'detections.json')
        model.YOLO_TXT_PATH=str(folder/'wide'/'detections.txt')
        save(t,stage='检测')
        image=cv2.imread(str(wide))
        if image is None: raise RuntimeError('无法解码广角图')
        if image.shape[:2] != (1440,2560):
            raise RuntimeError('现有几何算法标定为2560x1440，请设置相机JPEG分辨率后重试')
        dets=model.detect_and_save_yolo(str(wide),t['id'])
        for d in dets:
            x1,y1,x2,y2=map(int,d['xyxy'])
            cv2.rectangle(image,(x1,y1),(x2,y2),(20,220,120),2)
            cv2.putText(image,str(d['cls'])+' '+format(d['conf'],'.2f'),(x1,max(20,y1-8)),cv2.FONT_HERSHEY_SIMPLEX,.7,(20,220,120),2)
        box=wide.with_name(wide.stem+'_box'+wide.suffix)
        if not cv2.imwrite(str(box),image): raise RuntimeError('检测图保存失败')
        save(t,detection_image='wide/'+box.name,detections=dets,stage='建模')
        path=[]
        if dets:
            models,planner,timing=model.build_planner_json_only(dets=dets,view_dict=view,now_ptz=initial,snapshot_zoom=float(initial[2]),write_file=False)
            # 正式实验Full协议：固定起点的单点截面 + 紧凑抓拍集合。
            planner=build_planner_payload(clean(planner['targets']),initial)
            save(t,planner=planner,timing=timing,stage='路径规划')
            raw_response,payload=request_planner(planner['targets'],initial)
            save(t,planner_request=payload,planner_response=raw_response)
            coords=raw_response['coords']
            for c in coords:
                if len(c)!=3 or not all(math.isfinite(float(v)) for v in c): raise RuntimeError('规划器返回非法PTZ')
                if not 1<=float(c[2])<=model.CAMERA_Z_MAX: raise RuntimeError('规划变焦超出范围')
            # 不按最近点重新排序；严格沿规划环路从起点后一节点开始抓拍。
            path=oth.format_coordinates(capture_path_from_cycle(coords,initial))
            save(t,planner_coords=coords,cycle_ptz=[initial]+path+[initial])
        save(t,planned_ptz=path,stage='细节抓拍')
        for index,target in enumerate(path):
            if not info.gotopos_sdk_sync_e(device,list(target)): raise RuntimeError('PTZ未到位，停止抓拍')
            info.focus_sdk(device,8,5,2.5)
            # 对焦后额外留出短暂稳定时间；是否足够需实机验证。
            time.sleep(0.5)
            actual,actual_view=metadata(device)
            name=t['id']+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.jpg'
            capture(device,folder/'detail'/name)
            t['captures'].append(dict(index=index,planned_ptz=target,ptz=actual,viewing_angle_dict=actual_view,image='detail/'+name))
            save(t,completed=len(t['captures']))
        # 所有细节节点拍完先回起点，再运行离线计数；回位不重复拍照。
        save(t,stage='返回起点')
        if not info.gotopos_sdk_sync_e(device,list(initial)):
            raise RuntimeError('抓拍后返回起点失败')
        save(t,restored=True)
        if p.count_enabled:
            save(t,stage='球面去重计数')
            from utils.spherical_count_geodesic_new import solve_pt_for_image_new,dedup_spherical_mutual_best_by_image
            targets=[]
            for item in t['captures']:
                targets.extend(solve_pt_for_image_new(item['ptz'],item['viewing_angle_dict'],str(folder/item['image']),p.classes,p.count_confidence))
            # 与实验一致：R=交集面积/min(两框球面面积)，仅跨图同类参与聚簇。
            if targets: labels,groups,stats=dedup_spherical_mutual_best_by_image(targets,tau=p.overlap_threshold,metric='max',verbose=False)
            else: labels,groups,stats=[],{},{'N':0,'C':0,'tau':p.overlap_threshold,'metric':'max','per_class_count':{}}
            save(t,stage='保存分类目标裁剪图')
            from web_console.crops import save_target_crops
            # 同类同一去重簇的所有视角保存在同一目标目录，便于复核合并结果。
            crops=save_target_crops(groups,folder/'count'/'crops')
            (folder/'count'/'summary.json').write_text(json.dumps(clean(dict(stats=stats,groups=groups,labels=labels,targets=targets,crops=crops)),ensure_ascii=False,indent=2),encoding='utf8')
            save(t,count=clean(stats),count_crops=crops)
        save(t,status='completed',stage='完成')
    except Exception as exc:
        save(t,status='failed',stage='失败',error=str(exc))
    finally:
        try:
            # 异常退出时兜底回位；正常流程已经回位则无需再次移动。
            if device is not None and initial is not None and not t.get('restored'):
                from camera_contol import get_camera_info as info
                save(t,restored=bool(info.gotopos_sdk_sync_e(device,list(initial))))
        except Exception as exc: save(t,restore_error=str(exc))
        finally:
            try: save(t,finished_at=datetime.now().isoformat())
            finally: camera_lock.release()

app=FastAPI()
app.mount('/static',StaticFiles(directory=STATIC),name='static')
app.mount('/files',StaticFiles(directory=DATA),name='files')

@app.on_event('startup')
def recover():
    for f in DATA.glob('*/task.json'):
        try:
            t=json.loads(f.read_text(encoding='utf8'))
            if t.get('status')=='running': save(t,status='interrupted',stage='服务重启，任务中断')
        except (ValueError,OSError): pass

@app.get('/')
def index(): return FileResponse(STATIC/'index.html')

@app.get('/api/tasks')
def tasks():
    result=[]
    with state_lock:
        for f in sorted(DATA.glob('*/task.json'),reverse=True):
            try: result.append(json.loads(f.read_text(encoding='utf8')))
            except (OSError,ValueError): pass
    return result

@app.post('/api/tasks',status_code=202)
def start(p:Params):
    if p.classes is not None and (not p.classes or any(v<0 for v in p.classes)): raise HTTPException(422,'类别应为非负整数')
    if not camera_lock.acquire(blocking=False): raise HTTPException(409,'相机忙，请等待当前操作完成')
    try:
        tid=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        for name in ('wide','detail','count'): (DATA/tid/name).mkdir(parents=True,exist_ok=False)
        t=dict(id=tid,status='running',stage='初始化',params=p.model_dump(),captures=[],planned_ptz=[],completed=0)
        save(t)
        threading.Thread(target=run,args=(t,p),daemon=True).start()
        return {'id':tid}
    except Exception:
        camera_lock.release()
        raise

@app.post('/api/ptz')
def move(p:Move):
    if p.direction not in ('up','down','left','right','zoomin','zoomout'): raise HTTPException(422,'未知方向')
    if not camera_lock.acquire(blocking=False): raise HTTPException(409,'相机忙，抓拍期间禁止手动移动')
    try:
        from camera_contol import base_control_sdk as controls
        d=get_camera()
        try:
            getattr(controls,'start_'+p.direction)(d)
            time.sleep(p.duration)
        finally: getattr(controls,'stop_'+p.direction)(d)
        return {'ptz':metadata(d)[0]}
    except Exception as exc: raise HTTPException(503,str(exc))
    finally: camera_lock.release()

# SDK在服务端取流/解码，网页只接收JPEG；不需要浏览器插件或本地播放窗口。
frame_lock=threading.Lock()
latest=None
preview_error='等待SDK视频'
preview_started=False
preview_stop=threading.Event()
preview_thread=None
preview_last_request=0.0
# 无预览请求约5秒后退出取流循环，并释放解码资源。
PREVIEW_IDLE_SECONDS=5.0

def open_preview():
    """默认复用项目SDK预览；RTSP仅作为显式配置的备选。"""
    mode=os.getenv('PTZ_PREVIEW_BACKEND','sdk').lower()
    if mode=='sdk':
        from camera_contol.play_sdk import CameraPreview
        d=get_camera()
        if d.play_ctrl_dll is None:
            raise RuntimeError('缺少PlayCtrl解码库，请检查device_driver/lib中的平台库及依赖')
        cap=CameraPreview(d)
        try:
            # hwnd=0：沿用项目已有的后台解码回调，不创建显示窗口。
            cap.start_preview(hwnd=0,channel=int(os.getenv('PTZ_CHANNEL','1')),
                              stream_type=int(os.getenv('PTZ_STREAM_TYPE','1')))
            return cap
        except Exception:
            cap.release()
            raise
    if mode=='rtsp':
        import cv2
        url=os.getenv('PTZ_RTSP_URL')
        if not url: raise RuntimeError('RTSP模式需要设置PTZ_RTSP_URL')
        return cv2.VideoCapture(url,cv2.CAP_FFMPEG,[cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,5000,cv2.CAP_PROP_READ_TIMEOUT_MSEC,5000])
    raise RuntimeError('PTZ_PREVIEW_BACKEND仅支持sdk或rtsp')

def preview_loop():
    global latest,preview_error
    while not preview_stop.is_set() and time.monotonic()-preview_last_request<PREVIEW_IDLE_SECONDS:
        cap=None
        try:
            import cv2
            cap=open_preview()
            if not cap.isOpened(): raise RuntimeError('视频取流启动失败')
            last_frame=time.monotonic()
            last_publish=0.0
            while not preview_stop.is_set() and time.monotonic()-preview_last_request<PREVIEW_IDLE_SECONDS:
                if getattr(cap,'error',None): raise RuntimeError(cap.error)
                ok,img=cap.read()
                now=time.monotonic()
                if not ok:
                    # SDK启动解码需要等待首帧；短暂没有帧不立即重建流。
                    if now-last_frame>10: raise RuntimeError('10秒未收到解码帧，正在重新连接')
                    preview_stop.wait(.05)
                    continue
                last_frame=now
                # 仅编码网页需要的帧，避免每帧JPEG编码占用推理资源。
                if now-last_publish<.2: continue
                h,w=img.shape[:2]
                img=cv2.resize(img,(min(w,1280),int(h*min(w,1280)/w)))
                ok,jpg=cv2.imencode('.jpg',img,[cv2.IMWRITE_JPEG_QUALITY,80])
                if not ok: raise RuntimeError('预览JPEG编码失败')
                with frame_lock:
                    latest=(now,jpg.tobytes())
                    preview_error=''
                last_publish=now
        except Exception as exc:
            preview_error=str(exc)
        finally:
            if cap is not None:
                try: cap.release()
                except Exception as exc: preview_error='释放预览失败：'+str(exc)
        preview_stop.wait(2)

@app.on_event('shutdown')
def close_preview():
    # 先通知线程退出，再由取流线程停止SDK预览并释放PlayCtrl端口。
    preview_stop.set()
    if preview_thread is not None: preview_thread.join(timeout=7)

@app.get('/api/frame')
def frame():
    global preview_started,preview_thread,preview_last_request
    with frame_lock:
        preview_last_request=time.monotonic()
        if preview_thread is None or not preview_thread.is_alive():
            preview_started=True
            preview_stop.clear()
            preview_thread=threading.Thread(target=preview_loop,daemon=True)
            preview_thread.start()
        current=latest
    if current is None or time.monotonic()-current[0]>5: raise HTTPException(503,preview_error or '等待视频帧')
    return Response(current[1],media_type='image/jpeg',headers={'Cache-Control':'no-store'})

@app.get('/api/health')
def health(): return {'busy':camera_lock.locked(),'preview_error':preview_error,'preview_backend':os.getenv('PTZ_PREVIEW_BACKEND','sdk')}


if __name__ == '__main__':
    import uvicorn
    # 支持PyCharm或命令行直接运行app.py；统一相对模型路径的基准。
    os.chdir(ROOT)
    # 仅运行一个进程，保证相机互斥锁和视频缓存由同一进程管理。
    uvicorn.run(app, host=os.getenv('PTZ_HOST', '0.0.0.0'),
                port=int(os.getenv('PTZ_PORT', '8080')), workers=1)
