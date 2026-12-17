# -*- coding: utf-8 -*-
"""多倍率单次转向验证：保留原像素转PT函数，记录残余像素/角度误差。"""
from pathlib import Path
import csv
import hashlib
import importlib.util
import json
import math
import random
import statistics
import sys
import time

# ================= 顶部配置 =================
ROOT=Path(__file__).resolve().parent
ORIGINAL_SCRIPT=ROOT/'pt_test.py'
SDK_IMAGE_DIR=r'D:/pyprogramfile/yolov8_bytetrack/test_img_zoom'
OUTPUT_ROOT=ROOT/'pt_angular_validation_results_continuous'
# 每个倍率取得五个方向各自第一次有效测量后，才进入下一个倍率。
ZOOM_LEVELS=[1.0,5.0,10.0,15.0,20.0,23.0]
VALID_MEASUREMENTS_PER_ZOOM=5
RETRY_PAUSE_SECONDS=0.5
# 五个预设方向；数值代表初始位置扰动相对于图像宽高的近似比例。
OFFSET_PATTERNS=[('pan_minus',-.15,0.),('pan_plus',.15,0.),
                 ('tilt_minus',0.,-.15),('tilt_plus',0.,.15),('diagonal',.12,.12)]
SEED=20261019
ARUCO_DICT='DICT_4X4_50'
ARUCO_ID=0
REVERSE_PAN=False
REVERSE_TILT=False
PAN_OFFSET_DEG=0.0
TILT_OFFSET_DEG=0.0
TILT_MIN_DEG,TILT_MAX_DEG=-5.0,90.0
PREP_CENTER_RADIUS_NORMALIZED=0.05  # 仅准备：sqrt((dx/W)^2+(dy/H)^2)<=0.05
PREP_MAX_ITERS=10
PREP_CAPTURE_ATTEMPTS=5
MOVE_TIMEOUT_SECONDS=12.0
PT_READBACK_TOLERANCE_DEG=.2
ZOOM_READBACK_TOLERANCE=.15
STABLE_HOLD_SECONDS=.5
SETTLE_EXTRA_SECONDS=.6
BORDER_MARGIN_PX=2.0
RESTORE_ORIGINAL_POSE=True
# 若有独立标定的内参可填入；键为实际倍率，必须与截图分辨率一致。
# 例如：5.0: {'fx':..., 'fy':..., 'cx':..., 'cy':..., 'width':2560, 'height':1440}
# 留空时按每次SDK报告FoV换算，结果明确标为sdk_fov，不能声称独立光学真值。
INTRINSICS_BY_ZOOM={}
# ===========================================


def save_json(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8');tmp.replace(path)


def load_original():
    sys.path.insert(0,str(ORIGINAL_SCRIPT.parent))
    spec=importlib.util.spec_from_file_location('pt_test_original_adapter',ORIGINAL_SCRIPT)
    m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
    return m


def angdiff(a,b):return abs((float(a)-float(b)+180.)%360.-180.)


def read_pose(m):
    p=m.utils.absoute_sdk_utils_gsoa.pos_sdk()
    if p is None:raise RuntimeError('pos_sdk()返回None')
    p=[float(x) for x in p]
    if p[1]>180:p[1]-=360
    if not all(math.isfinite(x) for x in p):raise RuntimeError('PTZ读数非有限')
    return p


def read_fov(m):
    v=m.utils.absoute_sdk_utils_gsoa.getGisInfo()
    if not v or any(k not in v for k in ('x','y')):raise RuntimeError('读取FoV失败')
    v={'x':float(v['x']),'y':float(v['y'])}
    if not all(0<x<180 for x in v.values()):raise RuntimeError('FoV超出有效范围')
    return v


def move(m,target):
    target=[float(target[0])%360,float(target[1]),float(target[2])]
    if not TILT_MIN_DEG<=target[1]<=TILT_MAX_DEG:raise RuntimeError('目标tilt超过设备范围：'+str(target))
    print('[运动] 目标PTZ='+str(target),flush=True)
    if not m.send_ptz_once(*target):raise RuntimeError('发送PTZ失败')
    start=time.monotonic();history=[];last=None
    while time.monotonic()-start<MOVE_TIMEOUT_SECONDS:
        try:last=read_pose(m)
        except RuntimeError:history=[];time.sleep(.1);continue
        ok=(angdiff(last[0],target[0])<=PT_READBACK_TOLERANCE_DEG+1e-6 and
            abs(last[1]-target[1])<=PT_READBACK_TOLERANCE_DEG+1e-6 and
            abs(last[2]-target[2])<=ZOOM_READBACK_TOLERANCE+1e-6)
        if ok:
            history.append((time.monotonic(),last))
            first=history[0][1]
            if any(angdiff(p[0],first[0])>.05+1e-6 or abs(p[1]-first[1])>.05+1e-6 or abs(p[2]-first[2])>.05+1e-6 for _,p in history):
                history=[history[-1]]
            if history[-1][0]-history[0][0]>=STABLE_HOLD_SECONDS:
                time.sleep(SETTLE_EXTRA_SECONDS);final=read_pose(m)
                if (angdiff(final[0],target[0])<=PT_READBACK_TOLERANCE_DEG+1e-6 and
                    abs(final[1]-target[1])<=PT_READBACK_TOLERANCE_DEG+1e-6 and
                    abs(final[2]-target[2])<=ZOOM_READBACK_TOLERANCE+1e-6 and
                    angdiff(final[0],last[0])<=.05+1e-6 and abs(final[1]-last[1])<=.05+1e-6 and abs(final[2]-last[2])<=.05+1e-6):
                    print('[稳定] 实际PTZ='+str(final),flush=True);return final
                history=[]
        else:history=[]
        time.sleep(.1)
    raise RuntimeError('到位/稳定超时；目标='+str(target)+'；最后读回='+str(last))


def snapshot_files(folder):
    if not folder.is_dir():raise FileNotFoundError('SDK截图目录不存在：'+str(folder))
    return {str(p):(p.stat().st_mtime_ns,p.stat().st_size) for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in ('.png','.jpg','.jpeg','.bmp')}


def capture(m,detector,tag,out):
    folder=Path(SDK_IMAGE_DIR);before=snapshot_files(folder)
    print('[截图] '+tag,flush=True)
    ret=m.utils.absoute_sdk_utils_gsoa.screenshot_save_api_test(tag)
    deadline=time.monotonic()+5.;img=None;source=None
    while time.monotonic()<deadline:
        after=snapshot_files(folder)
        candidates=[p for p,st in after.items() if Path(p).name.startswith(tag) and (p not in before or before[p]!=st)]
        # 原SDK返回时间戳，不假定它一定返回完整路径。
        if isinstance(ret,str):
            rp=Path(ret)
            if rp.is_file() and rp.suffix.lower() in ('.png','.jpg','.jpeg'):candidates.append(str(rp))
        for p in sorted(candidates,reverse=True):
            img=m.cv2.imread(p)
            if img is not None:source=p;break
        if img is not None:break
        time.sleep(.05)
    if img is None:raise RuntimeError('SDK截图后未找到可读图像；请检查实际保存目录')
    dst=out/'images'/(tag+'.png')
    if not m.cv2.imwrite(str(dst),img):raise RuntimeError('保存图像失败')
    gray=m.cv2.cvtColor(img,m.cv2.COLOR_BGR2GRAY)
    corners,ids,rejected=detector.detectMarkers(gray)
    print('[检测] IDs='+str(None if ids is None else ids.flatten().tolist())+'；图片='+str(dst),flush=True)
    if ids is None:return None
    for i,k in enumerate(ids.flatten()):
        if ARUCO_ID is not None and int(k)!=ARUCO_ID:continue
        pts=corners[i].reshape(-1,2);xmin,ymin=pts.min(axis=0);xmax,ymax=pts.max(axis=0)
        h,w=img.shape[:2]
        return {'cx':float((xmin+xmax)/2),'cy':float((ymin+ymax)/2),
                'bw':float(xmax-xmin),'bh':float(ymax-ymin),'W':w,'H':h,
                'marker_id':int(k),'path':str(dst),'source':source,'img':img,
                'full_visible_proxy':bool(xmin>=BORDER_MARGIN_PX and ymin>=BORDER_MARGIN_PX and
                                          xmax<=w-BORDER_MARGIN_PX and ymax<=h-BORDER_MARGIN_PX)}
    return None


def error_px(d):return math.hypot(d['cx']-d['W']/2,d['cy']-d['H']/2)


def prep_center_radius(d):
    return math.hypot((d['cx']-d['W']/2)/d['W'],(d['cy']-d['H']/2)/d['H'])


def center_for_preparation(m,detector,out,prefix):
    prev=None
    for i in range(PREP_MAX_ITERS+1):
        d=None
        for j in range(PREP_CAPTURE_ATTEMPTS):
            d=capture(m,detector,'%s_%02d_%02d'%(prefix,i,j),out)
            if d is not None:break
        if d is None:raise RuntimeError('准备对齐未识别标记')
        err=error_px(d);radius=prep_center_radius(d)
        print('[仅准备居中] 偏移=%.3fpx，归一化半径=%.5f，准备要求<=%.5f'%(err,radius,PREP_CENTER_RADIUS_NORMALIZED),flush=True)
        now=read_pose(m)
        if radius<=PREP_CENTER_RADIUS_NORMALIZED:
            if not d['full_visible_proxy']:raise RuntimeError('准备标记未通过完整可见代理检查')
            return now,d
        if prev is not None and err>prev*1.3+3:raise RuntimeError('准备对齐误差增大，检查控制方向')
        prev=err
        if i==PREP_MAX_ITERS:raise RuntimeError('准备居中未达到归一化范围；原始准备图已保存')
        pt=m.re_absoute_coordinate_test_invert(now[:2],d['cx'],d['cy'],read_fov(m),
             pan_offset_value=PAN_OFFSET_DEG,tilt_offset_value=TILT_OFFSET_DEG,
             fov_w=d['W'],fov_h=d['H'],reverse_pan=REVERSE_PAN,reverse_tilt=REVERSE_TILT)
        move(m,[pt[0],pt[1],now[2]])


def angular_error(d,zoom,fov):
    # 相对于画面中心这一预期位置的两条射线夹角。
    key=next((k for k in INTRINSICS_BY_ZOOM if abs(float(k)-zoom)<=.05+1e-9),None)
    if key is not None:
        k=INTRINSICS_BY_ZOOM[key]
        if (int(k['width']),int(k['height']))!=(d['W'],d['H']):raise ValueError('内参标定与截图分辨率不一致')
        fx,fy,cx,cy=[float(k[a]) for a in ('fx','fy','cx','cy')];source='provided_intrinsics'
    else:
        fx=d['W']/(2*math.tan(math.radians(fov['x'])/2));fy=d['H']/(2*math.tan(math.radians(fov['y'])/2))
        cx=d['W']/2;cy=d['H']/2;source='sdk_fov'
    if min(fx,fy)<=0:raise ValueError('无效焦距')
    q=((d['cx']-cx)/fx,(d['cy']-cy)/fy,1.)
    q0=((d['W']/2-cx)/fx,(d['H']/2-cy)/fy,1.)
    cross=(q[1]*q0[2]-q[2]*q0[1],q[2]*q0[0]-q[0]*q0[2],q[0]*q0[1]-q[1]*q0[0])
    total=math.degrees(math.atan2(math.sqrt(sum(v*v for v in cross)),sum(a*b for a,b in zip(q,q0))))
    horizontal=math.degrees(math.atan2(q[0],1.)-math.atan2(q0[0],1.))
    vertical=math.degrees(math.atan2(q[1],math.hypot(q[0],1.))-math.atan2(q0[1],math.hypot(q0[0],1.)))
    return {'angular_error_deg':total,'horizontal_image_error_deg':horizontal,
            'vertical_image_error_deg':vertical,'angular_scale_source':source,'fx_px':fx,'fy_px':fy,
            'principal_x_px':cx,'principal_y_px':cy}


def trial(m,detector,z,pattern,ref,view,out,i):
    name,ox,oy=pattern
    r={'trial_id':i,'zoom_requested':z,'pattern':name,'offset_fraction_x':ox,'offset_fraction_y':oy,
       'status':'not_started','stage':'initial_offset','formal_pointing_attempted':False,'error':''}
    try:
        # 固定的视场相对扰动，不按测试结果缩小偏移。pan局部比例包含cos(tilt)修正。
        cos_t=math.cos(math.radians(ref[1]))
        if abs(cos_t)<.1:raise RuntimeError('当前俯仰角不适合此局部偏移测试')
        dp=math.degrees(math.atan(2*ox*math.tan(math.radians(view['x'])/2)))/cos_t
        dt=math.degrees(math.atan(2*oy*math.tan(math.radians(view['y'])/2)))
        target=[round((ref[0]+dp)%360,1),round(ref[1]+dt,1),z]
        if not TILT_MIN_DEG<=target[1]<=TILT_MAX_DEG:
            r['status']='offset_outside_tilt_limits';return r
        now=move(m,target);r['zoom_pre']=now[2];r['pan_pre']=now[0];r['tilt_pre']=now[1]
        r['stage']='pre_capture'
        pre=capture(m,detector,'trial%03d_pre'%i,out)
        if pre is None:r['status']='pre_detection_failed';return r
        r.update(pre_path=pre['path'],pre_x=pre['cx'],pre_y=pre['cy'],pre_center_error_px=error_px(pre),
                 pre_full_visible_proxy=pre['full_visible_proxy'],W=pre['W'],H=pre['H'])
        fov_pre=read_fov(m);now=read_pose(m)
        if abs(now[2]-z)>ZOOM_READBACK_TOLERANCE+1e-6:raise RuntimeError('pre抓拍后倍率不符')
        r.update(fov_pre_x=fov_pre['x'],fov_pre_y=fov_pre['y'])
        r['stage']='single_pointing_command'
        pt=m.re_absoute_coordinate_test_invert(now[:2],pre['cx'],pre['cy'],fov_pre,
            pan_offset_value=PAN_OFFSET_DEG,tilt_offset_value=TILT_OFFSET_DEG,
            fov_w=pre['W'],fov_h=pre['H'],reverse_pan=REVERSE_PAN,reverse_tilt=REVERSE_TILT)
        r.update(pan_command=pt[0],tilt_command=pt[1],tilt_command_at_limit=bool(pt[1]<=TILT_MIN_DEG or pt[1]>=TILT_MAX_DEG))
        # 正式像素转PT仅执行这一次，不调用准备对齐函数。
        r['formal_pointing_attempted']=True
        post_pose=move(m,[pt[0],pt[1],z]);r.update(pan_post=post_pose[0],tilt_post=post_pose[1],zoom_post=post_pose[2])
        r['stage']='post_capture'
        post=capture(m,detector,'trial%03d_post'%i,out)
        r['post_path']=str(out/'images'/('trial%03d_post.png'%i))
        if post is None:r['status']='post_detection_failed';return r
        if (pre['W'],pre['H'])!=(post['W'],post['H']):raise RuntimeError('前后图像分辨率不同')
        postview=read_fov(m)
        r.update(post_x=post['cx'],post_y=post['cy'],post_dx_px=post['cx']-post['W']/2,
            post_dy_px=post['cy']-post['H']/2,post_center_error_px=error_px(post),
            post_full_visible_proxy=post['full_visible_proxy'],fov_post_x=postview['x'],fov_post_y=postview['y'])
        r.update(angular_error(post,post_pose[2],postview));r.update(status='complete',stage='finished')
        vis=post['img'].copy()
        m.cv2.drawMarker(vis,(post['W']//2,post['H']//2),(0,255,0),m.cv2.MARKER_CROSS,24,2)
        m.cv2.circle(vis,(round(post['cx']),round(post['cy'])),6,(0,0,255),2)
        m.cv2.putText(vis,'Z=%.1f error=%.5f deg'%(post_pose[2],r['angular_error_deg']),(20,40),m.cv2.FONT_HERSHEY_SIMPLEX,.8,(0,255,255),2)
        m.cv2.imwrite(str(out/'images'/('trial%03d_post_annotated.png'%i)),vis)
    except Exception as e:r.update(status='execution_error',error=repr(e))
    return r


def save_results(out,rows):
    # 原始尝试与采用结果分开保存，失败不能被重试覆盖。
    def write_csv(name,data):
        if not data:return
        fields=list(dict.fromkeys(k for r in data for k in r))
        with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(data)
    write_csv('attempts.csv',rows)
    write_csv('trials.csv',rows)
    selected=[r for r in rows if r.get('selected_for_summary',False)]
    write_csv('selected_trials.csv',selected)
    summary=[]
    for z in ZOOM_LEVELS:
        rr=[r for r in rows if r['zoom_requested']==z]
        attempts=[r for r in rr if r.get('attempt_number',0)>0]
        valid=[r for r in selected if r['zoom_requested']==z]
        a=[r['angular_error_deg'] for r in valid];px=[r['post_center_error_px'] for r in valid]
        q={'zoom_requested':z,'planned_directions':len(OFFSET_PATTERNS),
           'attempted_directions':len({r['direction_id'] for r in attempts}),
           'actual_attempts':len(attempts),'formal_pointing_commands':sum(bool(r.get('formal_pointing_attempted')) for r in attempts),
           'complete_trials':len(valid),'failed_attempts':sum(r['status']!='complete' for r in attempts),
           'retry_attempts':sum(r['attempt_number']>1 for r in attempts),
           'valid_on_retry':sum(r['attempt_number']>1 for r in valid),
           'zoom_setup_failed_directions':sum(r['status']=='zoom_setup_failed' for r in rr),
           'angular_error_mean_deg':statistics.mean(a) if a else None,
           'angular_error_sd_deg':statistics.stdev(a) if len(a)>1 else None,
           'angular_error_rmse_deg':math.sqrt(sum(x*x for x in a)/len(a)) if a else None,
           'angular_error_max_deg':max(a) if a else None,
           'center_error_mean_px':statistics.mean(px) if px else None,
           'status_counts':{status:sum(r['status']==status for r in rr) for status in sorted({r['status'] for r in rr})}}
        summary.append(q)
    save_json(out/'summary.json',summary)
    fields=[k for k in summary[0] if k!='status_counts']
    with (out/'summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows({k:r[k] for k in fields} for r in summary)
    def fmt(x):return '--' if x is None else '%.5f'%x
    tex=[r'\begin{table}[t]',r'\centering',r'\caption{Single-command pointing error with five valid directional measurements per zoom level.}',
         r'\label{tab:pointing_error}',r'\begin{tabular}{cccccc}',r'\hline',
         r'Zoom & Valid/planned & Attempts & Mean ($^\circ$) & RMSE ($^\circ$) & Max ($^\circ$) \\',r'\hline']
    for r in summary:
        tex.append('%g & %d/%d & %d & %s & %s & %s '%(r['zoom_requested'],r['complete_trials'],r['planned_directions'],r['actual_attempts'],
             fmt(r['angular_error_mean_deg']),fmt(r['angular_error_rmse_deg']),fmt(r['angular_error_max_deg']))+r'\\')
    tex += [r'\hline',r'\end{tabular}',r'\end{table}']
    (out/'table_pointing_error.tex').write_text('\n'.join(tex),encoding='utf8')


def main():
    if not ZOOM_LEVELS or any(not 1<=z<=23 for z in ZOOM_LEVELS):raise ValueError('检查倍率列表')
    if len(OFFSET_PATTERNS)!=VALID_MEASUREMENTS_PER_ZOOM:
        raise ValueError('方向数必须等于每倍率有效测量目标数')
    m=load_original();out=OUTPUT_ROOT/time.strftime('%Y%m%d_%H%M%S');(out/'images').mkdir(parents=True,exist_ok=False)
    detector=m.cv2.aruco.ArucoDetector(m.get_aruco_dict(ARUCO_DICT),m.make_aruco_params())
    home=read_pose(m);rng=random.Random(SEED);rows=[];plan=[];setup_events=[];attempt_serial=0
    for z in ZOOM_LEVELS:
        patterns=list(OFFSET_PATTERNS);rng.shuffle(patterns)
        for pattern in patterns:plan.append({'trial_id':len(plan)+1,'zoom_requested':z,'pattern':pattern})
    save_json(out/'plan.json',plan)
    save_json(out/'config.json',{'zoom_levels':ZOOM_LEVELS,'offset_patterns':OFFSET_PATTERNS,'seed':SEED,
        'valid_measurements_per_zoom':VALID_MEASUREMENTS_PER_ZOOM,'max_attempts_per_direction':None,
        'retry_pause_seconds':RETRY_PAUSE_SECONDS,'stop_rule':'advance only after each direction has one complete measurement',
        'selection_rule':'first complete measurement per direction, regardless of angular error; retain all failed attempts',
        'sdk_image_dir':SDK_IMAGE_DIR,'aruco_dict':ARUCO_DICT,'aruco_id':ARUCO_ID,
        'reverse_pan':REVERSE_PAN,'reverse_tilt':REVERSE_TILT,'pan_offset_deg':PAN_OFFSET_DEG,'tilt_offset_deg':TILT_OFFSET_DEG,
        'tilt_limits':[TILT_MIN_DEG,TILT_MAX_DEG],'prep_center_radius_normalized':PREP_CENTER_RADIUS_NORMALIZED,'prep_max_iters':PREP_MAX_ITERS,
        'prep_capture_attempts':PREP_CAPTURE_ATTEMPTS,'move_timeout_s':MOVE_TIMEOUT_SECONDS,
        'pt_readback_tolerance_deg':PT_READBACK_TOLERANCE_DEG,'zoom_readback_tolerance':ZOOM_READBACK_TOLERANCE,
        'stable_hold_s':STABLE_HOLD_SECONDS,'settle_extra_s':SETTLE_EXTRA_SECONDS,'border_margin_px':BORDER_MARGIN_PX,
        'intrinsics_by_zoom':INTRINSICS_BY_ZOOM,'home':home,'python':sys.version,'opencv':m.cv2.__version__,
        'original_sha256':hashlib.sha256(ORIGINAL_SCRIPT.read_bytes()).hexdigest(),
        'preparation_policy':'coarse centering only; no formal-result error threshold or correction',
        'angle_metric':'ray angle relative to image-center ray; no distortion correction; sdk_fov if no supplied intrinsics'})
    try:
        for z in ZOOM_LEVELS:
            items=[p for p in plan if p['zoom_requested']==z]
            print('\n=== 准备 %.1fx；正式%d次单次转向 ==='%(z,len(items)),flush=True)
            setup_number=0
            while True:
                setup_number+=1
                try:
                    move(m,[home[0],home[1],1.])
                    base,_=center_for_preparation(m,detector,out,'prep_z%g_round%03d_wide'%(z,setup_number))
                    move(m,[base[0],base[1],z])
                    ref,accepted=center_for_preparation(m,detector,out,'prep_z%g_round%03d_center'%(z,setup_number))
                    if abs(ref[2]-z)>ZOOM_READBACK_TOLERANCE+1e-6:raise RuntimeError('倍率不符')
                    view=read_fov(m)
                    setup_events.append({'zoom_requested':z,'setup_number':setup_number,'status':'complete'})
                    save_json(out/'setup_attempts.json',setup_events)
                    save_json(out/('reference_z%g.json'%z),{'ptz':ref,'accepted_image':accepted['path'],
                        'alignment_error_px':error_px(accepted),'normalized_preparation_radius':prep_center_radius(accepted),'sdk_fov':view})
                    break
                except Exception as e:
                    setup_events.append({'zoom_requested':z,'setup_number':setup_number,'status':'failed','error':repr(e)})
                    save_json(out/'setup_attempts.json',setup_events);save_results(out,rows)
                    print('[倍率准备失败] %.1fx'%z,e,'；继续准备本倍率，可按Ctrl+C保存并停止。',flush=True)
                    time.sleep(RETRY_PAUSE_SECONDS)
            pending=list(items);attempt_counts={p['trial_id']:0 for p in items}
            while pending:
                # 未取得结果的方向轮流尝试，取得第一次有效测量后移出队列。
                for p in list(pending):
                    attempt_counts[p['trial_id']]+=1;attempt_serial+=1
                    attempt=attempt_counts[p['trial_id']]
                    try:
                        r=trial(m,detector,z,p['pattern'],ref,view,out,attempt_serial)
                    except KeyboardInterrupt:
                        rows.append({'trial_id':attempt_serial,'zoom_requested':z,'pattern':p['pattern'][0],
                            'direction_id':p['trial_id'],'attempt_number':attempt,'selected_for_summary':False,
                            'status':'interrupted','stage':'user_interrupt','formal_pointing_attempted':None,'error':'KeyboardInterrupt'})
                        raise
                    r.update(direction_id=p['trial_id'],attempt_number=attempt,
                             selected_for_summary=r['status']=='complete')
                    rows.append(r);save_results(out,rows)
                    print('[正式结果] 方向=%s，累计尝试=%d'%(p['pattern'][0],attempt),r['status'],
                          '角度误差=',r.get('angular_error_deg'),'deg',r.get('error',''),flush=True)
                    if r['status']=='complete':
                        pending.remove(p)
                        print('[本倍率进度] %.1fx：%d/%d有效测量'%(z,len(items)-len(pending),len(items)),flush=True)
                    else:
                        print('[继续] 本方向尚无有效测量，下一轮继续；不根据误差值重试。',flush=True)
                        time.sleep(RETRY_PAUSE_SECONDS)
            print('[倍率完成] %.1fx已取得%d次有效测量，开始下一个倍率。'%(z,len(items)),flush=True)
    finally:
        save_results(out,rows)
        if RESTORE_ORIGINAL_POSE:
            try:move(m,home)
            except Exception as e:print('恢复原姿态失败：',e,flush=True)
        print('输出目录：',out,flush=True)


if __name__=='__main__':main()
