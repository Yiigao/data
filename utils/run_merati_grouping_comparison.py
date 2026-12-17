# -*- coding: utf-8 -*-
"""Merati-style目标中心分组 vs 原几何构造。Windows/PyCharm直接运行。
仅重建论文II-B的分组组件，不复现卡尔曼预测/网络流/任务权重。
原文未明确变焦尺度，本基线使用原始建模保留的最低倍率层；质量偏差单独记录。
原算法文件不修改；本脚本不求解PTZ路径或执行相机。
"""
from pathlib import Path
import csv
import hashlib
import importlib.util
import json
import platform
import statistics
import sys
import time

# ======================= 顶部配置 =======================
ROOT = Path(__file__).resolve().parent
SOURCE_FILE = ROOT / 'run_capture_geometry_421_423_windows_ieee_v3_beam_timing_candidate_only_fast_keep_all_z.py'
OUTPUT_DIR = ROOT / 'merati_grouping_results_v2'
PREVIOUS_SCENE_DIR = ROOT / 'merati_grouping_results'  # 可设为None
TARGET_COUNTS = list(range(10, 101, 5))
OVERLAP_LEVELS = ['low', 'medium', 'high']
SCENES_PER_SETTING = 5
BASE_SEED = 20261013
VIEW_FOV = {'x':49.96, 'y':29.36}
SNAPSHOT_ZOOM = 1.0
MIN_IMAGING_RATIO = 0.01
OVERLAP_LAYER_STRIDE = 1
NODE_SEEDS = 4
EDGE_SEEDS = 6
BEAM_WIDTH = 12
BEAM_EXPAND = 8
GEOMETRY_TOLERANCE_PX = 1e-7
QUALITY_TOLERANCE = 1e-10
RECOMPUTE_RESULTS = False
# ========================================================


def save_json(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    tmp.replace(path)


def load_source():
    path=SOURCE_FILE.resolve()
    if not path.is_file():raise FileNotFoundError('检查SOURCE_FILE：'+str(path))
    sys.path.insert(0,str(path.parent))
    spec=importlib.util.spec_from_file_location('capture_geometry_source',path)
    src=importlib.util.module_from_spec(spec);sys.modules[spec.name]=src;spec.loader.exec_module(src)
    src.MIN_IMAGING_RATIO=MIN_IMAGING_RATIO;src.OVERLAP_LAYER_STRIDE=OVERLAP_LAYER_STRIDE
    src.OVERLAP_COMPONENT_SEEDS=NODE_SEEDS;src.OVERLAP_EDGE_SEEDS=EDGE_SEEDS
    src.BEAM_WIDTH=BEAM_WIDTH;src.BEAM_EXPAND=BEAM_EXPAND
    return src


def measure(fn):
    start=time.perf_counter();value=fn()
    return value,1000*(time.perf_counter()-start)


def captures_box(box,u,v,window,tau):
    """共同验证器：完整框包含 + 模型成像比例。不是按框中心落入视场就算覆盖。"""
    wz,hz=window;x1,y1,x2,y2=box
    if wz<=0 or hz<=0:return False
    contained=(x1>=u-wz/2-GEOMETRY_TOLERANCE_PX and
               x2<=u+wz/2+GEOMETRY_TOLERANCE_PX and
               y1>=v-hz/2-GEOMETRY_TOLERANCE_PX and
               y2<=v+hz/2+GEOMETRY_TOLERANCE_PX)
    return contained and (x2-x1)*(y2-y1)/(wz*hz)+QUALITY_TOLERANCE>=tau


def layer_region(target,z):
    for zz,r in target['pixel_layers'].items():
        if abs(float(zz)-float(z))<=1e-6:return r
    return None


def center_in_region(u,v,r):
    return r is not None and (r[0]-GEOMETRY_TOLERANCE_PX<=u<=r[1]+GEOMETRY_TOLERANCE_PX and
                              r[2]-GEOMETRY_TOLERANCE_PX<=v<=r[3]+GEOMETRY_TOLERANCE_PX)


def occupancy(box,window):
    x1,y1,x2,y2=box;w,h=window
    if w<=0 or h<=0:raise ValueError('非正拍摄窗口')
    return (x2-x1)*(y2-y1)/(w*h)


def merati_target_centered_grouping(src,targets):
    """保持目标中心候选+贪心覆盖。共同输入是原始离散可行层，不增加严格质量过滤。"""
    candidates=[]
    for anchor in sorted(targets,key=lambda t:t['name']):
        x1,y1,x2,y2=anchor['box'];u=(x1+x2)/2;v=(y1+y2)/2
        zstar=float(min(anchor['pixel_layers']))
        window=src.get_zoom_window(zstar,VIEW_FOV)
        members=[];ratios={}
        for t in targets:
            # 与本文相同：目标必须在该原始倍率层具有可行域，且中心落在该域内。
            if center_in_region(u,v,layer_region(t,zstar)):
                if not captures_box(t['box'],u,v,window,0.):
                    raise ValueError('原始目标层与反算完整包含判定不一致：'+t['name'])
                members.append(t['name']);ratios[t['name']]=occupancy(t['box'],window)
        if anchor['name'] not in members:raise AssertionError('锚点未覆盖自身')
        candidates.append({'anchor_id':anchor['name'],'members':sorted(members),
                           'capture_center':[u,v],'zoom':zstar,
                           'view_window':[float(window[0]),float(window[1])],
                           'occupancy_by_target':ratios})
    uncovered={t['name'] for t in targets};selected=[]
    while uncovered:
        ranked=sorted(candidates,key=lambda c:(-len(set(c['members']) & uncovered),c['anchor_id']))
        best=ranked[0];gain=set(best['members']) & uncovered
        if not gain:raise AssertionError('目标中心候选未实现全覆盖')
        selected.append(dict(best,newly_covered=sorted(gain)));uncovered-=gain
    return {'candidates':candidates,'selected':selected}


def validate_proposed(src,selected,targets):
    """验证所有保留层的完整包含/原域归属；记录质量，不按质量裁剪原域。"""
    lookup={t['name']:t for t in targets};out=[];covered=set()
    for c in selected:
        layers=[]
        for z,r in sorted(c['pixel_layers'].items()):
            lx,ux,ly,uy=r
            if lx>ux or ly>uy:raise ValueError('原组区域为空：'+c['name'])
            u=(lx+ux)/2;v=(ly+uy)/2;window=src.get_zoom_window(float(z),VIEW_FOV)
            ratios={}
            for n in c['members']:
                if not center_in_region(u,v,layer_region(lookup[n],z)):
                    raise ValueError('原组区域中心不在成员原始可行域：'+c['name']+' / '+n)
                if not captures_box(lookup[n]['box'],u,v,window,0.):
                    raise ValueError('原组选定层不能完整包含成员框：'+c['name']+' / '+n)
                ratios[n]=occupancy(lookup[n]['box'],window)
            layers.append({'zoom':float(z),'region':list(r),'occupancy_by_target':ratios,
                           'all_targets_quality_met':all(x+QUALITY_TOLERANCE>=MIN_IMAGING_RATIO for x in ratios.values())})
        if not layers:raise ValueError('原选定组没有可行层：'+c['name'])
        out.append({'name':c['name'],'members':c['members'],'validated_layers':layers,'original_candidate':c})
        covered.update(c['members'])
    if covered!=set(lookup):raise AssertionError('原选定集合未覆盖所有输入目标')
    return out


def quality_diagnostics(proposed,merati):
    """本文按所有保留层记录区间；Merati记录固定状态。不是最终抓拍质量的直接比较。"""
    q={};minima=[];maxima=[];single=[];all_layers=0;good_layers=0
    for c in proposed:
        for n in c['members']:
            vals=[l['occupancy_by_target'][n] for l in c['validated_layers']]
            minima.append(min(vals));maxima.append(max(vals))
        all_layers+=len(c['validated_layers'])
        good_layers+=sum(l['all_targets_quality_met'] for l in c['validated_layers'])
    for c in merati:
        single.extend(c['occupancy_by_target'][n] for n in c['members'])
    q['proposed_retained_layer_member_min_occupancy']=min(minima)
    q['proposed_groups_without_strict_quality_layer']=sum(not any(l['all_targets_quality_met'] for l in c['validated_layers']) for c in proposed)
    q['proposed_retained_layer_count']=all_layers
    q['proposed_strict_quality_layer_count']=good_layers
    q['merati_selected_member_min_occupancy']=min(single)
    q['merati_selected_member_quality_met_fraction']=sum(v+QUALITY_TOLERANCE>=MIN_IMAGING_RATIO for v in single)/len(single)
    q['merati_selected_member_max_relative_shortfall']=max(max(0.,1-v/MIN_IMAGING_RATIO) for v in single)
    return q


def compare_scene(src,scene):
    targets,model_ms=measure(lambda:src.build_target_models_quick(scene['detections'],VIEW_FOV,snapshot_zoom=SNAPSHOT_ZOOM))
    if len(targets)!=scene['target_count']:raise ValueError('目标数变化，不能默默排除不可行目标')
    overlaps,prop_gen_ms=measure(lambda:src.generate_adaptive_overlap_models(targets))
    organized,prop_cover_ms=measure(lambda:src.select_min_cover_groups({'targets':targets,'overlaps':overlaps}))
    merati,merati_ms=measure(lambda:merati_target_centered_grouping(src,targets))
    validated,validation_ms=measure(lambda:validate_proposed(src,organized['solution'],targets))
    covered={n for c in merati['selected'] for n in c['members']}
    if covered!={t['name'] for t in targets}:raise AssertionError('Merati基线未覆盖所有目标')
    qp=len(organized['solution']);qm=len(merati['selected'])
    metrics={'modeling_ms':model_ms,'proposed_candidate_ms':prop_gen_ms,
             'proposed_cover_ms':prop_cover_ms,'proposed_grouping_ms':prop_gen_ms+prop_cover_ms,
             'merati_grouping_ms':merati_ms,'proposed_postvalidation_ms':validation_ms,
             'proposed_viewpoint_count':qp,'merati_viewpoint_count':qm,
             'merati_minus_proposed_views':qm-qp,'proposed_fewer_views':int(qp<qm),
             'equal_views':int(qp==qm),'merati_fewer_views':int(qm<qp),
             'proposed_coverage':1.,'merati_coverage':1.,
             'proposed_full_containment_valid':1.,'merati_full_containment_valid':1.}
    metrics.update(quality_diagnostics(validated,merati['selected']))
    return {'status':'complete','target_models':targets,'proposed_selected':validated,
            'merati_candidates':merati['candidates'],'merati_selected':merati['selected'],'metrics':metrics}


def write_tables(results):
    rows=[]
    for r in results:
        row={k:r[k] for k in ('scene_id','target_count','overlap_level','seed','status')}
        row.update(r.get('metrics',{}));row['error']=r.get('error','');rows.append(row)
    if not rows:return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (OUTPUT_DIR/'scene_metrics.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fields);w.writeheader();w.writerows(rows)
    summary=[]
    for n in TARGET_COUNTS:
        for level in OVERLAP_LEVELS:
            allrows=[r for r in rows if r['target_count']==n and r['overlap_level']==level]
            completed=[r for r in allrows if r['status']=='complete']
            s={'target_count':n,'overlap_level':level,'planned_scene_count':SCENES_PER_SETTING,
               'scene_count':len(allrows),'complete_scene_count':len(completed),
               'failed_scene_count':len(allrows)-len(completed)}
            keys=sorted(set(k for r in completed for k,v in r.items() if isinstance(v,(int,float)))
                         -{'target_count','seed'})
            for k in keys:
                vals=[r[k] for r in completed]
                s[k+'_mean']=statistics.mean(vals);s[k+'_sd']=statistics.stdev(vals) if len(vals)>1 else None
                s[k+'_n']=len(vals)
            summary.append(s)
    save_json(OUTPUT_DIR/'summary.json',summary)
    fields=list(dict.fromkeys(k for r in summary for k in r))
    with (OUTPUT_DIR/'summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fields);w.writeheader();w.writerows(summary)


def main():
    src=load_source();src.init_zoom_window_lut(VIEW_FOV);OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    config={'source_sha256':hashlib.sha256(SOURCE_FILE.read_bytes()).hexdigest(),
            'translate_z_sha256':hashlib.sha256(Path(src.translate_z.__file__).read_bytes()).hexdigest(),
            'fov':VIEW_FOV,'snapshot_zoom':SNAPSHOT_ZOOM,'tau':MIN_IMAGING_RATIO,
            'canvas':[src.CANVAS_W,src.CANVAS_H],
            'zoom':[src.CAMERA_Z_MIN,src.CAMERA_Z_MAX,src.CAMERA_Z_STEP],
            'layer_stride':OVERLAP_LAYER_STRIDE,'node_seeds':NODE_SEEDS,'edge_seeds':EDGE_SEEDS,
            'beam_width':BEAM_WIDTH,'beam_expand':BEAM_EXPAND,'base_seed':BASE_SEED,
            'geometry_tolerance_px':GEOMETRY_TOLERANCE_PX,'quality_tolerance':QUALITY_TOLERANCE,
            'protocol_version':2,
            'baseline':'one target-centered candidate at minimum original retained layer; membership uses original target layer and containment',
            'quality_policy':'diagnostic only, no strict-quality filtering; original retained layers unchanged',
            'greedy_tie_rule':'anchor_id ascending'}
    path=OUTPUT_DIR/'config.json'
    if path.exists() and json.loads(path.read_text(encoding='utf-8'))!=config:
        raise RuntimeError('配置变化，请使用新输出目录')
    save_json(path,config)
    reuse=False
    if PREVIOUS_SCENE_DIR is not None and (PREVIOUS_SCENE_DIR/'config.json').exists():
        old=json.loads((PREVIOUS_SCENE_DIR/'config.json').read_text(encoding='utf-8'))
        keys=('source_sha256','translate_z_sha256','fov','snapshot_zoom','tau','canvas','zoom','base_seed')
        mismatch=[k for k in keys if old.get(k)!=config.get(k)]
        if mismatch:raise ValueError('旧场景配置不匹配：'+','.join(mismatch)+'；核对后再使用，或将PREVIOUS_SCENE_DIR设为None')
        reuse=True
    save_json(OUTPUT_DIR/'environment.json',{'python':sys.version,'platform':platform.platform(),
              'numpy':src.np.__version__,'pandas':src.pd.__version__})
    results=[]
    for n in TARGET_COUNTS:
        for level in OVERLAP_LEVELS:
            for i in range(SCENES_PER_SETTING):
                seed=BASE_SEED+n*100000+OVERLAP_LEVELS.index(level)*10000+i
                sid=f'N{n}_{level}_{i:03d}';sp=OUTPUT_DIR/'scenes'/(sid+'.json');rp=OUTPUT_DIR/'details'/(sid+'.json')
                if not sp.exists() and reuse:
                    old=PREVIOUS_SCENE_DIR/'scenes'/(sid+'.json')
                    if old.exists():save_json(sp,json.loads(old.read_text(encoding='utf-8')))
                if sp.exists():scene=json.loads(sp.read_text(encoding='utf-8'))
                else:
                    print('生成场景:',sid,flush=True)
                    scene={'scene_id':sid,'target_count':n,'overlap_level':level,'seed':seed,
                           'detections':src.generate_virtual_detections(n,level,seed,VIEW_FOV,SNAPSHOT_ZOOM)}
                    save_json(sp,scene)
                if rp.exists() and not RECOMPUTE_RESULTS:r=json.loads(rp.read_text(encoding='utf-8'))
                else:
                    try:r=compare_scene(src,scene)
                    except (AssertionError,ValueError) as e:r={'status':'failed','error':str(e)}
                    r.update({k:scene[k] for k in ('scene_id','target_count','overlap_level','seed')});save_json(rp,r)
                results.append(r);write_tables(results);m=r.get('metrics',{})
                print(sid,r['status'],'本文/Merati视点数=',m.get('proposed_viewpoint_count'),
                      m.get('merati_viewpoint_count'),r.get('error',''),flush=True)
    print('完成，结果目录:',OUTPUT_DIR)


if __name__=='__main__':main()
