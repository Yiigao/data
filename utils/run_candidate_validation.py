# -*- coding: utf-8 -*-
"""小规模候选完整性与集合覆盖试验。Windows/PyCharm 直接运行，无命令行参数。
依赖原始实验脚本及其 utils/translate_z.py；原算法不作修改。
"""
from pathlib import Path
import csv
import hashlib
import importlib.util
import json
import platform
import multiprocessing as mp
import os
import traceback
import statistics
import sys
import time
from functools import lru_cache

# ===================== 只修改这里 =====================
ROOT = Path(__file__).resolve().parent
SOURCE_FILE = ROOT / 'run_capture_geometry_421_423_windows_ieee_v3_beam_timing_candidate_only_fast_keep_all_z.py'
OUTPUT_DIR = ROOT / 'candidate_validation_results_v2'
# 可填旧结果目录；先核对其config.json，再复用其中完整结果和场景。
PREVIOUS_OUTPUT_DIR = ROOT / 'candidate_validation_results'
TARGET_COUNTS = [5, 10, 15, 20, 25, 30, 35, 40]
OVERLAP_LEVELS = ['low', 'medium', 'high']
SCENES_PER_SETTING = 5       # 每个规模/重叠条件5个独立随机场景
BASE_SEED = 20261013
VIEW_FOV = {'x': 49.96, 'y': 29.36}  # 按论文相机配置；正式运行前核对
SNAPSHOT_ZOOM = 1.0
MIN_IMAGING_RATIO = 0.01
OVERLAP_LAYER_STRIDE = 1
NODE_SEEDS = 4
EDGE_SEEDS = 6
BEAM_WIDTH = 12
BEAM_EXPAND = 8
ENUMERATION_TIME_LIMIT_S = 120.0  # 超时只标为失败，不冒充精确结果
EXACT_COVER_TIME_LIMIT_S = 120.0
RECOMPUTE_EXISTING_RESULTS = False
RETRY_INCOMPLETE_RESULTS = False
MAX_ENUMERATED_GROUPS = 500000  # 内存保护；达到上限标记resource_limit，不作为完整参考
WORKER_STARTUP_LIMIT_S = 60.0
PROPOSED_STAGE_LIMIT_S = 120.0
SCHEMA_VERSION = 2
# =====================================================


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2,
                                   allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def load_source(source_file=None):
    path = Path(source_file or SOURCE_FILE).resolve()
    if not path.is_file():
        raise FileNotFoundError('请在顶部 SOURCE_FILE 指定原始实验脚本路径：' + str(path))
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location('original_capture_geometry', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.MIN_IMAGING_RATIO = MIN_IMAGING_RATIO
    module.OVERLAP_LAYER_STRIDE = OVERLAP_LAYER_STRIDE
    module.OVERLAP_COMPONENT_SEEDS = NODE_SEEDS
    module.OVERLAP_EDGE_SEEDS = EDGE_SEEDS
    module.BEAM_WIDTH = BEAM_WIDTH
    module.BEAM_EXPAND = BEAM_EXPAND
    return module


def exhaustive_groups(src, targets, timeout_s, max_groups=None):
    """所有|G|>=2成员集；直接求同一层所有成员公共交集。
    使用原代码的非空交集判据（包括零面积边界交集），不使用图连通性。
    """
    start = time.perf_counter()
    result = []
    targets = sorted(targets, key=lambda t: t['name'])
    def extend(members, layers, next_index):
        if time.perf_counter() - start > timeout_s:
            raise TimeoutError('穷举候选超时，未获得完整参考候选池')
        if len(members) >= 2:
            if max_groups is not None and len(result) >= max_groups:
                raise MemoryError('候选数量达到安全上限：' + str(max_groups))
            result.append(src.make_overlap_record_from_members(tuple(members), layers))
        for j in range(next_index, len(targets)):
            t = targets[j]
            intersections = {}
            for z, region in layers.items():
                other = t['pixel_layers'].get(z)
                if other is not None:
                    inter = src.intersect_two_regions(region, other)
                    if inter is not None:
                        intersections[z] = inter
            if intersections:
                extend(members + [t['name']], intersections, j + 1)
    for i, t in enumerate(targets):
        extend([t['name']], dict(t['pixel_layers']), i + 1)
    return result


def exact_cover(candidates, masks, full_mask, timeout_s):
    """记忆化动态规划；只返回完成搜索后的最优基数解。"""
    start = time.perf_counter()
    coverers = {}
    for b in range(full_mask.bit_length()):
        bit = 1 << b
        if bit & full_mask:
            coverers[bit] = tuple(i for i, m in enumerate(masks) if m & bit)
    if any(not indices for indices in coverers.values()):
        raise ValueError('候选池无法覆盖所有输入目标')
    @lru_cache(None)
    def solve(remaining):
        if time.perf_counter() - start > timeout_s:
            raise TimeoutError('精确集合覆盖超时，不能将当前结果标为最优')
        if remaining == 0:
            return ()
        bit = min((b for b in coverers if b & remaining),
                  key=lambda b: (len(coverers[b]), b))
        choices = sorted(coverers[bit], key=lambda i: (
            -bin(masks[i] & remaining).count('1'), -len(candidates[i]['members']),
            candidates[i].get('best_z', 23.0), candidates[i]['name']))
        best = None
        for i in choices:
            trial = (i,) + solve(remaining & ~masks[i])
            if best is None or len(trial) < len(best):
                best = trial
                if len(best) == 1:
                    break
        return best
    selected = list(solve(full_mask))
    return selected, solve.cache_info().currsize


def candidate_validity(src, candidates, targets):
    by_name = {t['name']: t for t in targets}
    invalid = []
    for c in candidates:
        if not c.get('pixel_layers'):
            invalid.append(c['name'])
            continue
        for z, stored in c['pixel_layers'].items():
            regions = [by_name[n]['pixel_layers'].get(z) for n in c['members']]
            if any(r is None for r in regions):
                invalid.append(c['name']); break
            inter = src.region_intersection(regions)
            if inter is None or any(abs(a-b) > 1e-7 for a,b in zip(inter, stored)):
                invalid.append(c['name']); break
    return sorted(set(invalid))


def selection_payload(candidates, indices, masks, full_mask):
    covered = 0
    for i in indices:
        covered |= masks[i]
    if covered != full_mask:
        raise AssertionError('选定集合未覆盖所有输入目标')
    return {'viewpoint_count': len(indices), 'coverage_rate': 1.0,
            'selected_candidates': [candidates[i] for i in indices]}


def timed(fn):
    start = time.perf_counter()
    result = fn()
    return result, 1000 * (time.perf_counter() - start)


def _execute_job(src, task, data, progress_path=None):
    def phase(name):
        if progress_path:
            write_json(Path(progress_path), {'phase':name,'updated_unix':time.time()})
    if task == 'proposed':
        phase('proposed_candidate_generation')
        candidates, candidate_ms = timed(lambda: src.generate_adaptive_overlap_models(data['targets']))
        invalid = candidate_validity(src,candidates,data['targets'])
        if invalid:
            raise AssertionError('发现无效候选：'+str(invalid))
        phase('proposed_set_cover_organization')
        selected, cover_ms = timed(lambda: src.select_min_cover_groups(
            {'targets':data['targets'],'overlaps':candidates}))
        names = {t['name'] for t in data['targets']}
        covered = {name for c in selected['solution'] for name in c['members']}
        if covered != names:
            raise AssertionError('本文选定集合未覆盖全部输入目标')
        return {'candidates':candidates,'selected':selected['solution'],
                'candidate_ms':candidate_ms,'organization_ms':cover_ms,'invalid':invalid}
    if task == 'reference':
        phase('exhaustive_common_intersection_enumeration')
        groups, enum_ms = timed(lambda: exhaustive_groups(src,data['targets'],
                                  ENUMERATION_TIME_LIMIT_S,MAX_ENUMERATED_GROUPS))
        phase('strict_subset_pruning')
        maximal, prune_ms = timed(lambda: src.prune_subset_candidates(groups))
        return {'reference':maximal,'all_group_count':len(groups),
                'enumeration_ms':enum_ms,'pruning_ms':prune_ms,
                'candidate_ms':enum_ms+prune_ms}
    if task in ('exact_A','exact_B'):
        phase(task)
        answer, solve_ms = timed(lambda: exact_cover(data['candidates'],data['masks'],
                                            data['full_mask'],EXACT_COVER_TIME_LIMIT_S))
        return {'indices':answer[0],'states':answer[1],'solve_ms':solve_ms}
    raise ValueError('Unknown task '+task)


def _stage_worker(task,data,source_file,settings,result_path,progress_path,connection):
    try:
        globals().update(settings)
        src=load_source(source_file)
        connection.send({'status':'ready'})
        started=time.perf_counter()
        payload=_execute_job(src,task,data,progress_path)
        write_json(Path(result_path),{'status':'complete','payload':payload,
                    'worker_elapsed_s':time.perf_counter()-started})
    except Exception as e:
        status='timeout' if isinstance(e,TimeoutError) else 'resource_limit' if isinstance(e,MemoryError) else 'error'
        write_json(Path(result_path),{'status':status,'error':str(e),'traceback':traceback.format_exc()})
        try:
            connection.send({'status':'error','error':str(e)})
        except (BrokenPipeError,EOFError,OSError):
            pass
    finally:
        connection.close()


def run_stage(task,data,directory,limit_s):
    """Windows spawn；整个计算/输出阶段有父进程超时保护。导入耗时单列。"""
    directory.mkdir(parents=True,exist_ok=True)
    result_path=directory/(task+'.json'); progress_path=directory/(task+'_progress.json')
    result_path.unlink(missing_ok=True); progress_path.unlink(missing_ok=True)
    # Python 3.8 Path.unlink(missing_ok=True)可用。
    settings={k:globals()[k] for k in ('MIN_IMAGING_RATIO','OVERLAP_LAYER_STRIDE','NODE_SEEDS',
        'EDGE_SEEDS','BEAM_WIDTH','BEAM_EXPAND','ENUMERATION_TIME_LIMIT_S',
        'EXACT_COVER_TIME_LIMIT_S','MAX_ENUMERATED_GROUPS')}
    ctx=mp.get_context('spawn'); receiver,sender=ctx.Pipe(duplex=False)
    process=ctx.Process(target=_stage_worker,args=(task,data,str(SOURCE_FILE.resolve()),settings,
                                    str(result_path),str(progress_path),sender))
    startup=time.perf_counter(); process.start(); sender.close()
    ready=False
    while time.perf_counter()-startup < WORKER_STARTUP_LIMIT_S:
        if receiver.poll(0.1):
            try:
                message=receiver.recv(); ready=message.get('status')=='ready'
            except EOFError:
                pass
            break
        if not process.is_alive():
            break
    startup_s=time.perf_counter()-startup
    if ready:
        print('  开始阶段:',task,'预算(s)=',limit_s,flush=True)
        started=time.perf_counter(); process.join(limit_s)
        elapsed=time.perf_counter()-started
    else:
        elapsed=0.0
    terminated=process.is_alive()
    if terminated:
        process.terminate(); process.join(5)
        if process.is_alive():
            process.kill(); process.join(5)
    receiver.close()
    last_phase=json.loads(progress_path.read_text(encoding='utf-8')).get('phase') if progress_path.exists() else None
    if terminated or not ready:
        status='timeout' if ready else 'startup_error'
        return {'status':status,'limit_s':limit_s,'stage_wall_s':elapsed,
                'startup_s':startup_s,'last_phase':last_phase,
                'error':'阶段预算耗尽' if ready else '工作进程未正常初始化'}
    if not result_path.exists():
        return {'status':'error','startup_s':startup_s,'last_phase':last_phase,
                'error':'工作进程未输出结果，exitcode='+str(process.exitcode)}
    answer=json.loads(result_path.read_text(encoding='utf-8'))
    answer.update({'startup_s':startup_s,'stage_wall_s':elapsed,'last_phase':last_phase})
    return answer


def restore_layers(candidates):
    for c in candidates:
        c['pixel_layers']={float(z):tuple(r) for z,r in c['pixel_layers'].items()}
    return candidates


def add_scene_flags(result):
    m=result.get('metrics',{})
    if 'missed_maximal_group_count' in m:
        m['candidate_omission_scene']=int(m['missed_maximal_group_count']>0)
    if m.get('candidate_loss_views') is not None:
        m['candidate_loss_scene']=int(m['candidate_loss_views']>0)
    if m.get('cover_solver_loss_views') is not None:
        m['cover_solver_loss_scene']=int(m['cover_solver_loss_views']>0)
    if m.get('total_loss_views') is not None:
        m['total_loss_scene']=int(m['total_loss_views']>0)
    return result


def run_scene(src,scene,stage_dir,stage_runner=run_stage):
    targets,modeling_ms=timed(lambda:src.build_target_models_quick(scene['detections'],VIEW_FOV,
                                                                snapshot_zoom=SNAPSHOT_ZOOM))
    if len(targets)!=scene['target_count']:
        raise ValueError('单目标建模数量与输入目标数不一致，未默默排除目标')
    result={'status':'partial','schema_version':SCHEMA_VERSION,
            'timing_protocol':'stage_compute_time_excludes_worker_startup',
            'target_models':targets,'stages':{},'metrics':{'modeling_ms':modeling_ms}}
    m=result['metrics']; directory=Path(stage_dir)
    def checkpoint():
        add_scene_flags(result); write_json(directory/'checkpoint.json',result)
    def job(task,data,limit):
        outcome=stage_runner(task,data,directory,limit)
        result['stages'][task]={k:v for k,v in outcome.items() if k!='payload'}
        return outcome
    checkpoint()
    proposed=job('proposed',{'targets':targets},PROPOSED_STAGE_LIMIT_S)
    if proposed['status']!='complete':
        result['status']='proposed_failed';checkpoint();return result
    p=proposed['payload']; candidates=restore_layers(p['candidates'])
    result['proposed_candidates']=candidates
    result['C']={'viewpoint_count':len(p['selected']),'coverage_rate':1.,
                 'selected_candidates':restore_layers(p['selected'])}
    m.update({'Q_C':len(p['selected']),'coverage_C':1.,'invalid_group_count':len(p['invalid']),
              'proposed_group_count':len(candidates),'proposed_candidate_ms':p['candidate_ms'],
              'C_original_organization_ms':p['organization_ms']})
    checkpoint()
    data_B,build_B_ms=timed(lambda:src.build_bitmask_cover_problem({'targets':targets,'overlaps':candidates}))
    _,_,cand_B,masks_B,full_B=data_B; m['B_cover_build_ms']=build_B_ms
    b=job('exact_B',{'candidates':cand_B,'masks':masks_B,'full_mask':full_B},EXACT_COVER_TIME_LIMIT_S)
    if b['status']=='complete':
        result['B']=selection_payload(cand_B,b['payload']['indices'],masks_B,full_B)
        m.update({'Q_B':result['B']['viewpoint_count'],'coverage_B':1.,
                  'B_exact_cover_ms':b['payload']['solve_ms'],'B_DP_states':b['payload']['states']})
        m['cover_solver_loss_views']=m['Q_C']-m['Q_B']
        if m['cover_solver_loss_views']<0: raise AssertionError('Q_C<Q_B')
    checkpoint()
    reference=job('reference',{'targets':targets},ENUMERATION_TIME_LIMIT_S)
    if reference['status']!='complete':
        result['status']='reference_incomplete';checkpoint();return result
    r=reference['payload']; maximal=restore_layers(r['reference'])
    refkeys={tuple(sorted(c['members'])) for c in maximal}
    propkeys={tuple(sorted(c['members'])) for c in candidates}
    missed=sorted(refkeys-propkeys)
    result['reference_maximal_groups']=maximal;result['missed_maximal_groups']=missed
    m.update({'reference_maximal_group_count':len(refkeys),
              'recovered_maximal_group_count':len(refkeys & propkeys),
              'missed_maximal_group_count':len(missed),
              'maximal_group_recovery_rate':len(refkeys & propkeys)/len(refkeys) if refkeys else None,
              'proposed_nonmaximal_group_count':len(propkeys-refkeys),
              'exhaustive_all_group_count':r['all_group_count'],
              'exhaustive_enumeration_ms':r['enumeration_ms'],
              'reference_pruning_ms':r['pruning_ms'],'exhaustive_candidate_ms':r['candidate_ms']})
    checkpoint()
    data_A,build_A_ms=timed(lambda:src.build_bitmask_cover_problem({'targets':targets,'overlaps':maximal}))
    _,_,cand_A,masks_A,full_A=data_A;m['A_cover_build_ms']=build_A_ms
    a=job('exact_A',{'candidates':cand_A,'masks':masks_A,'full_mask':full_A},EXACT_COVER_TIME_LIMIT_S)
    if a['status']=='complete':
        result['A']=selection_payload(cand_A,a['payload']['indices'],masks_A,full_A)
        m.update({'Q_A':result['A']['viewpoint_count'],'coverage_A':1.,
                  'A_exact_cover_ms':a['payload']['solve_ms'],'A_DP_states':a['payload']['states']})
        m['total_loss_views']=m['Q_C']-m['Q_A']
        if 'Q_B' in m:m['candidate_loss_views']=m['Q_B']-m['Q_A']
        if m['total_loss_views']<0 or m.get('candidate_loss_views',0)<0:
            raise AssertionError('精确参考和本文视点数关系异常')
    result['status']='complete' if a['status']=='complete' and b['status']=='complete' else 'exact_cover_incomplete'
    checkpoint();return result


def check_previous_config(config):
    if PREVIOUS_OUTPUT_DIR is None:return False
    old_path=PREVIOUS_OUTPUT_DIR/'config.json'
    if not old_path.exists():return False
    old=json.loads(old_path.read_text(encoding='utf-8'))
    keys=('source_sha256','translate_z_sha256','fov','snapshot_zoom','tau','canvas','zoom',
          'layer_stride','node_seeds','edge_seeds','beam_width','beam_expand','base_seed','reference_rule')
    mismatch=[k for k in keys if old.get(k)!=config.get(k)]
    if mismatch:
        raise RuntimeError('旧目录配置不匹配，不能复用：'+','.join(mismatch)+
                           '。请核对设置，或将PREVIOUS_OUTPUT_DIR设为None。')
    print('旧目录配置匹配，复用场景和已完成结果；旧计时协议单独标记。',flush=True)
    return True


def write_tables(results):
    rows=[]
    for r in results:
        add_scene_flags(r)
        row={k:r[k] for k in ('scene_id','target_count','overlap_level','seed','status')}
        row['timing_protocol']=r.get('timing_protocol','v1_single_process')
        row['reused_from_previous']=r.get('reused_from_previous',False)
        row.update(r.get('metrics',{}));row['error']=r.get('error','')
        for task,info in r.get('stages',{}).items():
            row[task+'_status']=info.get('status');row[task+'_last_phase']=info.get('last_phase')
            row[task+'_stage_wall_s']=info.get('stage_wall_s')
            row[task+'_startup_s']=info.get('startup_s')
        rows.append(row)
    if not rows:return
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with (OUTPUT_DIR/'scene_metrics.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fields);w.writeheader();w.writerows(rows)
    summary=[]
    for n in TARGET_COUNTS:
        for level in OVERLAP_LEVELS:
            subset=[r for r in rows if r['target_count']==n and r['overlap_level']==level]
            complete=[r for r in subset if r['status']=='complete']
            s={'target_count':n,'overlap_level':level,'planned_scene_count':SCENES_PER_SETTING,
               'scene_count':len(subset),'complete_scene_count':len(complete),
               'previous_result_reuse_count':sum(bool(r.get('reused_from_previous')) for r in subset),
               'incomplete_scene_count':len(subset)-len(complete),
               'unprocessed_scene_count':SCENES_PER_SETTING-len(subset),
               'reference_available_scene_count':sum('reference_maximal_group_count' in r for r in subset),
               'A_available_scene_count':sum('Q_A' in r for r in subset),
               'B_available_scene_count':sum('Q_B' in r for r in subset),
               'C_available_scene_count':sum('Q_C' in r for r in subset),
               'no_feasible_multitarget_scene_count':sum(r.get('reference_maximal_group_count')==0 for r in subset)}
            for stage in ('proposed','reference','exact_A','exact_B'):
                for status in ('timeout','resource_limit','error','startup_error'):
                    s[stage+'_'+status+'_count']=sum(r.get(stage+'_status')==status for r in subset)
            numeric=set(k for r in results if r.get('target_count')==n and r.get('overlap_level')==level
                        for k,v in r.get('metrics',{}).items() if isinstance(v,(int,float)) or v is None)
            for k in sorted(numeric):
                values=[r[k] for r in subset if isinstance(r.get(k),(int,float))]
                s[k+'_n']=len(values)
                s[k+'_mean']=statistics.mean(values) if values else None
                s[k+'_sd']=statistics.stdev(values) if len(values)>1 else None
                s[k+'_max']=max(values) if values else None
            for k in ('Q_A','Q_B','Q_C','candidate_loss_views','cover_solver_loss_views','total_loss_views'):
                values=[r[k] for r in complete if isinstance(r.get(k),(int,float))]
                s['paired_complete_'+k+'_n']=len(values)
                s['paired_complete_'+k+'_mean']=statistics.mean(values) if values else None
                s['paired_complete_'+k+'_sd']=statistics.stdev(values) if len(values)>1 else None
            for flag in ('candidate_omission_scene','candidate_loss_scene','cover_solver_loss_scene','total_loss_scene'):
                values=[r[flag] for r in subset if flag in r]
                s[flag+'_count']=sum(values)
                s[flag+'_rate']=sum(values)/len(values) if values else None
                s[flag+'_denominator']=len(values)
            summary.append(s)
    write_json(OUTPUT_DIR/'summary.json',summary)
    fields=list(dict.fromkeys(k for row in summary for k in row))
    with (OUTPUT_DIR/'summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fields);w.writeheader();w.writerows(summary)
    with (OUTPUT_DIR/'paper_table.csv').open('w',encoding='utf-8-sig',newline='') as f:
        fields=['N','overlap','reference_scenes','ABC_complete_scenes','recovery_mean','recovery_sd',
                'missed_groups_mean','invalid_groups_mean','proposed_ms_mean','reference_ms_mean',
                'Q_A_mean','Q_B_mean','Q_C_mean','candidate_gap_mean','total_gap_mean',
                'omission_scene_rate','candidate_gap_scene_rate','max_total_gap']
        w=csv.DictWriter(f,fields);w.writeheader()
        for s in summary:
            w.writerow(dict(zip(fields,[s['target_count'],s['overlap_level'],s['reference_available_scene_count'],
                s['complete_scene_count'],s.get('maximal_group_recovery_rate_mean'),s.get('maximal_group_recovery_rate_sd'),
                s.get('missed_maximal_group_count_mean'),s.get('invalid_group_count_mean'),
                s.get('proposed_candidate_ms_mean'),s.get('exhaustive_candidate_ms_mean'),
                s.get('paired_complete_Q_A_mean'),s.get('paired_complete_Q_B_mean'),s.get('paired_complete_Q_C_mean'),
                s.get('paired_complete_candidate_loss_views_mean'),s.get('paired_complete_total_loss_views_mean'),
                s.get('candidate_omission_scene_rate'),s.get('candidate_loss_scene_rate'),s.get('total_loss_views_max')])))


def main():
    src = load_source()
    src.init_zoom_window_lut(VIEW_FOV)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    config = {'schema_version':SCHEMA_VERSION,
              'max_enumerated_groups':MAX_ENUMERATED_GROUPS,
              'proposed_stage_limit_s':PROPOSED_STAGE_LIMIT_S,
              'source_sha256': hashlib.sha256(SOURCE_FILE.read_bytes()).hexdigest(),
              'translate_z_sha256': hashlib.sha256(Path(src.translate_z.__file__).read_bytes()).hexdigest(),
              'fov': VIEW_FOV, 'snapshot_zoom': SNAPSHOT_ZOOM, 'tau': MIN_IMAGING_RATIO,
              'canvas': [src.CANVAS_W,src.CANVAS_H],
              'zoom': [src.CAMERA_Z_MIN,src.CAMERA_Z_MAX,src.CAMERA_Z_STEP],
              'layer_stride':OVERLAP_LAYER_STRIDE,'node_seeds':NODE_SEEDS,
              'edge_seeds':EDGE_SEEDS,'beam_width':BEAM_WIDTH,'beam_expand':BEAM_EXPAND,
              'base_seed':BASE_SEED,'enumeration_limit_s':ENUMERATION_TIME_LIMIT_S,
              'exact_cover_limit_s':EXACT_COVER_TIME_LIMIT_S,
              'reference_rule':'nonempty common intersection; all subsets then strict-subset pruning',
              'timing_rule':'one measured execution per scene/stage; not repeated independent scenes'}
    path = OUTPUT_DIR / 'config.json'
    if path.exists() and json.loads(path.read_text(encoding='utf-8')) != config:
        raise RuntimeError('输出目录中配置不同。请更换OUTPUT_DIR，避免混合实验。')
    write_json(path, config)
    previous_ok = check_previous_config(config)
    write_json(OUTPUT_DIR / 'environment.json', {
        'python':sys.version,'platform':platform.platform(),
        'numpy':src.np.__version__,'pandas':src.pd.__version__})
    results = []
    for n in TARGET_COUNTS:
        for level in OVERLAP_LEVELS:
            for scene_index in range(SCENES_PER_SETTING):
                seed = BASE_SEED + n*100000 + OVERLAP_LEVELS.index(level)*10000 + scene_index
                scene_id = f'N{n}_{level}_{scene_index:03d}'
                scene_path = OUTPUT_DIR / 'scenes' / (scene_id+'.json')
                result_path = OUTPUT_DIR / 'details' / (scene_id+'.json')
                old_scene_path = PREVIOUS_OUTPUT_DIR / 'scenes' / (scene_id+'.json') if previous_ok else None
                if not scene_path.exists() and old_scene_path and old_scene_path.exists():
                    write_json(scene_path,json.loads(old_scene_path.read_text(encoding='utf-8')))
                if scene_path.exists():
                    scene = json.loads(scene_path.read_text(encoding='utf-8'))
                else:
                    print('生成场景:',scene_id,flush=True)
                    scene = {'scene_id':scene_id,'target_count':n,'overlap_level':level,'seed':seed,
                             'detections':src.generate_virtual_detections(n,level,seed,
                                 VIEW_FOV,snapshot_zoom=SNAPSHOT_ZOOM)}
                    write_json(scene_path,scene)
                old_result_path = PREVIOUS_OUTPUT_DIR / 'details' / (scene_id+'.json') if previous_ok else None
                if not result_path.exists() and old_result_path and old_result_path.exists() and not RECOMPUTE_EXISTING_RESULTS:
                    old = json.loads(old_result_path.read_text(encoding='utf-8'))
                    if old.get('status') == 'complete':
                        old['reused_from_previous'] = True
                        old['timing_protocol'] = 'v1_complete_result_without_stage_watchdog'
                        add_scene_flags(old)
                        write_json(result_path,old)
                cached = json.loads(result_path.read_text(encoding='utf-8')) if result_path.exists() else None
                reuse = cached is not None and not RECOMPUTE_EXISTING_RESULTS
                if reuse and RETRY_INCOMPLETE_RESULTS and cached.get('status') != 'complete':
                    reuse = False
                if reuse:
                    result = cached
                else:
                    try:
                        result = run_scene(src,scene,OUTPUT_DIR / 'stages' / scene_id)
                    except Exception as e:
                        result = {'status':'failed','error':str(e),'traceback':traceback.format_exc()}
                    result.update({k:scene[k] for k in ('scene_id','target_count','overlap_level','seed')})
                    add_scene_flags(result)
                    write_json(result_path,result)
                results.append(result)
                write_tables(results)
                m=result.get('metrics',{})
                print(scene_id,result['status'],
                      'Q_A/B/C=',[m.get('Q_A'),m.get('Q_B'),m.get('Q_C')],
                      '恢复率=',m.get('maximal_group_recovery_rate'),result.get('error',''),flush=True)
    print('结果目录:',OUTPUT_DIR)


if __name__ == '__main__':
    mp.freeze_support()
    main()
