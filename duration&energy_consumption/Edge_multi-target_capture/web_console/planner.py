"""完整PTZ规划接口：与ptz_review_experiments_formal.py的请求格式一致。"""
import math
import os
import requests

def quantize_start_ptz(point):
    """相机执行精度为0.1；Pan先归一化，舍入后再次取模。"""
    if len(point)!=3 or not all(math.isfinite(float(v)) for v in point):
        raise ValueError('非法起点PTZ')
    p,t,z=map(float,point)
    return [round(p%360,1)%360,round(t,1),round(z,1)]

def build_start_target(point):
    # 固定起点必须有单点截面；空截面不能表达实验接口中的固定可行点。
    p,t,z=quantize_start_ptz(point)
    return {'centroid':[p,t,z], 'cross_sections':[[z,[[p,t]]]],
            'name':'__route_start__', 'members':[]}

def build_planner_payload(targets,start):
    # 起点仅放一次且置于targets首位；其余可行体保留原截面、名称和成员信息。
    regions=[dict(t) for t in targets if t.get('name')!='__route_start__']
    if any(not t.get('cross_sections') for t in regions):
        raise ValueError('抓拍目标的cross_sections不能为空')
    return {'targets':[build_start_target(start),*regions]}

def planner_url():
    url=os.getenv('PTZ_PLANNER_URL','http://127.0.0.1:8888/api/gsoa/ptz').rstrip('/')
    # 兼容先前部署留下的旧环境变量，统一指向完整PTZ方法。
    if url.endswith('/api/gsoa'): url+='/ptz'
    return url

def request_planner(targets,start):
    payload=build_planner_payload(targets,start)
    response=requests.post(planner_url(),json=payload,
                           headers={'Content-Type':'application/json'},timeout=(5,120))
    response.raise_for_status()
    # 与实验脚本一致，兼容UTF-8 BOM；返回须为含非空coords列表的对象。
    import json
    raw=json.loads(response.content.decode('utf-8-sig'))
    if not isinstance(raw,dict) or not isinstance(raw.get('coords'),list) or not raw['coords']:
        raise ValueError('规划接口必须返回含非空coords列表的JSON对象')
    return raw,payload
