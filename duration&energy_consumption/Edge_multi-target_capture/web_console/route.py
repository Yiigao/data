"""处理规划器返回的PTZ环路，保留节点顺序和行进方向。"""
import math
from web_console.planner import quantize_start_ptz

def same_ptz(a,b,tolerance=1e-6):
    # 浮点JSON往返可能产生微小误差；P/T按360度周期比较，Z直接比较。
    return (abs((a[0]-b[0]+180)%360-180)<=tolerance
            and abs(a[1]-b[1])<=tolerance
            and abs(a[2]-b[2])<=tolerance)

def capture_path_from_cycle(coords,start):
    """找到起点，返回从其下一节点开始的一圈抓拍节点，不包含起点。

    例如 [B, 起点, C, A] -> [C, A, B]。调用方最后负责回到起点。
    接受 [起点, A, B, 起点] 这种显式闭合路径。缺失/重复起点报错，
    避免误用“距起点最近的节点”改变规划结果。
    """
    # 与请求中固定起点使用同样的0.1精度；抓拍节点仍在识别起点后才量化。
    start=quantize_start_ptz(start)
    points=[[float(v) for v in p] for p in coords]
    if any(len(p)!=3 or not all(math.isfinite(v) for v in p) for p in points):
        raise ValueError('规划器返回非法PTZ')
    if not points: raise ValueError('规划器返回空路径')
    # 先移除首尾闭合的重复节点，否则会误判为多个起点。
    if len(points)>1 and same_ptz(points[0],points[-1]): points.pop()
    indices=[i for i,p in enumerate(points) if same_ptz(p,start)]
    if len(indices)!=1:
        raise ValueError('规划路径必须包含且仅包含一个起点（允许首尾闭合重复）')
    i=indices[0]
    path=points[i+1:]+points[:i]
    if not path: raise ValueError('接口环路切开后没有抓拍点')
    return path
