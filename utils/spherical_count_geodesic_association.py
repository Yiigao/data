import time
import math
import numpy as np
import cv2
import multiprocessing
import os
from PIL import Image
from typing import List, Sequence, Union, Iterable, Dict
import matplotlib.pyplot as plt
from device_driver.new_device_instance import *

#不处理边界情况！
# def absoute_coordinate_test_invert(pos_now, c_x, c_y,viewing_angle_dict, fov_w=2560, fov_h=1440, X=5.13, Y=2.89,
#                                    f=5.35):  # X为传感器宽度 Y为传感器高度 f为有效焦距
#     # viewing_angle_dict = {'x': 51.2400016784668, 'y': 30.190000534057617}
#     # print(viewing_angle_dict)
#     # 起点
#     # pos_now = [62.900001525878906, 23.600000381469727, 1.0]
#     # print("pos_now:",pos_now)
#     f = (X/2)/(math.tan(np.deg2rad(viewing_angle_dict['x'] / 2)))
#     # print(f"**************当前f为{f}")
#     x0_sensor = X / 2
#     y0_sensor = Y / 2
#     center_psycial = [x0_sensor, y0_sensor]
#     r_test = {}
#     pos_object = []
#
#     center_coordinate = [c_x, c_y]
#     object_psycial = [(center_coordinate[0] * X) / fov_w, (center_coordinate[1] * Y) / fov_h]
#
#     temp = math.sqrt(((object_psycial[1] - center_psycial[1]) ** 2) + (f ** 2))
#
#     temp1 = math.sin(
#         math.atan((object_psycial[1] - center_psycial[1]) / f) + np.deg2rad(pos_now[1]))
#
#     a1 = math.asin((math.sqrt(((object_psycial[1] - center_psycial[1]) ** 2) + (f ** 2))) / (math.sqrt(
#         (object_psycial[0] - center_psycial[0]) ** 2 + (
#                 object_psycial[1] - center_psycial[1]) ** 2 + f ** 2)) * math.sin(
#         math.atan((object_psycial[1] - center_psycial[1]) / f) + np.deg2rad(pos_now[1])))
#     ac = a1 - np.deg2rad(pos_now[1])  # 与中心的垂直夹角
#     # bc为与中心的水平角
#     if object_psycial[0] - center_psycial[0] >= 0:
#         bc = math.asin(math.sin(math.atan((object_psycial[0] - center_psycial[0]) / math.sqrt(
#             (object_psycial[1] - center_psycial[1]) ** 2 + f ** 2))) / math.cos(a1))
#         bc_now = np.rad2deg(bc)
#         pos_object.append(pos_now[0] - bc_now)
#
#         # pos_object.append(pos_now[0] + bc_now)  # 改摄像头反正
#     else:
#         bc = math.asin(math.sin(math.atan((center_psycial[0] - object_psycial[0]) / math.sqrt(
#             (object_psycial[1] - center_psycial[1]) ** 2 + f ** 2))) / math.cos(a1))
#         bc_now = np.rad2deg(bc)
#
#         # pos_object.append(pos_now[0] - bc_now)  # 改摄像头反正
#         pos_object.append(pos_now[0] + bc_now)  # 改摄像头反正
#     ac_now = np.rad2deg(ac)
#
#     # if (pos_now[1] - ac_now) < -5:
#     #     pos_object.append(-5)            #摄像头反正
#     # if (pos_now[1] + ac_now) < -5.0:
#     #     pos_object.append(-5.0)
#     # else:
#
#         # pos_object.append(pos_now[1] + ac_now)  # 改摄像头反正
#     pos_object.append(pos_now[1] - ac_now)  # 改摄像头反正
#     # 保留小数点后一位
#     pos_object[0] = np.round(pos_object[0], 1)
#     pos_object[1] = np.round(pos_object[1], 1)
#     return pos_object


def absoute_coordinate_test_invert(
        pos_now, c_x, c_y, viewing_angle_dict,
        fov_w=2560, fov_h=1440, X=5.13, Y=2.89, f=5.35,
        coordinate_decimals=1
):
    # ==================================================
    # 配置区：根据实际摄像机调整
    # ==================================================

    REVERSE_PAN = False       # True：反转水平 Pan 方向
    REVERSE_TILT = False      # True：反转垂直 Tilt 方向

    PAN_OFFSET_VALUE = 0.0    # Pan 坐标补偿
    TILT_OFFSET_VALUE = 0.0   # Tilt 坐标补偿

    TILT_MIN_LIMIT = None     # None：不限制；设置为 -5：限制下限为 -5°

    # ==================================================
    # 1. 根据当前水平视场角计算有效焦距
    # ==================================================

    f = (X / 2) / math.tan(
        np.deg2rad(viewing_angle_dict['x'] / 2)
    )

    center_psycial = [X / 2, Y / 2]

    object_psycial = [
        (c_x * X) / fov_w,
        (c_y * Y) / fov_h
    ]

    dx = object_psycial[0] - center_psycial[0]
    dy = object_psycial[1] - center_psycial[1]

    # ==================================================
    # 2. 计算垂直方向角度
    # ==================================================

    a1 = math.asin(
        (
            math.sqrt(dy ** 2 + f ** 2)
            /
            math.sqrt(dx ** 2 + dy ** 2 + f ** 2)
        )
        *
        math.sin(
            math.atan(dy / f)
            + np.deg2rad(pos_now[1])
        )
    )

    ac = a1 - np.deg2rad(pos_now[1])
    ac_now = np.rad2deg(ac)

    # ==================================================
    # 3. 计算水平方向角度
    # ==================================================

    if dx >= 0:
        bc = math.asin(
            math.sin(
                math.atan(
                    dx / math.sqrt(dy ** 2 + f ** 2)
                )
            )
            / math.cos(a1)
        )
    else:
        bc = math.asin(
            math.sin(
                math.atan(
                    abs(dx) / math.sqrt(dy ** 2 + f ** 2)
                )
            )
            / math.cos(a1)
        )

    bc_now = np.rad2deg(bc)

    # ==================================================
    # 4. 根据配置计算绝对 Pan 坐标
    # ==================================================

    if dx >= 0:
        pan = (
            pos_now[0] + bc_now
            if REVERSE_PAN
            else pos_now[0] - bc_now
        )
    else:
        pan = (
            pos_now[0] - bc_now
            if REVERSE_PAN
            else pos_now[0] + bc_now
        )

    # ==================================================
    # 5. 根据配置计算绝对 Tilt 坐标
    # ==================================================

    tilt = (
        pos_now[1] + ac_now
        if REVERSE_TILT
        else pos_now[1] - ac_now
    )

    # ==================================================
    # 6. 坐标偏移补偿
    # ==================================================

    pan += PAN_OFFSET_VALUE
    tilt += TILT_OFFSET_VALUE

    # ==================================================
    # 7. 可选的 Tilt 下限约束
    # ==================================================

    if TILT_MIN_LIMIT is not None:
        tilt = max(tilt, TILT_MIN_LIMIT)

    # ==================================================
    # 8. 控制坐标默认保留一位小数；几何计算传 None，保留浮点精度。
    #    设备命令的量化步长不应用于球面检测区域的角点。
    # ==================================================

    if coordinate_decimals is not None:
        pan = np.round(pan, coordinate_decimals)
        tilt = np.round(tilt, coordinate_decimals)

    return [float(pan), float(tilt)]











# --- 基础几何工具 ---

def _order_ccw(poly):
    """极角排序保证 CCW（适用于简单/凸多边形）"""
    c = poly.mean(axis=0)
    ang = np.arctan2(poly[:,1] - c[1], poly[:,0] - c[0])
    idx = np.argsort(ang)
    return poly[idx]

def _poly_area(poly):
    """Shoelace 公式，返回正面积"""
    x = poly[:,0]; y = poly[:,1]
    return abs(0.5 * (np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))

def _is_axis_aligned_rect(poly, tol=1e-8):
    """判断是否轴对齐矩形：p/t 各只有两种唯一值"""
    up = np.unique(np.round(poly[:,0], 8))
    ut = np.unique(np.round(poly[:,1], 8))
    return (len(up)==2 and len(ut)==2)

def _rect_from_poly(poly):
    """提取轴对齐矩形 [pmin,pmax,tmin,tmax]"""
    pmin, pmax = float(np.min(poly[:,0])), float(np.max(poly[:,0]))
    tmin, tmax = float(np.min(poly[:,1])), float(np.max(poly[:,1]))
    return pmin, pmax, tmin, tmax

# Sutherland–Hodgman 多边形裁剪（clip 必须是凸多边形 & CCW）
def _suth_hodgman(subject, clip):
    def inside(pt, a, b):
        # 左侧为内： (b-a) x (pt-a) >= 0
        return (b[0]-a[0])*(pt[1]-a[1]) - (b[1]-a[1])*(pt[0]-a[0]) >= 0.0

    def intersect(s, e, a, b):
        # 线段 SE 与 AB 直线求交（参数 t，s + t*(e-s)）
        # 解 2x2： (e-s)*t + (a-b)*u = a - s
        dx1, dy1 = e[0]-s[0], e[1]-s[1]
        dx2, dy2 = a[0]-b[0], a[1]-b[1]
        dx3, dy3 = a[0]-s[0], a[1]-s[1]
        den = dx1*dy2 - dy1*dx2
        if abs(den) < 1e-12:
            # 平行/共线：取 s（退化处理）
            return s
        t = (dx3*dy2 - dy3*dx2) / den
        return np.array([s[0] + t*dx1, s[1] + t*dy1], dtype=np.float64)

    # 与球面版本保持一致：空交集也返回二维 NumPy 数组。
    output = np.asarray(subject, dtype=np.float64).reshape(-1, 2).copy()
    clip = np.asarray(clip, dtype=np.float64).reshape(-1, 2)
    if len(output) == 0 or len(clip) == 0:
        return np.empty((0, 2), dtype=np.float64)

    for i in range(len(clip)):
        a = clip[i]
        b = clip[(i+1) % len(clip)]
        input_list = output.copy()
        output = []
        if len(input_list) == 0:
            return np.empty((0, 2), dtype=np.float64)
        S = input_list[-1]
        for E in input_list:
            if inside(E, a, b):
                if not inside(S, a, b):
                    output.append(intersect(S, E, a, b))
                output.append(E)
            elif inside(S, a, b):
                output.append(intersect(S, E, a, b))
            S = E
        output = np.asarray(output, dtype=np.float64).reshape(-1, 2)
    return output

def _convex_intersection_area(poly1, poly2):
    """多边形交面积（假设两者凸；输入会先排序为 CCW）"""
    p1 = _order_ccw(poly1)
    p2 = _order_ccw(poly2)
    inter = _suth_hodgman(p1, p2)
    if inter.size == 0:
        return 0.0
    return _poly_area(inter)

# --- 主函数：连续几何去重 ---
def dedup_max_coverage_by_polygon(
        boxs,
        tau=0.6,
        same_image_policy="only_cross"  # "never" | "only_cross" | "allow"
    ):
    """
    连续几何域精确去重：
    1) 先尝试“轴对齐矩形解析交集”；
    2) 否则用 Sutherland–Hodgman 计算凸多边形交集；
    3) R = max(|A∩B|/|A|, |A∩B|/|B|) >= tau 时合并（并查集）。
    """
    rows = list(boxs)
    N = len(rows)
    if N == 0:
        return np.empty((0,), dtype=int), {}, {
            "N": 0, "C": 0,
            "tau": tau,
            "per_class_count": {}
        }

    rows_arr = np.array(rows, dtype=object)
    cls = rows_arr[:, 4].astype(int)
    img = rows_arr[:, 6].astype(object)

    # 编码 image_id 方便策略判断
    uniq_img, img_code = np.unique(img.astype(object), return_inverse=True)

    # 取 (p,t) 四点
    polys = []
    areas = np.zeros(N, dtype=np.float64)
    is_rect = np.zeros(N, dtype=bool)
    rects = [None]*N

    for i, r in enumerate(rows):
        poly = np.array([[float(r[7]),  float(r[8])],
                         [float(r[9]),  float(r[10])],
                         [float(r[11]), float(r[12])],
                         [float(r[13]), float(r[14])]], dtype=np.float64)
        poly = _order_ccw(poly)
        polys.append(poly)
        areas[i] = _poly_area(poly)
        is_rect[i] = _is_axis_aligned_rect(poly)
        if is_rect[i]:
            rects[i] = _rect_from_poly(poly)

    # 并查集
    parent = np.arange(N, dtype=np.int32)
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a_idx, b_idx):
        ra, rb = find(a_idx), find(b_idx)
        if ra != rb:
            parent[rb] = ra

    def img_ok(i, j):
        if same_image_policy == "never":
            return img_code[i] != img_code[j]
        elif same_image_policy == "only_cross":
            return img_code[i] != img_code[j]
        elif same_image_policy == "allow":
            return True
        else:
            return False

    # O(N^2) 遍历（N=几十级没压力；大规模可加桶/窗口剪枝）
    for i in range(N):
        ai = areas[i]
        if ai <= 0: continue
        for j in range(i+1, N):
            if cls[i] != cls[j]: continue
            if not img_ok(i, j): continue
            aj = areas[j]
            if aj <= 0: continue

            # 先用轴对齐矩形快路
            if is_rect[i] and is_rect[j]:
                p1min,p1max,t1min,t1max = rects[i]
                p2min,p2max,t2min,t2max = rects[j]
                pw = min(p1max,p2max) - max(p1min,p2min)
                th = min(t1max,t2max) - max(t1min,t2min)
                if pw <= 0 or th <= 0:
                    continue
                inter = pw * th
            else:
                # 通用凸多边形交
                inter = _convex_intersection_area(polys[i], polys[j])
                if inter <= 0:
                    continue

            R = max(inter / ai, inter / aj)
            if R >= float(tau):
                union(i, j)

    # 输出 labels / groups / stats
    roots = np.fromiter((find(i) for i in range(N)), dtype=np.int32, count=N)
    uniq_roots, labels = np.unique(roots, return_inverse=True)
    C = len(uniq_roots)

    groups = {}
    per_class_count = {}
    for c in np.unique(cls):
        idx_c = np.where(cls == c)[0]
        roots_c = roots[idx_c]
        uniq_c, inv_c = np.unique(roots_c, return_inverse=True)
        class_groups = {}
        for k in range(len(uniq_c)):
            members = idx_c[np.where(inv_c == k)[0]]
            class_groups[k + 1] = [rows[m] for m in members]
        groups[int(c)] = class_groups
        per_class_count[int(c)] = len(uniq_c)

    stats = {
        "N": N, "C": C,
        "tau": float(tau),
        "same_image_policy": same_image_policy,
        "per_class_count": per_class_count,
    }
    return labels.astype(np.int32), groups, stats



# 核心：用 tvtk + vtk 的 numpy_support 把 RGB numpy 映射到 VTK ImageData
# from tvtk.api import tvtk
# from vtk.util import numpy_support as nps


def plot_pt_quads_mlab(
    boxs,
    line_width=2.0,
    vertex_size=0.0,         # >0 额外把四个顶点打点
    figsize=(1200, 900),
    bg_color=(1,1,1),
    seed=32,
    thumb_h_deg=None,        # 每个缩略图在 t 方向的高度(度)。None -> 自动取整体范围 5%
    border_alpha=1.0,
    flip_y=True,             # True: 翻转Y避免上下颠倒；若颠倒就改 False
    respect_input_order=True,# True: 严格按输入顺序连线；False: 极角排序避免自交
    # --- 新增的参数 ---
    show_index=True,         # 是否在每个缩略图中心显示编号（与 debug_pairs_spherical 的下标一致）
    index_color=(0, 0, 0),   # 编号文字颜色 (RGB 0~1)
    index_z=1e-3,            # 编号文字的 Z 高度，略高于贴图，避免被遮挡
    index_scale=None         # 文字缩放；None=根据 thumb_h_deg 自适应
):
    """
    boxs 的每个元素:
      [x1,y1,x2,y2,classid,conf,image_path, p1,t1, p2,t2, p3,t3, p4,t4]

    效果：
      - 同一 image_path 的四边形边框同色；不同图随机不同色
      - 在四边形质心处贴目标裁剪小图（不显示序号）
      - 可选：在质心处叠加 0-based 编号文字（与 debug_pairs_spherical 打印的编号一致）
    """
    rng = np.random.default_rng(seed)

    def _sort_polygon_cyclic(poly):
        c = poly.mean(axis=0)
        ang = np.arctan2(poly[:,1] - c[1], poly[:,0] - c[0])
        return poly[np.argsort(ang)]

    # 解析输入，收集范围
    polys, img_ids, bboxes, img_paths, indices = [], [], [], [], []
    all_p, all_t = [], []

    for idx, r in enumerate(boxs):
        # 四点（按输入）
        poly_in = np.array([[float(r[7]),  float(r[8])],
                            [float(r[9]),  float(r[10])],
                            [float(r[11]), float(r[12])],
                            [float(r[13]), float(r[14])]], dtype=np.float64)
        # 是否排序
        poly = poly_in if respect_input_order else _sort_polygon_cyclic(poly_in)

        polys.append(poly)
        indices.append(idx)
        all_p.extend(poly[:,0]); all_t.extend(poly[:,1])

        img_ids.append(str(r[6]))
        bboxes.append(tuple(map(float, r[:4])))
        img_paths.append(str(r[6]))

    if not polys:
        print("[plot_pt_quads_mlab] 没有可画的多边形。")
        return None

    all_p = np.array(all_p); all_t = np.array(all_t)
    Pmin, Pmax = float(all_p.min()), float(all_p.max())
    Tmin, Tmax = float(all_t.min()), float(all_t.max())
    dp = max(1e-3, 0.02*max(1.0, abs(Pmax-Pmin)))
    dt = max(1e-3, 0.02*max(1.0, abs(Tmax-Tmin)))
    Pmin -= dp; Pmax += dp; Tmin -= dt; Tmax += dt

    if thumb_h_deg is None:
        thumb_h_deg = max(0.5, 0.05*max(1.0, (Tmax-Tmin)))  # 5% 屏高，至少 0.5°

    # 若未指定 index_scale，就跟随缩略图高度自适应
    if index_scale is None:
        index_scale = float(thumb_h_deg) * 0.6

    # f = mlab.figure("PT Polygons", size=figsize, bgcolor=bg_color)
    #
    # # 外框
    # z0 = 0.0
    # mlab.plot3d([Pmin, Pmax],[Tmin,Tmin],[z0,z0], tube_radius=None, line_width=1.0, color=(0,0,0))
    # mlab.plot3d([Pmax, Pmax],[Tmin,Tmax],[z0,z0], tube_radius=None, line_width=1.0, color=(0,0,0))
    # mlab.plot3d([Pmax, Pmin],[Tmax,Tmax],[z0,z0], tube_radius=None, line_width=1.0, color=(0,0,0))
    # mlab.plot3d([Pmin, Pmin],[Tmax,Tmin],[z0,z0], tube_radius=None, line_width=1.0, color=(0,0,0))

    # 同图同色
    color_of_img = {img_id: tuple(0.25 + 0.70*rng.random(3)) for img_id in sorted(set(img_ids))}
    # renderer = mlab.gcf().scene.renderer

    for poly, img_id, bbox, path, idx in zip(polys, img_ids, bboxes, img_paths, indices):
        col = color_of_img[img_id]

        # --- 顺序折线闭合绘制（p1->p2->p3->p4->p1） ---
        p_seq = np.append(poly[:,0], poly[0,0])
        t_seq = np.append(poly[:,1], poly[0,1])
        z_seq = np.zeros_like(p_seq)
        # line = mlab.plot3d(p_seq, t_seq, z_seq, tube_radius=None, line_width=line_width, color=col)
        # line.actor.property.opacity = float(border_alpha)

        # if vertex_size and vertex_size > 0:
        #     mlab.points3d(poly[:,0], poly[:,1], np.zeros(poly.shape[0]),
        #                   scale_factor=vertex_size, color=col, resolution=12)

        # 质心（也是编号显示与缩略图放置的位置）
        cp, ct = map(float, poly.mean(axis=0))

        # 读&裁剪
        x1, y1, x2, y2 = bbox
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            # 兜底色块
            _w = thumb_h_deg * 1.2
            X = np.array([[cp - _w/2, cp + _w/2],[cp - _w/2, cp + _w/2]])
            Y = np.array([[ct - thumb_h_deg/2, ct - thumb_h_deg/2],
                          [ct + thumb_h_deg/2, ct + thumb_h_deg/2]])
            # mlab.mesh(X, Y, np.zeros_like(X), color=col)

            # --- 叠加编号 ---
            # if show_index:
            #     mlab.text3d(cp, ct, index_z, str(idx), scale=index_scale, color=index_color)
            # continue

        H, W = img.shape[:2]
        x1i, y1i, x2i, y2i = map(int, [round(x1), round(y1), round(x2), round(y2)])
        x1i = int(np.clip(x1i, 0, W-1)); x2i = int(np.clip(x2i, 0, W-1))
        y1i = int(np.clip(y1i, 0, H-1)); y2i = int(np.clip(y2i, 0, H-1))
        if x2i <= x1i or y2i <= y1i:
            _w = thumb_h_deg * 1.2
            X = np.array([[cp - _w/2, cp + _w/2],[cp - _w/2, cp + _w/2]])
            Y = np.array([[ct - thumb_h_deg/2, ct - thumb_h_deg/2],
                          [ct + thumb_h_deg/2, ct + thumb_h_deg/2]])
            # mlab.mesh(X, Y, np.zeros_like(X), color=col)

            # --- 叠加编号 ---
            # if show_index:
            #     mlab.text3d(cp, ct, index_z, str(idx), scale=index_scale, color=index_color)
            # continue

        crop = img[y1i:y2i, x1i:x2i, ::-1]  # BGR -> RGB
        ch, cw = crop.shape[:2]
        aspect = cw / float(ch)
        h_deg = float(thumb_h_deg)
        w_deg = h_deg * aspect

        # ImageData：把裁剪图映射到 (p,t)
        # img_data = tvtk.ImageData(
        #     spacing=(w_deg/float(cw), h_deg/float(ch), 1.0),
        #     origin=(cp - w_deg/2.0,   ct - h_deg/2.0,   0.0),
        #     dimensions=(int(cw), int(ch), 1)
        # )
        rgb = np.flipud(crop).copy() if flip_y else crop.copy()
        # vtk_arr = nps.numpy_to_vtk(rgb.reshape(-1, 3), deep=True)
        # vtk_arr.SetName("RGB")
        # img_data.point_data.scalars = vtk_arr
        # img_data.point_data.scalars.number_of_components = 3

        # actor = tvtk.ImageActor()
        # if hasattr(actor, "input_data"):
        #     actor.input_data = img_data
        # elif hasattr(actor, "set_input_data"):
        #     actor.set_input_data(img_data)
        # else:
        #     actor.input = img_data  # 旧版本

        # 直接按 RGB 显示
        # if hasattr(actor, "mapper") and hasattr(actor.mapper, "scalar_visibility"):
        #     actor.mapper.scalar_visibility = False
        # if hasattr(actor, "interpolate"):
        #     actor.interpolate = False
        #
        # renderer.add_actor(actor)

        # --- 叠加编号（放在贴图之后，轻微抬高 Z，避免被遮挡） ---
    #     if show_index:
    #         mlab.text3d(cp, ct, index_z, str(idx), scale=index_scale, color=index_color)
    #
    # # 轴与视角
    # mlab.axes(x_axis_visibility=True, y_axis_visibility=True, z_axis_visibility=False,
    #           xlabel='p (deg)', ylabel='t (deg)', zlabel='')
    # mlab.view(azimuth=0, elevation=90, distance='auto',
    #           focalpoint=((Pmin+Pmax)/2.0, (Tmin+Tmax)/2.0, 0.0))
    # mlab.outline(color=(0,0,0))

    print(f"[plot_pt_quads_mlab] OK：{len(polys)} 个四边形；缩略图高度≈{thumb_h_deg:.2f}°；"
          f"respect_input_order={respect_input_order}；show_index={show_index}")
    # mlab.show()
    # return f




# =========================================
#   球面去重（仅跨图 + 同类）
#   - (p,t) 映射单位球面三维向量
#   - 球面 Sutherland–Hodgman 剪裁求 A∩B
#   - 球面三角形面积公式累加多边形面积
#   - 可选重叠指标：max-coverage 或 IoU
#   - 带 (p,t) 圆弧/区间预筛，加速跳过不可能重叠的对
#   依赖：numpy
# =========================================



# ------------------------
# 数值常量
# ------------------------
EPS = 1e-12  # 数值稳定用的极小量

# ------------------------
# 基础向量工具
# ------------------------
def _deg2rad(d):
    """角度转弧度"""
    return np.deg2rad(d)

def _normalize(v):
    """向量单位化"""
    n = np.linalg.norm(v)
    if n < EPS:
        return v
    return v / n

def _cross(a, b):
    """叉积"""
    return np.cross(a, b)

def _dot(a, b):
    """点积（转 float）"""
    return float(np.dot(a, b))

def _angle_between(u, v):
    """两单位向量夹角（弧度）"""
    dotv = np.clip(_dot(u, v), -1.0, 1.0)
    return np.arccos(dotv)

# ------------------------
# (p,t) 角域上的辅助（用于预筛）
# ------------------------
def _norm_deg(a):
    """把角度规范到 [0,360)"""
    x = np.mod(a, 360.0)
    if x < 0:
        x += 360.0
    return x

def _short_arc_center_and_width(p1, p2):
    """
    圆周上 p1,p2 两点的最短圆弧：返回圆弧中心角 c ∈ [0,360)，圆弧宽度 w ∈ [0,180]（单位：度）
    用于 p 维的“环形重叠”预筛。
    """
    p1 = _norm_deg(p1)
    p2 = _norm_deg(p2)
    delta = ((p2 - p1 + 540.0) % 360.0) - 180.0  # ∈ [-180,180]
    c = _norm_deg(p1 + 0.5 * delta)
    w = abs(delta)
    return c, w

def _line_center_and_width(a, b):
    """
    直线上区间[a,b]的中心与宽度（用于 t 维预筛）
    """
    lo, hi = (a, b) if a <= b else (b, a)
    return 0.5*(lo+hi), (hi-lo)

def _circular_overlap_len(ca, wa, cb, wb):
    """
    圆周上两个最短圆弧的重叠长度（度）。0 表示无重叠。
    """
    if wa <= 0 or wb <= 0:
        return 0.0
    # 为避免 0/360 断裂，平移 cb 到最接近 ca 的位置再比
    cands = [cb - 360.0, cb, cb + 360.0]
    cb_best = min(cands, key=lambda x: abs(x - ca))
    d = abs(cb_best - ca)
    return max(0.0, 0.5*(wa + wb) - d)

def _linear_overlap_len(ca, wa, cb, wb):
    """
    直线区间的重叠长度（度）。0 表示无重叠。
    """
    if wa <= 0 or wb <= 0:
        return 0.0
    d = abs(cb - ca)
    return max(0.0, 0.5*(wa + wb) - d)

# ------------------------
# (p,t) → 单位球面向量
# ------------------------
def _pt_to_vec(p_deg, t_deg):
    """
    方位角 p（度）、仰角 t（度）映射到单位球面 XYZ。
    采用：x=cos t cos p, y=cos t sin p, z=sin t
    """
    p = _deg2rad(p_deg)
    t = _deg2rad(t_deg)
    ct = np.cos(t)
    return np.array([ct*np.cos(p), ct*np.sin(p), np.sin(t)], dtype=np.float64)

def _ensure_ccw_by_pt(poly_pt):
    """
    用 (p,t) 平面多边形的符号面积粗判方向；若为负则反转为 CCW。
    注意：这是“平面上的粗判”，只是为保持顶点顺序一致性，避免剪裁半空间左右翻转。
    """
    x = poly_pt[:, 0]
    y = poly_pt[:, 1]
    A = 0.5 * np.sum(x*np.roll(y, -1) - y*np.roll(x, -1))
    if A < 0:
        poly_pt = poly_pt[::-1].copy()
    return poly_pt

def _quad_pt_to_xyz(poly_pt):
    """
    四边形角域点 [(p1,t1),(p2,t2),(p3,t3),(p4,t4)] → 单位球面向量（按 CCW 顺序）
    """
    poly_pt = _ensure_ccw_by_pt(np.array(poly_pt, dtype=np.float64))
    V = np.stack([_pt_to_vec(p, t) for p, t in poly_pt], axis=0)
    return V

# ------------------------
# 球面 Sutherland–Hodgman 剪裁（A 被 B 剪）
# ------------------------
def _on_short_arc(A, B, Q):
    """
    判断 Q 是否在 AB 的“短弧”上。
    判据：令 g = normalize(A×B)；
         若 (A×Q)·g >= -eps 且 (Q×B)·g >= -eps，则认为在短弧上。
    """
    g = _normalize(_cross(A, B))
    v1 = _dot(_cross(A, Q), g)
    v2 = _dot(_cross(Q, B), g)
    return (v1 >= -1e-10) and (v2 >= -1e-10)

def _segment_gc_intersection(A, B, n):
    """
    球面线段 AB 与“大圆边界”交点（边界由法向量 n 定义，半空间为 n·X >= 0 的边界）。
    思路：
      - AB 所在大圆法向量 g = normalize(A×B)
      - 与边界大圆的交线方向 v = normalize(g×n)，两个候选交点为 ±v
      - 选出在“AB 短弧”上的那个点
    """
    g = _cross(A, B)
    if np.linalg.norm(g) < EPS:
        return None  # A,B 近乎重合
    g = _normalize(g)

    v = _cross(g, n)
    if np.linalg.norm(v) < EPS:
        return None  # 两大圆近乎平行或退化
    v = _normalize(v)

    cand1, cand2 = v, -v
    ok1 = _on_short_arc(A, B, cand1)
    ok2 = _on_short_arc(A, B, cand2)

    if ok1 and not ok2:
        return cand1
    if ok2 and not ok1:
        return cand2
    if ok1 and ok2:
        # 两个都“看起来在短弧上”时，选更靠近弧中点的
        mid = _normalize(A + B)
        return cand1 if _angle_between(cand1, mid) < _angle_between(cand2, mid) else cand2
    return None

def _clip_spherical_polygon(subject_xyz, clipper_xyz):
    """
    用 clipper 多边形对 subject 多边形做“球面剪裁”（单位球）。
    每条边 (E0,E1) 定义半空间：n = normalize(E0×E1)，inside 条件为 n·X >= 0（左侧为内）
    输入输出：Nx3 单位向量（CCW）；可能返回空多边形（size=0）。
    """
    # 所有分支统一返回 (N, 3) 数组，空交集返回 (0, 3)。
    out = np.asarray(subject_xyz, dtype=np.float64).reshape(-1, 3).copy()
    clipper_xyz = np.asarray(clipper_xyz, dtype=np.float64).reshape(-1, 3)
    if len(out) == 0 or len(clipper_xyz) == 0:
        return np.empty((0, 3), dtype=np.float64)

    # 逐“边”剪裁
    for i in range(len(clipper_xyz)):
        A = clipper_xyz[i]
        B = clipper_xyz[(i + 1) % len(clipper_xyz)]
        n = _normalize(_cross(A, B))  # 边界大圆法向量（左侧为 inside）

        inp = out
        out = []
        if len(inp) == 0:
            return np.empty((0, 3), dtype=np.float64)

        S = inp[-1]              # 上一个点（起点）
        S_in = (_dot(n, S) >= -1e-12)
        for E in inp:            # 当前点（终点）
            E_in = (_dot(n, E) >= -1e-12)
            if E_in:
                if not S_in:
                    # 出->入：先加入交点
                    I = _segment_gc_intersection(S, E, n)
                    if I is not None:
                        out.append(I)
                # 再加入当前点
                out.append(E)
            else:
                if S_in:
                    # 入->出：加入交点
                    I = _segment_gc_intersection(S, E, n)
                    if I is not None:
                        out.append(I)
            S, S_in = E, E_in

        out = np.asarray(out, dtype=np.float64).reshape(-1, 3)

    return out

# ------------------------
# 球面多边形面积
# ------------------------
def _spherical_triangle_area(u, v, w):
    """
    单位球上三角形(u,v,w)面积（弧度^2）：
      2 * atan2( |det(u,v,w)|, 1 + u·v + v·w + w·u )
    """
    det = _dot(u, _cross(v, w))
    denom = 1.0 + _dot(u, v) + _dot(v, w) + _dot(w, u)
    return 2.0 * np.arctan2(abs(det), max(denom, EPS))

def _spherical_polygon_area(xyz):
    """
    多边形扇形划分：累加 (v0, vi, vi+1) 的球面三角形面积。
    返回单位球的面积（弧度^2）。若多边形点数 < 3，面积为 0。
    """
    n = len(xyz)
    if n < 3:
        return 0.0
    v0 = xyz[0]
    area = 0.0
    for i in range(1, n - 1):
        area += _spherical_triangle_area(v0, xyz[i], xyz[i + 1])
    if area < 0:
        area = 0.0
    return area

# ------------------------
# 行数据解析与预筛键
# ------------------------
def _row_to_poly_pt(row):
    """
    从一行 box（你的输入结构）中取四个角域顶点 (p,t)：
    row: [..., p1,t1,p2,t2,p3,t3,p4,t4]
    """
    return [(float(row[7]),  float(row[8])),
            (float(row[9]),  float(row[10])),
            (float(row[11]), float(row[12])),
            (float(row[13]), float(row[14]))]

def _quad_params_for_precheck(poly_pt):
    """
    为“快速预筛”提取 p 维最短圆弧（中心与宽度）、t 维区间（中心与宽度）。
    四边形若轴对齐（典型情况）会有 2 个唯一 p 值与 2 个唯一 t 值；否则退化用 min/max 粗估。
    """
    P = np.array([pt[0] for pt in poly_pt], dtype=np.float64)
    T = np.array([pt[1] for pt in poly_pt], dtype=np.float64)
    up = np.unique(np.round(P, 8))
    ut = np.unique(np.round(T, 8))
    if len(up) != 2 or len(ut) != 2:
        # 退化/非轴对齐：用 min/max 近似
        p1, p2 = float(P.min()), float(P.max())
        t1, t2 = float(T.min()), float(T.max())
    else:
        p1, p2 = float(up[0]), float(up[1])
        t1, t2 = float(ut[0]), float(ut[1])

    cp, wp = _short_arc_center_and_width(p1, p2)
    ct, wt = _line_center_and_width(t1, t2)
    return (cp, wp, ct, wt)

def _row_to_spherical_quad(row):
    """行 → 球面四边形（Nx3）"""
    poly_pt = _row_to_poly_pt(row)
    return _quad_pt_to_xyz(poly_pt)

# ------------------------
# 求交与重叠指标
# ------------------------
def _spherical_intersection_area(polyA_xyz, polyB_xyz):
    """
    A∩B 的球面面积（弧度^2）
    """
    inter = _clip_spherical_polygon(polyA_xyz, polyB_xyz)
    if inter.size == 0:
        return 0.0
    return _spherical_polygon_area(inter)

def _overlap_metric(areaA, areaB, inter_area, metric="max"):
    """
    重叠指标：
      - "max": max-coverage
      - "iou": Jaccard/IoU（球面）
    """
    if metric == "iou":
        denom = areaA + areaB - inter_area
        return inter_area / max(denom, EPS)
    # 默认 max-coverage
    return max(inter_area / max(areaA, EPS), inter_area / max(areaB, EPS))

# ------------------------
# 并查集
# ------------------------
class _DSU:
    def __init__(self, n):
        self.parent = np.arange(n, dtype=np.int32)
    def find(self, x):
        p = self.parent
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x
    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra

# ------------------------
# 主函数：球面去重（仅跨图 + 同类）
# ------------------------
def dedup_spherical_only_cross_same_class_old(
    boxs,
    tau=0.6,
    metric="max",            # "max" 或 "iou"
    use_fast_precheck=True   # 是否开启 (p,t) 预筛加速
):
    """
    输入 boxs：每个元素为
      [x1,y1,x2,y2,classid,conf,image_path, p1,t1, p2,t2, p3,t3, p4,t4]

    规则（硬编码）：
      - 只跨图片合并（image_path 不同）
      - 只同类合并（classid 相同）

    重叠度：
      - 使用“单位球面面积”（弧度^2）计算 |A|、|B| 与 |A∩B|
      - metric="max"：max(|A∩B|/|A|, |A∩B|/|B|)
        metric="iou"：|A∩B|/(|A|+|B|-|A∩B|)

    返回：
      labels: (N,) int32，0..C-1 的全局簇 ID
      groups: {classid: {local_cluster_idx(从1开始): [对应原始行,...]}}
      stats : {"N","C","tau","metric","per_class_count"}
    """
    rows = list(boxs)
    N = len(rows)
    if N == 0:
        return np.empty((0,), dtype=np.int32), {}, {
            "N": 0, "C": 0, "tau": float(tau), "metric": metric, "per_class_count": {}
        }

    rows_arr = np.array(rows, dtype=object)
    cls = rows_arr[:, 4].astype(int)
    imgs = rows_arr[:, 6].astype(object)

    # 把图片路径字符串编码为整数编号，加速比较
    _, img_code = np.unique(imgs.astype(object), return_inverse=True)

    # 预计算：球面四边形、多边形面积、(p,t) 预筛键
    polys_xyz = []
    areas = np.zeros(N, dtype=np.float64)
    prekeys = []   # (cp,wp,ct,wt)
    for r in rows:
        poly_pt = _row_to_poly_pt(r)
        V = _quad_pt_to_xyz(poly_pt)
        polys_xyz.append(V)
        areas[len(prekeys)] = _spherical_polygon_area(V)
        prekeys.append(_quad_params_for_precheck(poly_pt))

    dsu = _DSU(N)

    def rule_ok(i, j):
        """是否满足：同类 + 跨图"""
        return (cls[i] == cls[j]) and (img_code[i] != img_code[j])

    # 成对检测与合并
    for i in range(N):
        if areas[i] <= EPS:
            continue
        for j in range(i + 1, N):
            if not rule_ok(i, j):
                continue
            if areas[j] <= EPS:
                continue

            # (p,t) 预筛：p 维圆弧重叠 和 t 维区间重叠 都>0 才可能相交
            if use_fast_precheck:
                cp_i, wp_i, ct_i, wt_i = prekeys[i]
                cp_j, wp_j, ct_j, wt_j = prekeys[j]
                ov_p = _circular_overlap_len(cp_i, wp_i, cp_j, wp_j)
                if ov_p <= 0:
                    continue
                ov_t = _linear_overlap_len(ct_i, wt_i, ct_j, wt_j)
                if ov_t <= 0:
                    continue

            # 真正的球面求交
            inter = _spherical_intersection_area(polys_xyz[i], polys_xyz[j])
            if inter <= EPS:
                continue

            # 计算重叠度并判定是否合并
            R = _overlap_metric(areas[i], areas[j], inter, metric=metric)
            if R >= float(tau):
                dsu.union(i, j)

    # 输出标签
    roots = np.fromiter((dsu.find(i) for i in range(N)), dtype=np.int32, count=N)
    uniq_roots, labels = np.unique(roots, return_inverse=True)
    C = len(uniq_roots)

    # 分组（按 class 再按类内连通分量），local_cluster_idx 从 1 开始
    groups = {}
    per_class_count = {}
    for c in np.unique(cls):
        idx_c = np.where(cls == c)[0]
        roots_c = roots[idx_c]
        uniq_c, inv_c = np.unique(roots_c, return_inverse=True)
        class_groups = {}
        for k in range(len(uniq_c)):
            members = idx_c[np.where(inv_c == k)[0]]
            class_groups[k + 1] = [rows[m] for m in members]
        groups[int(c)] = class_groups
        per_class_count[int(c)] = len(uniq_c)

    stats = {
        "N": N, "C": C,
        "tau": float(tau),
        "metric": metric,
        "per_class_count": per_class_count
    }
    return labels.astype(np.int32), groups, stats





def dedup_spherical_mutual_best_by_image(
    boxs,
    tau=0.6,
    metric="max",
    use_fast_precheck=True,
    verbose=False
):
    """
    多图多类聚簇（最终版）：
      - 仅跨图 + 同类 才考虑合并
      - 唯一性按“图片对”约束：对任一目标 i，针对任一“其他图片”G，i 只能与 G 中的一个目标相连（选该图片中的最佳且 >= tau）
      - 允许 i 与多张不同的图片分别各连一条边（从而经由传递把多图目标并入同一簇）
      - 同一簇内不允许出现同一张图片的两个目标（全局并查集合并时强约束）

    返回：
      labels: (N,) int32，簇ID（0..C-1）
      groups: {classid: {1:[...], 2:[...], ...}}  # 类内簇列表（从1开始编号）
      stats : {"N","C","tau","metric","per_class_count"}
    """
    rows = list(boxs)
    N = len(rows)
    if N == 0:
        return np.empty((0,), dtype=np.int32), {}, {
            "N": 0, "C": 0, "tau": float(tau), "metric": metric, "per_class_count": {}
        }

    rows_arr = np.array(rows, dtype=object)
    cls = rows_arr[:, 4].astype(int)
    imgs = rows_arr[:, 6].astype(object)
    uniq_img, img_code = np.unique(imgs.astype(object), return_inverse=True)

    # --- 预计算几何量 ---
    polys_xyz = []
    areas = np.zeros(N, dtype=np.float64)
    prekeys = []
    for r in rows:
        poly_pt = _row_to_poly_pt(r)
        V = _quad_pt_to_xyz(poly_pt)
        polys_xyz.append(V)
        areas[len(prekeys)] = _spherical_polygon_area(V)
        prekeys.append(_quad_params_for_precheck(poly_pt))

    def overlap_R(i, j):
        """同类 + 跨图 + 球面重叠度（>=tau） -> 返回 R，否则 None"""
        if cls[i] != cls[j]: return None
        if img_code[i] == img_code[j]: return None
        if areas[i] <= EPS or areas[j] <= EPS: return None
        if use_fast_precheck:
            cp_i, wp_i, ct_i, wt_i = prekeys[i]
            cp_j, wp_j, ct_j, wt_j = prekeys[j]
            if _circular_overlap_len(cp_i, wp_i, cp_j, wp_j) <= 0: return None
            if _linear_overlap_len(ct_i, wt_i, ct_j, wt_j) <= 0: return None
        inter = _spherical_intersection_area(polys_xyz[i], polys_xyz[j])
        if inter <= EPS: return None
        if metric == "iou":
            denom = areas[i] + areas[j] - inter
            R = inter / max(denom, EPS)
        else:
            # max-coverage
            R = max(inter / max(areas[i], EPS), inter / max(areas[j], EPS))
        return R if R >= float(tau) else None

    # --- 构建所有候选边 (i,j,R) ---
    edges = []
    for i in range(N):
        for j in range(i+1, N):
            R = overlap_R(i, j)
            if R is not None:
                edges.append((i, j, float(R)))

    # 无边：直接各自成簇
    if not edges:
        labels = np.arange(N, dtype=np.int32)
        groups = {}
        per_class_count = {}
        for c in np.unique(cls):
            idx_c = np.where(cls == c)[0]
            class_groups = {}
            for k, m in enumerate(idx_c, start=1):
                class_groups[k] = [rows[m]]
            groups[int(c)] = class_groups
            per_class_count[int(c)] = len(idx_c)
        stats = {"N": N, "C": N, "tau": float(tau), "metric": metric,
                 "per_class_count": per_class_count}
        return labels, groups, stats

    # --- 全局贪心选择边（按 R 降序）---
    # 关键唯一性：一个节点 i 对“另一张图片 g”只能连一条边
    # 我们用 used_pair_key[(i, g)] 标记；对称地 (j, img[i]) 也要标记
    edges.sort(key=lambda x: -x[2])

    # DSU + 每个组件的图片集合（用于阻止同簇出现同图重复）
    parent = np.arange(N, dtype=np.int32)
    comp_imgs = [set([img_code[k]]) for k in range(N)]

    def find(x):
        p = parent
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    def try_union(a, b):
        ra, rb = find(a), find(b)
        if ra == rb:
            return False, "same_component"
        # 阻止同一簇内出现同一张图片的两个目标
        if len(comp_imgs[ra].intersection(comp_imgs[rb])) > 0:
            return False, "image_conflict_in_component"
        parent[rb] = ra
        comp_imgs[ra].update(comp_imgs[rb])
        comp_imgs[rb].clear()
        return True, "ok"

    used_pair_key = set()  # (node_index, other_image_id)
    selected_edges = []

    for i, j, R in edges:
        gi, gj = img_code[i], img_code[j]
        # 唯一性约束（按图片对）：i 对 gj 不能已有边；j 对 gi 不能已有边
        if (i, gj) in used_pair_key or (j, gi) in used_pair_key:
            if verbose:
                why = "i_has_edge_to_that_image" if (i, gj) in used_pair_key else "j_has_edge_to_that_image"
                print(f"[skip-edge] ({i},{j}) R={R} reason={why}")
            continue

        ok, why = try_union(i, j)
        if not ok:
            if verbose:
                print(f"[union-blocked] ({i},{j}) R={R} reason={why}")
            continue

        # 接受该边，并锁定这两个“节点×对方图像”的槽位
        used_pair_key.add((i, gj))
        used_pair_key.add((j, gi))
        selected_edges.append((i, j, R))
        if verbose:
            print(f"[select] ({i},{j}) R={R}")

    # --- 生成 labels（以并查集为准）---
    roots = np.fromiter((find(i) for i in range(N)), dtype=np.int32, count=N)
    uniq_roots, labels = np.unique(roots, return_inverse=True)
    C = int(len(uniq_roots))

    # --- groups / stats（按类）---
    groups = {}
    per_class_count = {}
    # 簇 -> 成员索引
    comp_members = {}
    for idx, lab in enumerate(labels):
        comp_members.setdefault(int(lab), []).append(idx)

    for c in np.unique(cls):
        class_groups = {}
        local_k = 1
        for comp_id, members in comp_members.items():
            # 类内成员
            members_c = [m for m in members if cls[m] == c]
            if not members_c:
                continue
            # 安全起见，再断言一下“不含同图重复”
            imgs_in = set()
            ok_img_unique = True
            for m in members_c:
                g = img_code[m]
                if g in imgs_in: ok_img_unique = False; break
                imgs_in.add(g)
            if not ok_img_unique:
                # 理论上不会发生；若发生，说明前面约束被破坏
                if verbose:
                    print(f"[warn] component {comp_id} within class {c} has duplicate image members!")
                # 继续照常输出
            class_groups[local_k] = [rows[m] for m in members_c]
            local_k += 1
        groups[int(c)] = class_groups
        per_class_count[int(c)] = len(class_groups)

    stats = {
        "N": N,
        "C": C,
        "tau": float(tau),
        "metric": metric,
        "per_class_count": per_class_count
    }
    return labels.astype(np.int32), groups, stats





def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def clamp_box(x1, y1, x2, y2, w, h):
    # 转整并夹到边界
    x1 = max(0, min(int(round(x1)), w - 1))
    y1 = max(0, min(int(round(y1)), h - 1))
    x2 = max(0, min(int(round(x2)), w - 1))
    y2 = max(0, min(int(round(y2)), h - 1))
    if x2 < x1: x1, x2 = x2, x1
    if y2 < y1: y1, y2 = y2, y1
    return x1, y1, x2, y2

def safe_stem(path: str):
    base = os.path.basename(path)
    stem, _ = os.path.splitext(base)
    return stem


def save_crops_from_groups(groups: dict,
                           root_dir: str = r"E:\gitDown2\ptz-yolo\stats_images",
                           task_name: str = "default_task"):
    """
    groups: {classid: {key(从1起): [[x1,y1,x2,y2,classid,conf,image_path,p,t], ...]}, ...}
    目录结构:
      root_dir/
        task_name/
          classid/
            key/
              <image_stem>--<key>--<编号>.jpg
    """
    # 1) 在 root_dir 下建立 task_name 目录
    task_dir = os.path.join(root_dir, str(task_name))
    ensure_dir(task_dir)

    total_saved = 0
    failed = 0

    # 2) 遍历每个类别
    for classid, clusters in groups.items():
        class_dir = os.path.join(task_dir, str(classid))
        ensure_dir(class_dir)

        # 3) 遍历每个 key
        for key, det_list in clusters.items():
            key_dir = os.path.join(class_dir, str(key))
            ensure_dir(key_dir)

            idx_in_key = 0
            img_cache = {}

            # 4) 遍历该 key 下的检测框并裁剪保存
            for det in det_list:
                try:
                    if len(det) < 9:
                        failed += 1
                        continue

                    x1, y1, x2, y2 = det[0], det[1], det[2], det[3]
                    image_path = det[6]

                    # 打开并缓存原图
                    if image_path not in img_cache:
                        if not os.path.isfile(image_path):
                            failed += 1
                            continue
                        img_cache[image_path] = Image.open(image_path).convert("RGB")

                    img = img_cache[image_path]
                    w, h = img.size
                    x1i, y1i, x2i, y2i = clamp_box(x1, y1, x2, y2, w, h)
                    if x2i <= x1i or y2i <= y1i:
                        failed += 1
                        continue

                    crop = img.crop((x1i, y1i, x2i, y2i))
                    idx_in_key += 1
                    stem = safe_stem(image_path)
                    out_name = f"{stem}--{key}--{idx_in_key}.jpg"
                    out_path = os.path.join(key_dir, out_name)
                    crop.save(out_path, quality=95)
                    total_saved += 1

                except Exception:
                    failed += 1
                    # 如需调试可打印异常

            # 关闭缓存的图片（按 key 释放，减少内存）
            for im in img_cache.values():
                try:
                    im.close()
                except:
                    pass

    print(f"[完成] 任务 {task_name}：保存裁剪图 {total_saved} 张；失败 {failed} 张；输出目录：{task_dir}")


# ------------------------
# 调试打印：哪些 pair 被合并
# ------------------------
def debug_pairs_spherical(
    boxs,
    tau=0.3,
    metric="max",
    use_fast_precheck=True,
    topk=50
):
    """
    打印触发合并（R>=tau）的候选对，便于你核查。
    """
    rows = list(boxs)
    N = len(rows)
    if N == 0:
        print("[debug] 空输入。")
        return

    rows_arr = np.array(rows, dtype=object)
    cls = rows_arr[:, 4].astype(int)
    imgs = rows_arr[:, 6].astype(object)
    _, img_code = np.unique(imgs.astype(object), return_inverse=True)

    polys_xyz = []
    areas = np.zeros(N, dtype=np.float64)
    prekeys = []
    for r in rows:
        poly_pt = _row_to_poly_pt(r)
        V = _quad_pt_to_xyz(poly_pt)
        polys_xyz.append(V)
        areas[len(prekeys)] = _spherical_polygon_area(V)
        prekeys.append(_quad_params_for_precheck(poly_pt))

    cand = []
    for i in range(N):
        if areas[i] <= EPS:
            continue
        for j in range(i + 1, N):
            # 规则：同类 + 跨图
            if not (cls[i] == cls[j] and img_code[i] != img_code[j]):
                continue
            if areas[j] <= EPS:
                continue

            if use_fast_precheck:
                cp_i, wp_i, ct_i, wt_i = prekeys[i]
                cp_j, wp_j, ct_j, wt_j = prekeys[j]
                ov_p = _circular_overlap_len(cp_i, wp_i, cp_j, wp_j)
                if ov_p <= 0:
                    continue
                ov_t = _linear_overlap_len(ct_i, wt_i, ct_j, wt_j)
                if ov_t <= 0:
                    continue

            inter = _spherical_intersection_area(polys_xyz[i], polys_xyz[j])
            if inter <= EPS:
                continue

            R = _overlap_metric(areas[i], areas[j], inter, metric=metric)
            if R >= float(tau):
                cand.append((i, j, R))

    cand.sort(key=lambda x: -x[2])
    print(f"[debug] 触发合并的候选对 (R >= {tau}, metric={metric})：")
    for k, (i, j, R) in enumerate(cand[:topk]):
        print(f"  ({i},{j})  R={R:.3f}  cls=({cls[i]},{cls[j]})  "
              f"same_img={img_code[i]==img_code[j]}  img_i={rows[i][6]}  img_j={rows[j][6]}")




def display_crops_from_detections(detections, show_titles = True):
    """
    从原图裁剪出检测框并展示（不保存）。

    参数
    ----
    detections : 迭代器/列表，每个元素是检测结果数组，格式示例：
        [x1, y1, x2, y2, class_id, conf, image_path, ...其他字段...]
        其中：
          - 前4个是左上(x1, y1)、右下(x2, y2) 像素坐标（浮点也可）
          - 第6个元素(索引6)是原图路径
    show_titles : 是否在每个子图标题里显示文件名、类别与置信度

    说明
    ----
    - 自动按图片尺寸范围裁剪并截断越界坐标
    - 同一张图片的多个检测会被一起显示成多张裁剪小图
    """
    detections = list(detections)
    if not detections:
        print("没有检测结果可显示。")
        return

    # 按图片路径分组，避免重复加载
    groups: Dict[str, list] = {}
    for det in detections:
        if len(det) < 7:
            raise ValueError(f"检测数组长度不足：{det}")
        img_path = det[6]
        groups.setdefault(img_path, []).append(det)

    for img_path, dets in groups.items():
        # 读图（BGR）
        img = cv2.imread(img_path)
        if img is None:
            print(f"读取图片失败：{img_path}")
            continue
        h, w = img.shape[:2]

        # 为当前图片准备子图画布
        n = len(dets)
        cols = min(4, n)
        rows = math.ceil(n / cols)
        plt.figure(figsize=(4 * cols, 4 * rows))

        for i, det in enumerate(dets, start=1):
            # 取坐标、类别、置信度、路径
            x1, y1, x2, y2 = det[0], det[1], det[2], det[3]
            cls_id = det[4] if len(det) > 4 else None
            conf   = det[5] if len(det) > 5 else None

            # 为了尽量包含完整像素：左上取floor，右下取ceil
            x1i = max(0, min(w - 1, math.floor(x1)))
            y1i = max(0, min(h - 1, math.floor(y1)))
            x2i = max(0, min(w,     math.ceil(x2)))   # 右/下界用于切片可等于w/h
            y2i = max(0, min(h,     math.ceil(y2)))

            # 容错：若坐标颠倒或无效，跳过
            if x2i <= x1i or y2i <= y1i:
                print(f"无效检测框，已跳过：{det[:4]} in {os.path.basename(img_path)}")
                continue

            crop = img[y1i:y2i, x1i:x2i]  # BGR
            crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)

            plt.subplot(rows, cols, i)
            plt.imshow(crop_rgb)
            plt.axis('off')
            if show_titles:
                title_parts = [os.path.basename(img_path)]
                if cls_id is not None: title_parts.append(f"cls={cls_id}")
                if conf   is not None: title_parts.append(f"conf={float(conf):.3f}")
                plt.title(" | ".join(title_parts), fontsize=10)

        plt.tight_layout()
        plt.show()



def yolo_2k_classification(path, classes=None, conf=0.25):
    """
    单张图片检测，返回:
      [x1, y1, x2, y2, class_id, conf, image_path]
    """
    model = get_model12()

    results = model.predict(
        source=path,
        save=False,
        classes=classes,
        conf=conf,
        verbose=False
    )

    if not results:
        return []

    r = results[0]
    if r.boxes is None or len(r.boxes) == 0:
        return []

    # 一次性取出 (N, 6): [x1, y1, x2, y2, conf, cls]
    data = r.boxes.data.cpu().numpy()

    img_path = str(getattr(r, "path", path) or path)
    out = []
    for x1, y1, x2, y2, confv, clsid in data:
        out.append([
            float(x1), float(y1), float(x2), float(y2),
            int(clsid), float(confv),
            img_path
        ])
    print("抓拍分类检测到",len(out),"个目标,结果:", out)
    return out


#统计同属一类的总数量
def solve_pt_for_all_boxes_new(pos_now , boxs, viewing_angle_dict):
    #输入的boxs的元素的数据结构是 [[x1,y1,x2,y2,classid,conf,image_id],..............]
    #同一视角下的，
    for b in boxs:
        #只算pt，然后打印出来
        # 去重使用未量化角点；不改变实际相机控制函数的一位小数默认值。
        p1,t1 = absoute_coordinate_test_invert(pos_now,b[0],b[1],viewing_angle_dict, coordinate_decimals=None)
        p2,t2 = absoute_coordinate_test_invert(pos_now,b[2],b[1],viewing_angle_dict, coordinate_decimals=None)
        p3,t3 = absoute_coordinate_test_invert(pos_now,b[2],b[3],viewing_angle_dict, coordinate_decimals=None)
        p4,t4 = absoute_coordinate_test_invert(pos_now,b[0],b[3],viewing_angle_dict, coordinate_decimals=None)
        b += [p1, t1,p2,t2,p3, t3,p4,t4]
    # 计算完之后boxs的元素的数据结构是[[x1,y1,x2,y2,classid,conf,image_id,p1,t1,p2,t2,p3, t3,p4,t4],..............]
    return boxs
def solve_pt_for_image_new(pos_now , viewing_angle_dict,image_path, classes=None, conf=0.25):
    boxs = yolo_2k_classification(image_path,classes,conf)
    targets = solve_pt_for_all_boxes_new(pos_now,boxs,viewing_angle_dict)
    return targets

if __name__ == '__main__':
    # all_targets = [[65.4808349609375, 188.365478515625, 393.29638671875, 1105.833251953125, 39, 0.9358614087104797, 'E:\\gitDown2\\ptz-yolo\\image_save\\20251030_154342-20251030_154350.jpg', 223.9, 0.8, 221.5, 0.8, 221.5, -5.8, 223.8, -5.8], [629.4017333984375, 258.1394348144531, 953.5699462890625, 1134.68896484375, 39, 0.9324364066123962, 'E:\\gitDown2\\ptz-yolo\\image_save\\20251030_154342-20251030_154350.jpg', 219.8, 0.4, 217.4, 0.4, 217.4, -6.0, 219.7, -6.0], [1816.31298828125, 256.6172180175781, 2094.179931640625, 1158.099365234375, 39, 0.9073448181152344, 'E:\\gitDown2\\ptz-yolo\\image_save\\20251030_154342-20251030_154350.jpg', 211.1, 0.4, 209.0, 0.4, 209.1, -6.2, 211.1, -6.2], [1060.5673828125, 141.58132934570312, 1379.597900390625, 1142.745849609375, 39, 0.8792046904563904, 'E:\\gitDown2\\ptz-yolo\\image_save\\20251030_154342-20251030_154350.jpg', 216.6, 1.2, 214.3, 1.2, 214.3, -6.1, 216.6, -6.1], [2185.04931640625, 373.582763671875, 2470.77490234375, 1160.177490234375, 39, 0.8755097985267639, 'E:\\gitDown2\\ptz-yolo\\image_save\\20251030_154342-20251030_154350.jpg', 208.4, -0.5, 206.3, -0.5, 206.4, -6.2, 208.4, -6.2], [0.426422119140625, 286.0184326171875, 244.79832458496094, 1193.5103759765625, 39, 0.9470324516296387, 'E:\\gitDown2\\ptz-yolo\\image_save\\20251030_154342-20251030_154352.jpg', 233.6, 0.9, 231.9, 0.9, 231.9, -5.2, 233.5, -5.2], [1443.947509765625, 290.573974609375, 1795.19580078125, 1280.265380859375, 39, 0.9359335899353027, 'E:\\gitDown2\\ptz-yolo\\image_save\\20251030_154342-20251030_154352.jpg', 223.9, 0.9, 221.5, 0.9, 221.5, -5.8, 223.9, -5.8], [936.41796875, 186.6104736328125, 1368.096435546875, 1345.6805419921875, 39, 0.9354118704795837, 'E:\\gitDown2\\ptz-yolo\\image_save\\20251030_154342-20251030_154352.jpg', 227.3, 1.6, 224.4, 1.6, 224.4, -6.2, 227.3, -6.2], [2050.040283203125, 358.6937255859375, 2401.261474609375, 1309.182861328125, 39, 0.9297387599945068, 'E:\\gitDown2\\ptz-yolo\\image_save\\20251030_154342-20251030_154352.jpg', 219.8, 0.4, 217.5, 0.4, 217.5, -5.9, 219.8, -6.0], [2045.76171875, 241.1627197265625, 2543.39599609375, 1425.8922119140625, 39, 0.942825198173523, 'E:\\gitDown2\\ptz-yolo\\image_save\\20251030_154342-20251030_154354.jpg', 227.6, 1.7, 224.8, 1.7, 224.8, -5.0, 227.6, -5.0], [455.4183349609375, 434.276123046875, 793.9056396484375, 1374.661376953125, 39, 0.9395834803581238, 'E:\\gitDown2\\ptz-yolo\\image_save\\20251030_154342-20251030_154354.jpg', 236.7, 0.6, 234.8, 0.6, 234.8, -4.8, 236.7, -4.7], [0.607330322265625, 462.6470031738281, 264.758056640625, 1259.27685546875, 39, 0.9387915730476379, 'E:\\gitDown2\\ptz-yolo\\image_save\\20251030_154342-20251030_154354.jpg', 239.3, 0.5, 237.8, 0.5, 237.8, -4.1, 239.3, -4.1], [894.19970703125, 371.3321533203125, 1240.535400390625, 1418.64990234375, 39, 0.9371722340583801, 'E:\\gitDown2\\ptz-yolo\\image_save\\20251030_154342-20251030_154354.jpg', 234.2, 1.0, 232.2, 1.0, 232.2, -5.0, 234.2, -5.0], [1923.5665283203125, 766.7979736328125, 2374.05859375, 1429.1805419921875, 39, 0.9469228982925415, 'E:\\gitDown2\\ptz-yolo\\image_save\\20251030_154342-20251030_154357.jpg', 227.0, 1.7, 224.2, 1.7, 224.2, -2.4, 227.0, -2.4], [457.5142822265625, 949.166748046875, 757.89404296875, 1432.776611328125, 39, 0.9371783137321472, 'E:\\gitDown2\\ptz-yolo\\image_save\\20251030_154342-20251030_154357.jpg', 236.1, 0.6, 234.3, 0.6, 234.3, -2.4, 236.1, -2.4], [1751.967529296875, 273.5357666015625, 2050.640869140625, 1095.34912109375, 39, 0.9291390180587769, 'E:\\gitDown2\\ptz-yolo\\image_save\\20251030_154342-20251030_154357.jpg', 228.1, 4.8, 226.2, 4.8, 226.2, -0.3, 228.0, -0.3], [866.59423828125, 891.6839599609375, 1169.2200927734375, 1430.3289794921875, 39, 0.9215304851531982, 'E:\\gitDown2\\ptz-yolo\\image_save\\20251030_154342-20251030_154357.jpg', 233.6, 0.9, 231.7, 0.9, 231.7, -2.4, 233.6, -2.4], [50.11944580078125, 2.05242919921875, 351.125244140625, 656.2781982421875, 39, 0.9164279103279114, 'E:\\gitDown2\\ptz-yolo\\image_save\\20251030_154342-20251030_154357.jpg', 238.6, 6.5, 236.8, 6.5, 236.8, 2.4, 238.7, 2.4], [24.625030517578125, 974.4990234375, 268.814208984375, 1432.595458984375, 39, 0.8961594700813293, 'E:\\gitDown2\\ptz-yolo\\image_save\\20251030_154342-20251030_154357.jpg', 238.8, 0.4, 237.3, 0.4, 237.3, -2.4, 238.8, -2.4], [2475.70166015625, 1026.049072265625, 2558.89599609375, 1431.865478515625, 39, 0.7671513557434082, 'E:\\gitDown2\\ptz-yolo\\image_save\\20251030_154342-20251030_154357.jpg', 223.5, 0.1, 223.0, 0.1, 223.0, -2.4, 223.5, -2.4], [0.7381439208984375, 110.80548095703125, 166.04547119140625, 642.4661865234375, 39, 0.7202818393707275, 'E:\\gitDown2\\ptz-yolo\\image_save\\20251030_154342-20251030_154357.jpg', 238.9, 5.8, 237.9, 5.8, 237.9, 2.5, 239.0, 2.5]]

    all_targets = [[233.52891540527344, 498.5086669921875, 481.01708984375, 1244.2637939453125, 39, 0.9283356666564941, 'E:\\gitDown2\\ptz-yolo\\image_save\\20251031_163245-20251031_163249.jpg', 341.8, 0.4, 340.2, 0.4, 340.2, -4.4, 341.8, -4.4], [1923.27783203125, 446.9820556640625, 2200.15234375, 1131.905029296875, 39, 0.9225516319274902, 'E:\\gitDown2\\ptz-yolo\\image_save\\20251031_163245-20251031_163249.jpg', 330.8, 0.8, 329.0, 0.8, 329.0, -3.7, 330.8, -3.7], [2073.3642578125, 945.3265380859375, 2356.53369140625, 1431.9151611328125, 39, 0.9224514365196228, 'E:\\gitDown2\\ptz-yolo\\image_save\\20251031_163245-20251031_163252.jpg', 330.8, 0.5, 329.0, 0.6, 329.0, -2.6, 330.8, -2.6], [331.14080810546875, 1.791748046875, 592.0314331054688, 671.873046875, 39, 0.9157952070236206, 'E:\\gitDown2\\ptz-yolo\\image_save\\20251031_163245-20251031_163252.jpg', 342.2, 6.7, 340.5, 6.7, 340.5, 2.3, 342.2, 2.3], [377.039306640625, 998.951171875, 620.0977783203125, 1433.387451171875, 39, 0.9045571684837341, 'E:\\gitDown2\\ptz-yolo\\image_save\\20251031_163245-20251031_163252.jpg', 341.9, 0.2, 340.3, 0.2, 340.3, -2.6, 341.9, -2.6], [1640.239501953125, 460.74462890625, 2036.790283203125, 1433.0316162109375, 39, 0.9304695129394531, 'E:\\gitDown2\\ptz-yolo\\image_save\\20251031_163245-20251031_163254.jpg', 322.5, 1.8, 319.8, 1.8, 319.8, -4.9, 322.5, -4.9], [1063.9205322265625, 1.6043701171875, 1345.3297119140625, 726.36181640625, 39, 0.9203871488571167, 'E:\\gitDown2\\ptz-yolo\\image_save\\20251031_163245-20251031_163254.jpg', 326.5, 5.0, 324.5, 5.0, 324.5, -0.0, 326.5, -0.0], [418.92047119140625, 675.9776611328125, 678.6781616210938, 1321.2955322265625, 39, 0.9172195792198181, 'E:\\gitDown2\\ptz-yolo\\image_save\\20251031_163245-20251031_163254.jpg', 331.0, 0.3, 329.2, 0.3, 329.2, -4.2, 331.0, -4.1], [2099.5244140625, 533.208984375, 2450.2392578125, 1427.4892578125, 39, 0.9156073927879333, 'E:\\gitDown2\\ptz-yolo\\image_save\\20251031_163245-20251031_163254.jpg', 319.3, 1.3, 316.9, 1.3, 316.9, -4.9, 319.3, -4.9], [1438.695068359375, 486.7032470703125, 1707.53125, 1427.6937255859375, 39, 0.9121164083480835, 'E:\\gitDown2\\ptz-yolo\\image_save\\20251031_163245-20251031_163254.jpg', 323.9, 1.6, 322.0, 1.6, 322.0, -4.9, 323.9, -4.9], [1282.25390625, 544.1123046875, 1483.75634765625, 1407.846435546875, 39, 0.8878231048583984, 'E:\\gitDown2\\ptz-yolo\\image_save\\20251031_163245-20251031_163254.jpg', 325.0, 1.2, 323.6, 1.2, 323.6, -4.8, 325.0, -4.8], [1611.92578125, 365.591552734375, 2011.4560546875, 1428.57275390625, 39, 0.945935070514679, 'E:\\gitDown2\\ptz-yolo\\image_save\\20251031_163245-20251031_163256.jpg', 322.7, 2.5, 319.9, 2.5, 319.9, -4.9, 322.7, -4.9], [388.16796875, 581.512451171875, 649.594482421875, 1225.453125, 39, 0.9241147041320801, 'E:\\gitDown2\\ptz-yolo\\image_save\\20251031_163245-20251031_163256.jpg', 331.2, 1.0, 329.4, 1.0, 329.4, -3.5, 331.2, -3.5], [1253.49365234375, 451.4407958984375, 1457.45654296875, 1350.12451171875, 39, 0.8961400985717773, 'E:\\gitDown2\\ptz-yolo\\image_save\\20251031_163245-20251031_163256.jpg', 325.2, 1.9, 323.8, 1.9, 323.8, -4.4, 325.2, -4.4], [1409.23828125, 389.3337707519531, 1679.754638671875, 1406.658935546875, 39, 0.8958134055137634, 'E:\\gitDown2\\ptz-yolo\\image_save\\20251031_163245-20251031_163256.jpg', 324.1, 2.3, 322.2, 2.3, 322.2, -4.8, 324.1, -4.8], [2071.271484375, 438.7796630859375, 2422.52734375, 1388.2802734375, 39, 0.8849017024040222, 'E:\\gitDown2\\ptz-yolo\\image_save\\20251031_163245-20251031_163256.jpg', 319.5, 1.9, 317.1, 1.9, 317.1, -4.6, 319.5, -4.6], [1033.7198486328125, 1.66888427734375, 1317.5389404296875, 634.8234252929688, 39, 0.8201571106910706, 'E:\\gitDown2\\ptz-yolo\\image_save\\20251031_163245-20251031_163256.jpg', 326.7, 5.0, 324.7, 5.0, 324.7, 0.6, 326.7, 0.6], [313.5943603515625, 300.6671142578125, 644.752197265625, 1198.0462646484375, 39, 0.9389599561691284, 'E:\\gitDown2\\ptz-yolo\\image_save\\20251031_163245-20251031_163258.jpg', 322.0, 2.4, 319.3, 2.5, 319.3, -5.0, 322.0, -4.9], [1086.57080078125, 233.4520263671875, 1371.984130859375, 1153.15673828125, 39, 0.935024619102478, 'E:\\gitDown2\\ptz-yolo\\image_save\\20251031_163245-20251031_163258.jpg', 315.6, 3.0, 313.2, 3.0, 313.2, -4.6, 315.6, -4.6], [2065.994873046875, 400.856201171875, 2326.430419921875, 1113.360595703125, 39, 0.9216098189353943, 'E:\\gitDown2\\ptz-yolo\\image_save\\20251031_163245-20251031_163258.jpg', 307.5, 1.6, 305.4, 1.6, 305.4, -4.2, 307.5, -4.3], [137.81695556640625, 319.4954833984375, 371.80633544921875, 1172.6895751953125, 39, 0.9207776784896851, 'E:\\gitDown2\\ptz-yolo\\image_save\\20251031_163245-20251031_163258.jpg', 323.4, 2.3, 321.5, 2.3, 321.5, -4.7, 323.4, -4.7], [698.4000244140625, 369.2054138183594, 984.459716796875, 1164.9608154296875, 39, 0.8978576064109802, 'E:\\gitDown2\\ptz-yolo\\image_save\\20251031_163245-20251031_163258.jpg', 318.8, 1.9, 316.5, 1.9, 316.5, -4.7, 318.8, -4.7], [1765.286376953125, 308.4855651855469, 2022.950927734375, 1124.25439453125, 39, 0.8874913454055786, 'E:\\gitDown2\\ptz-yolo\\image_save\\20251031_163245-20251031_163258.jpg', 310.0, 2.4, 307.8, 2.4, 307.9, -4.3, 310.0, -4.4], [2.78558349609375, 365.0013427734375, 180.36306762695312, 1100.162353515625, 39, 0.8727098107337952, 'E:\\gitDown2\\ptz-yolo\\image_save\\20251031_163245-20251031_163258.jpg', 324.5, 1.9, 323.1, 1.9, 323.1, -4.1, 324.5, -4.1]]


    count_start_t = time.perf_counter_ns()
    print("---------开始球面去重计数算法--------")
    print("all_targets的个数:", len(all_targets), "--内容:", all_targets)
    labels, groups, stats = dedup_spherical_mutual_best_by_image(all_targets,0.7)
    count_end_t = time.perf_counter_ns()
    c_t = count_end_t - count_start_t
    print("球面计数算法完成！用时:" + str(c_t / 1000000000) + "-秒:")
    print("总目标数 =", stats["C"])
    print("按类计数 =", stats["per_class_count"])
    print("类别对应目标(字典): ", groups)

    debug_pairs_spherical(all_targets)
    save_crops_from_groups(groups, "E:\gitDown2\snapshot\demo2", "test4")
    # print(all_targets[4])
    # print(all_targets[20])
    # display_crops_from_detections([all_targets[4],all_targets[20]])

    plot_pt_quads_mlab(all_targets)

