"""裁剪自 ptz_capture_for_edge db927e2 的 snapshot_gsoa2_complex_geometry.py。

仅保留历史 Geometric 建模依赖；相机标定改从当前项目读取。
0.5 倍分层、去顶、极小框回退、平均双轴变焦均保留历史语义。
"""
import math
import numpy as np
from config.camera_config import CAMERA_CONFIG

def absoute_coordinate_test_invert(pos_now, c_x, c_y, viewing_angle_dict, pan_offset_value=0, tilt_offset_value=0, fov_w=2560, fov_h=1440, X=5.13, Y=2.89, f=5.35):
    f = X / 2 / math.tan(np.deg2rad(viewing_angle_dict['x'] / 2))
    x0_sensor = X / 2
    y0_sensor = Y / 2
    center_psycial = [x0_sensor, y0_sensor]
    r_test = {}
    pos_object = []
    center_coordinate = [c_x, c_y]
    object_psycial = [center_coordinate[0] * X / fov_w, center_coordinate[1] * Y / fov_h]
    temp = math.sqrt((object_psycial[1] - center_psycial[1]) ** 2 + f ** 2)
    temp1 = math.sin(math.atan((object_psycial[1] - center_psycial[1]) / f) + np.deg2rad(pos_now[1]))
    a1 = math.asin(math.sqrt((object_psycial[1] - center_psycial[1]) ** 2 + f ** 2) / math.sqrt((object_psycial[0] - center_psycial[0]) ** 2 + (object_psycial[1] - center_psycial[1]) ** 2 + f ** 2) * math.sin(math.atan((object_psycial[1] - center_psycial[1]) / f) + np.deg2rad(pos_now[1])))
    ac = a1 - np.deg2rad(pos_now[1])
    if object_psycial[0] - center_psycial[0] >= 0:
        bc = math.asin(math.sin(math.atan((object_psycial[0] - center_psycial[0]) / math.sqrt((object_psycial[1] - center_psycial[1]) ** 2 + f ** 2))) / math.cos(a1))
        bc_now = np.rad2deg(bc)
        pos_object.append(pos_now[0] - bc_now)
    else:
        bc = math.asin(math.sin(math.atan((center_psycial[0] - object_psycial[0]) / math.sqrt((object_psycial[1] - center_psycial[1]) ** 2 + f ** 2))) / math.cos(a1))
        bc_now = np.rad2deg(bc)
        pos_object.append(pos_now[0] + bc_now)
    ac_now = np.rad2deg(ac)
    if pos_now[1] - ac_now < -5:
        pos_object.append(-5)
    else:
        pos_object.append(pos_now[1] - ac_now)
    pos_object[0] = pos_object[0] + pan_offset_value
    pos_object[1] = pos_object[1] + tilt_offset_value
    if pos_object[1] < -5:
        pos_object[1] = -5
    pos_object[0] = np.round(pos_object[0], 1)
    pos_object[1] = np.round(pos_object[1], 1)
    return pos_object

def generate_sequence(x1, x2, y):
    sequence = np.round(np.arange(x1, x2 + y, y), 10)
    if len(sequence) == 0:
        return [x2]
    if sequence[-1] > x2:
        sequence = sequence[:-1]
    if sequence[-1] != x2:
        sequence = np.append(sequence, x2)
    return sequence

def inverse_translate_Z(z, viewing_angle_dict):
    viewing_angle_x = viewing_angle_dict['x']
    viewing_angle_y = viewing_angle_dict['y']
    kH1 = CAMERA_CONFIG['horizontal']['k1']
    kH2 = CAMERA_CONFIG['horizontal']['k2']
    kH3 = CAMERA_CONFIG['horizontal']['k3']
    kV1 = CAMERA_CONFIG['vertical']['k1']
    kV2 = CAMERA_CONFIG['vertical']['k2']
    kV3 = CAMERA_CONFIG['vertical']['k3']
    z = sdk_ztoonvif(z)
    FOVH_need = kH1 * np.exp(kH2 / (z + kH3))
    FOVV_need = kV1 * np.exp(kV2 / (z + kV3))
    original_h_half = np.deg2rad(viewing_angle_x) / 2
    original_v_half = np.deg2rad(viewing_angle_y) / 2
    tan_new_h_half = np.tan(np.deg2rad(FOVH_need) / 2)
    tan_new_v_half = np.tan(np.deg2rad(FOVV_need) / 2)
    length_ratio = tan_new_h_half / np.tan(original_h_half)
    height_ratio = tan_new_v_half / np.tan(original_v_half)
    length = int(np.round(2560 * length_ratio))
    height = int(np.round(1440 * height_ratio))
    return (length, height)

def onviftosdk_z(x):
    y = 22 * x + 1
    return y

def sdk_ztoonvif(y):
    x = (y - 1) / 22
    return x

def translate_Z(length, height, viewing_angle_dict):
    kH1 = CAMERA_CONFIG['horizontal']['k1']
    kH2 = CAMERA_CONFIG['horizontal']['k2']
    kH3 = CAMERA_CONFIG['horizontal']['k3']
    kV1 = CAMERA_CONFIG['vertical']['k1']
    kV2 = CAMERA_CONFIG['vertical']['k2']
    kV3 = CAMERA_CONFIG['vertical']['k3']
    FOVH_need = np.rad2deg(2 * np.arctan(length / 2560 * np.tan(np.deg2rad(viewing_angle_dict['x'] / 2))))
    FOVV_need = np.rad2deg(2 * np.arctan(height / 1440 * np.tan(np.deg2rad(viewing_angle_dict['y'] / 2))))
    z1 = kH2 / np.log(FOVH_need / kH1) - kH3
    z2 = kV2 / np.log(FOVV_need / kV1) - kV3
    z = (z1 + z2) / 2
    new_z = onviftosdk_z(z)
    return new_z

def polygon_area_and_centroid(vertices):
    x, y = (vertices[:, 0], vertices[:, 1])
    x_next, y_next = (np.roll(x, -1), np.roll(y, -1))
    double_area = np.sum(x * y_next - x_next * y)
    signed_area = 0.5 * double_area
    area = abs(signed_area)
    if area == 0:
        return (0, np.mean(x), np.mean(y))
    cx = np.sum((x + x_next) * (x * y_next - x_next * y)) / (6 * signed_area)
    cy = np.sum((y + y_next) * (x * y_next - x_next * y)) / (6 * signed_area)
    return (area, cx, cy)

def compute_prism_volume(A1, A2, z1, z2):
    return 1 / 3 * abs(A1 + A2 + np.sqrt(A1 * A2)) * abs(z2 - z1)

def compute_3d_centroid(slices):
    if len(slices) == 1:
        z, vertices = slices[0]
        A, Cx, Cy = polygon_area_and_centroid(np.array(vertices))
        return (Cx, Cy, z)
    total_volume = 0
    weighted_cx, weighted_cy, weighted_cz = (0, 0, 0)
    all_points = []
    for i in range(len(slices) - 1):
        z1, vertices1 = slices[i]
        z2, vertices2 = slices[i + 1]
        A1, Cx1, Cy1 = polygon_area_and_centroid(np.array(vertices1))
        A2, Cx2, Cy2 = polygon_area_and_centroid(np.array(vertices2))
        if A1 == 0 and A2 == 0:
            all_points.extend(vertices1)
            all_points.extend(vertices2)
            continue
        V = compute_prism_volume(A1, A2, z1, z2)
        total_volume += V
        dz = abs(z2 - z1)
        if A1 == 0:
            weight1, weight2 = (0, 1)
        elif A2 == 0:
            weight1, weight2 = (1, 0)
        else:
            weight1 = (A1 + np.sqrt(A1 * A2)) / (A1 + A2 + np.sqrt(A1 * A2))
            weight2 = 1 - weight1
        Cz = z1 * weight1 + z2 * weight2
        Cx = Cx1 * weight1 + Cx2 * weight2
        Cy = Cy1 * weight1 + Cy2 * weight2
        weighted_cx += V * Cx
        weighted_cy += V * Cy
        weighted_cz += V * Cz
        all_points.extend(vertices1)
        all_points.extend(vertices2)
    if total_volume == 0:
        all_points = np.array(all_points)
        return (np.mean(all_points[:, 0]), np.mean(all_points[:, 1]), np.mean([s[0] for s in slices]))
    return (weighted_cx / total_volume, weighted_cy / total_volume, weighted_cz / total_volume)

class Geometric:

    def __init__(self, g_index, pos_now, box, proportion, fov_w, fov_h, z_max, viewing_angle_dict, pan_offset_value, tilt_offset_value, shrink=0):
        self.g_index = g_index
        self.pos_now = pos_now
        self.is_shortest_neighborhood = False
        self.shortest_neighborhood1 = []
        self.shortest_neighborhood2 = []
        self.centroid = []
        self.function_expression = []
        self.bottom_vertex1 = []
        self.bottom_vertex2 = []
        self.bottom_vertex3 = []
        self.bottom_vertex4 = []
        self.bottom_vertex12 = []
        self.bottom_vertex23 = []
        self.bottom_vertex34 = []
        self.bottom_vertex41 = []
        self.hierarchical_point_set = []
        self.min_z = 0
        self.max_z = 0
        self.geometric_type = 0
        self.p_list = []
        box_w = box[2] - box[0]
        box_h = box[3] - box[1]
        box_area = box_w * box_h
        fov_area = fov_w * fov_h
        fov_aspect_ratio = fov_h / fov_w
        box_aspect_ratio = box_h / box_w
        now_p = box_area / fov_area
        self.access_point = []
        if now_p >= proportion:
            self.geometric_type = 0
        else:
            fov_max_area = box_area / proportion
            fov_max_w = (fov_max_area / fov_aspect_ratio) ** 0.5
            fov_max_h = fov_max_w * fov_aspect_ratio
            if fov_max_h < box_h or fov_max_w < box_w:
                if box_aspect_ratio > fov_aspect_ratio:
                    self.geometric_type = 4
                    fov_min_h = box_h
                    fov_min_w = fov_min_h / fov_aspect_ratio
                    fov_min_l_x1 = box[0]
                    fov_min_l_y1 = box[1]
                    fov_min_center_x2 = fov_min_l_x1 + fov_min_w / 2
                    fov_min_center_y2 = fov_min_l_y1 + fov_min_h / 2
                    fov_min_r_x2 = box[2]
                    fov_min_r_y2 = box[3]
                    fov_min_center_x1 = fov_min_r_x2 - fov_min_w / 2
                    fov_min_center_y1 = fov_min_r_y2 - fov_min_h / 2
                    z2 = translate_Z(fov_min_w, fov_min_h, viewing_angle_dict)
                    if z2 > z_max or z2 < 0:
                        z2 = z_max
                    if z2 > 1:
                        self.geometric_type = 1
                        z1 = z2 - 1
                        self.min_z = z1
                        zs = generate_sequence(z1, z2, 0.5)
                        for z in zs:
                            l, h = inverse_translate_Z(z, viewing_angle_dict)
                            l_h = l / 2
                            h_h = h / 2
                            f_c_x1 = box[2] - l_h
                            f_c_y1 = box[3] - h_h
                            f_c_x2 = box[0] + l_h
                            f_c_y2 = box[1] + h_h
                            f_c_h_x = (f_c_x1 + f_c_x2) / 2
                            f_c_h_y = (f_c_y1 + f_c_y2) / 2
                            pt1 = absoute_coordinate_test_invert(pos_now, f_c_x1, f_c_y1, viewing_angle_dict, pan_offset_value, tilt_offset_value)
                            pt2 = absoute_coordinate_test_invert(pos_now, f_c_x2, f_c_y1, viewing_angle_dict, pan_offset_value, tilt_offset_value)
                            pt3 = absoute_coordinate_test_invert(pos_now, f_c_x2, f_c_y2, viewing_angle_dict, pan_offset_value, tilt_offset_value)
                            pt4 = absoute_coordinate_test_invert(pos_now, f_c_x1, f_c_y2, viewing_angle_dict, pan_offset_value, tilt_offset_value)
                            pt12 = absoute_coordinate_test_invert(pos_now, f_c_h_x, f_c_y1, viewing_angle_dict, pan_offset_value, tilt_offset_value)
                            pt23 = absoute_coordinate_test_invert(pos_now, f_c_x2, f_c_h_y, viewing_angle_dict, pan_offset_value, tilt_offset_value)
                            pt34 = absoute_coordinate_test_invert(pos_now, f_c_h_x, f_c_y2, viewing_angle_dict, pan_offset_value, tilt_offset_value)
                            pt41 = absoute_coordinate_test_invert(pos_now, f_c_x1, f_c_h_y, viewing_angle_dict, pan_offset_value, tilt_offset_value)
                            h_ps = [pt1, pt12, pt2, pt23, pt3, pt34, pt4, pt41]
                            if shrink > 0:
                                self.shrink_towards_center(h_ps, shrink)
                            n_hps = [z, h_ps]
                            self.hierarchical_point_set.append(n_hps)
                        self.centroid = compute_3d_centroid(self.hierarchical_point_set)
                    else:
                        pt = absoute_coordinate_test_invert(pos_now, fov_min_center_x1, fov_min_center_y1, viewing_angle_dict, pan_offset_value, tilt_offset_value)
                        self.top_vertex1 = [pt[0], pt[1], z2]
                        pt = absoute_coordinate_test_invert(pos_now, fov_min_center_x2, fov_min_center_y2, viewing_angle_dict, pan_offset_value, tilt_offset_value)
                        self.top_vertex2 = [pt[0], pt[1], z2]
                        self.bottom_vertex1 = [0, 0, 0]
                        self.bottom_vertex2 = [0, 0, 0]
                        self.bottom_vertex3 = [0, 0, 0]
                        self.bottom_vertex4 = [0, 0, 0]
                        self.centroid = [(self.top_vertex1[0] + self.top_vertex2[0]) / 2, (self.top_vertex1[1] + self.top_vertex2[1]) / 2, z2]
                elif box_aspect_ratio < fov_aspect_ratio:
                    self.geometric_type = 5
                    fov_min_w = box_w
                    fov_min_h = fov_min_w * fov_aspect_ratio
                    fov_min_t_x1 = box[0]
                    fov_min_t_y1 = box[1]
                    fov_min_center_x2 = fov_min_t_x1 + fov_min_w / 2
                    fov_min_center_y2 = fov_min_t_y1 + fov_min_h / 2
                    fov_min_b_x2 = box[2]
                    fov_min_b_y2 = box[3]
                    fov_min_center_x1 = fov_min_b_x2 - fov_min_w / 2
                    fov_min_center_y1 = fov_min_b_y2 - fov_min_h / 2
                    z2 = translate_Z(fov_min_w, fov_min_h, viewing_angle_dict)
                    if z2 > z_max or z2 < 0:
                        z2 = z_max
                    if z2 > 1:
                        self.geometric_type = 1
                        z1 = z2 - 1
                        self.min_z = z1
                        zs = generate_sequence(z1, z2, 0.5)
                        for z in zs:
                            l, h = inverse_translate_Z(z, viewing_angle_dict)
                            l_h = l / 2
                            h_h = h / 2
                            f_c_x1 = box[2] - l_h
                            f_c_y1 = box[3] - h_h
                            f_c_x2 = box[0] + l_h
                            f_c_y2 = box[1] + h_h
                            f_c_h_x = (f_c_x1 + f_c_x2) / 2
                            f_c_h_y = (f_c_y1 + f_c_y2) / 2
                            pt1 = absoute_coordinate_test_invert(pos_now, f_c_x1, f_c_y1, viewing_angle_dict, pan_offset_value, tilt_offset_value)
                            pt2 = absoute_coordinate_test_invert(pos_now, f_c_x2, f_c_y1, viewing_angle_dict, pan_offset_value, tilt_offset_value)
                            pt3 = absoute_coordinate_test_invert(pos_now, f_c_x2, f_c_y2, viewing_angle_dict, pan_offset_value, tilt_offset_value)
                            pt4 = absoute_coordinate_test_invert(pos_now, f_c_x1, f_c_y2, viewing_angle_dict, pan_offset_value, tilt_offset_value)
                            pt12 = absoute_coordinate_test_invert(pos_now, f_c_h_x, f_c_y1, viewing_angle_dict, pan_offset_value, tilt_offset_value)
                            pt23 = absoute_coordinate_test_invert(pos_now, f_c_x2, f_c_h_y, viewing_angle_dict, pan_offset_value, tilt_offset_value)
                            pt34 = absoute_coordinate_test_invert(pos_now, f_c_h_x, f_c_y2, viewing_angle_dict, pan_offset_value, tilt_offset_value)
                            pt41 = absoute_coordinate_test_invert(pos_now, f_c_x1, f_c_h_y, viewing_angle_dict, pan_offset_value, tilt_offset_value)
                            h_ps = [pt1, pt12, pt2, pt23, pt3, pt34, pt4, pt41]
                            if shrink > 0:
                                self.shrink_towards_center(h_ps, shrink)
                            n_hps = [z, h_ps]
                            self.hierarchical_point_set.append(n_hps)
                        self.centroid = compute_3d_centroid(self.hierarchical_point_set)
                    else:
                        pt1 = absoute_coordinate_test_invert(pos_now, fov_min_center_x1, fov_min_center_y1, viewing_angle_dict, pan_offset_value, tilt_offset_value)
                        pt2 = absoute_coordinate_test_invert(pos_now, fov_min_center_x2, fov_min_center_y2, viewing_angle_dict, pan_offset_value, tilt_offset_value)
                        self.top_vertex1 = [pt1[0], pt1[1], z2]
                        self.top_vertex2 = [pt2[0], pt2[1], z2]
                        self.bottom_vertex1 = [0, 0, 0]
                        self.bottom_vertex2 = [0, 0, 0]
                        self.bottom_vertex3 = [0, 0, 0]
                        self.bottom_vertex4 = [0, 0, 0]
                        self.centroid = [(self.top_vertex1[0] + self.top_vertex2[0]) / 2, (self.top_vertex1[1] + self.top_vertex2[1]) / 2, z2]
            else:
                self.geometric_type = 1
                p = 0
                z1 = translate_Z(fov_max_w, fov_max_h, viewing_angle_dict)
                if z1 < 0 or z1 > z_max:
                    z1 = z_max
                z2 = 0
                if box_aspect_ratio > fov_aspect_ratio:
                    p = 0
                    fov_min_h = box_h
                    fov_min_w = fov_min_h / fov_aspect_ratio
                    z2 = translate_Z(fov_min_w, fov_min_h, viewing_angle_dict)
                elif box_aspect_ratio < fov_aspect_ratio:
                    p = 1
                    fov_min_w = box_w
                    fov_min_h = fov_min_w * fov_aspect_ratio
                    z2 = translate_Z(fov_min_w, fov_min_h, viewing_angle_dict)
                else:
                    p = 2
                    fov_min_w = box_w
                    fov_min_h = box_h
                    z2 = translate_Z(box_w, box_h, viewing_angle_dict)
                if z2 < 0 or z2 > z_max:
                    z2 = z_max
                if z2 == z1 == z_max:
                    z1 = z2 - 1
                self.min_z = z1
                self.max_z = z2
                if z2 - z1 > 0.5:
                    z2 = z2 - 0.5
                zs = generate_sequence(z1, z2, 0.5)
                for i, z in enumerate(zs):
                    l, h = inverse_translate_Z(z, viewing_angle_dict)
                    l_h = l / 2
                    h_h = h / 2
                    f_c_x1 = box[2] - l_h
                    f_c_y1 = box[3] - h_h
                    f_c_x2 = box[0] + l_h
                    f_c_y2 = box[1] + h_h
                    f_c_h_x = (f_c_x1 + f_c_x2) / 2
                    f_c_h_y = (f_c_y1 + f_c_y2) / 2
                    pt1 = absoute_coordinate_test_invert(pos_now, f_c_x1, f_c_y1, viewing_angle_dict, pan_offset_value, tilt_offset_value)
                    pt2 = absoute_coordinate_test_invert(pos_now, f_c_x2, f_c_y1, viewing_angle_dict, pan_offset_value, tilt_offset_value)
                    pt3 = absoute_coordinate_test_invert(pos_now, f_c_x2, f_c_y2, viewing_angle_dict, pan_offset_value, tilt_offset_value)
                    pt4 = absoute_coordinate_test_invert(pos_now, f_c_x1, f_c_y2, viewing_angle_dict, pan_offset_value, tilt_offset_value)
                    pt12 = absoute_coordinate_test_invert(pos_now, f_c_h_x, f_c_y1, viewing_angle_dict, pan_offset_value, tilt_offset_value)
                    pt23 = absoute_coordinate_test_invert(pos_now, f_c_x2, f_c_h_y, viewing_angle_dict, pan_offset_value, tilt_offset_value)
                    pt34 = absoute_coordinate_test_invert(pos_now, f_c_h_x, f_c_y2, viewing_angle_dict, pan_offset_value, tilt_offset_value)
                    pt41 = absoute_coordinate_test_invert(pos_now, f_c_x1, f_c_h_y, viewing_angle_dict, pan_offset_value, tilt_offset_value)
                    h_ps = [pt1, pt12, pt2, pt23, pt3, pt34, pt4, pt41]
                    if shrink > 0:
                        self.shrink_towards_center(h_ps, shrink)
                    n_hps = [z, h_ps]
                    self.hierarchical_point_set.append(n_hps)
                self.centroid = compute_3d_centroid(self.hierarchical_point_set)

    def shrink_towards_center(self, vs, factor=0):
        if factor == 0:
            return
        else:
            '\n            缩进底面\n            '
            center = [(vs[0][0] + vs[1][0] + vs[2][0] + vs[3][0] + vs[4][0] + vs[5][0] + vs[6][0] + vs[7][0]) / 8.0, (vs[0][1] + vs[1][1] + vs[2][1] + vs[3][1] + vs[4][1] + vs[5][1] + vs[6][1] + vs[7][1]) / 8.0]
            vs[0] = [center[i] + (vs[0][i] - center[i]) * (1 - factor) for i in range(2)]
            vs[1] = [center[i] + (vs[1][i] - center[i]) * (1 - factor) for i in range(2)]
            vs[2] = [center[i] + (vs[2][i] - center[i]) * (1 - factor) for i in range(2)]
            vs[3] = [center[i] + (vs[3][i] - center[i]) * (1 - factor) for i in range(2)]
            vs[4] = [center[i] + (vs[4][i] - center[i]) * (1 - factor) for i in range(2)]
            vs[5] = [center[i] + (vs[5][i] - center[i]) * (1 - factor) for i in range(2)]
            vs[6] = [center[i] + (vs[6][i] - center[i]) * (1 - factor) for i in range(2)]
            vs[7] = [center[i] + (vs[7][i] - center[i]) * (1 - factor) for i in range(2)]

def scale_box(box, scale_factor, img_width, img_height):
    x1, y1, x2, y2 = box
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    width = x2 - x1
    height = y2 - y1
    max_scale_x = min(cx / (width / 2), (img_width - cx) / (width / 2))
    max_scale_y = min(cy / (height / 2), (img_height - cy) / (height / 2))
    max_scale = min(max_scale_x, max_scale_y)
    if scale_factor > max_scale:
        scale_factor = max_scale
    new_width = width * scale_factor
    new_height = height * scale_factor
    new_x1 = max(0, cx - new_width / 2)
    new_y1 = max(0, cy - new_height / 2)
    new_x2 = min(img_width, cx + new_width / 2)
    new_y2 = min(img_height, cy + new_height / 2)
    return [new_x1, new_y1, new_x2, new_y2]
