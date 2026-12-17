import datetime
import config.logger_config
import time
from collections import deque

import numpy as np

from config.logger_config import get_logger
from device_driver.new_device_instance import *
from base_service import getpos_sdk
from base_service.getpos_sdk import pos_sdk
# from device_driver.HCNetSDK import NET_DVR_FOCUSMODE_CFG
from device_driver.device_init import Device
from device_driver.HCNetSDK import *
from ctypes import *
import ctypes
from base_service.getpos_onvif import *
import math
from utils.snapshot_gsoa2_complex_geometry import snapshot_gsoa, snapshot_base, snapshot_gsoa_new, Logger

# 在调用DLL函数时，None、int、bytes、str是python中仅有的可直接作为函数参数的原生对象。当函数参数为NULL指针时，可以传递None为参数；当函数参数是一个包含数据的内存块指针（char*或wchar_t*）时，可以传递bytes或str为参数；当函数参数为系统平台默认int类型时，可以传递int为参数（为适应c数据类型其值将被部分屏蔽）。

device = get_device()

logger = get_logger()


class NET_DVR_LLI_PARAM(ctypes.Structure):
    """
    经纬度参数
    """
    _fields_ = [
        ("fSec", ctypes.c_float),  # 秒,[0.000000,60.000000]
        ("byDegree", ctypes.c_byte),  # 度:[0,90]纬度,[0,180]经度
        ("byMinute", ctypes.c_byte),  # 分,[0,59]
        ("byRes", ctypes.c_byte * 6)  # 保留字节
    ]


LPNET_DVR_LLI_PARAM = POINTER(NET_DVR_LLI_PARAM)


class NET_DVR_PTZPOS_PARAM(ctypes.Structure):
    """
    云台坐标参数
    """
    _fields_ = [
        ("fPanPos", ctypes.c_float),  # 水平角度,单位:度
        ("fTiltPos", ctypes.c_float),  # 垂直角度,单位:度
        ("fZoomPos", ctypes.c_float),  # 变焦值,单位:倍
        ("byRes", ctypes.c_byte * 16)  # 保留字节
    ]


LPNET_DVR_PTZPOS_PARAM = POINTER(NET_DVR_PTZPOS_PARAM)


class NET_DVR_SENSOR_PARAM(ctypes.Structure):
    """
    Sensor 参数
    """
    _fields_ = [
        ("bySensorType", ctypes.c_byte),  # Sensor 类型: 0-CCD, 1-CMOS
        ("byRes", ctypes.c_byte * 31),  # 保留字节
        ("fHorWidth", ctypes.c_float),  # 水平宽度,单位:cm * 10000
        ("fVerWidth", ctypes.c_float),  # 垂直宽度,单位:cm * 10000
        ("fFold", ctypes.c_float)  # 放大倍数,当 zoom=1 时的实际倍数 * 100
    ]


LPNET_DVR_SENSOR_PARAM = POINTER(NET_DVR_SENSOR_PARAM)


class NET_PTZ_INFO(ctypes.Structure):
    """
    云台信息
    """
    _fields_ = [
        ("fPan", ctypes.c_float),  # 水平角度,单位:度
        ("fTilt", ctypes.c_float),  # 垂直角度,单位:度
        ("fZoom", ctypes.c_float),  # 变焦值,单位:倍
        ("dwFocus", ctypes.c_ulong),  # 焦距,范围:0-100000,单位:未知
        ("byRes", ctypes.c_byte * 4)  # 保留字节
    ]


LPNET_PTZ_INFO = POINTER(NET_PTZ_INFO)


class NET_DVR_GIS_INFO(ctypes.Structure):
    """
    GIS 信息
    """
    _fields_ = [
        ("dwSize", ctypes.c_ulong),  # 结构体大小
        ("fAzimuth", ctypes.c_float),  # 方位角[0.00度,360.00度)
        ("fHorizontalValue", ctypes.c_float),  # 水平视场角
        ("fVerticalValue", ctypes.c_float),  # 垂直视场角
        ("fVisibleRadius", ctypes.c_float),  # 可见半径
        ("fMaxViewRadius", ctypes.c_float),  # 最大可视距离,0表示无限
        ("byLatitudeType", ctypes.c_byte),  # 纬度类型,0-度分秒,1-小数度
        ("byLongitudeType", ctypes.c_byte),  # 经度类型,0-度分秒,1-小数度
        ("byPTZPosExEnable", ctypes.c_byte),  # PTZ 位置信息标识,0~使用 struPtzPos,1~使用 struPtzPosEx
        ("byRes1", ctypes.c_byte),  # 保留字节
        ("struLatitude", NET_DVR_LLI_PARAM),  # 纬度
        ("struLongitude", NET_DVR_LLI_PARAM),  # 经度
        ("struPtzPos", NET_DVR_PTZPOS_PARAM),  # PTZ 位置
        ("struSensorParam", NET_DVR_SENSOR_PARAM),  # Sensor 参数
        ("struPtzPosEx", NET_PTZ_INFO),  # PTZ 扩展信息(当 byPTZPosExEnable 为 1 时使用)
        ("fMinHorizontalValue", ctypes.c_float),  # 水平视场角最小值(0.0-360.00)
        ("fMaxHorizontalValue", ctypes.c_float),  # 水平视场角最大值(0.0-360.00)
        ("fMinVerticalValue", ctypes.c_float),  # 垂直视场角最小值(0.0-360.00)
        ("fMaxVerticalValue", ctypes.c_float),  # 垂直视场角最大值(0.0-360.00)
        ("byRes", ctypes.c_byte * 220)  # 保留字节
    ]


LPNET_DVR_GIS_INFO = POINTER(NET_DVR_GIS_INFO)


class NET_DVR_STD_CONFIG(ctypes.Structure):
    _fields_ = [
        ("lpCondBuffer", ctypes.c_void_p),  # [in] 条件缓冲区(可选项),可以为NULL
        ("dwCondSize", ctypes.c_ulong),  # [in] lpCondBuffer 的大小
        ("lpInBuffer", ctypes.c_void_p),  # [in] 输入缓冲区(可选项),可以为NULL或非NULL
        ("dwInSize", ctypes.c_ulong),  # [in] lpInBuffer 的大小
        ("lpOutBuffer", ctypes.c_void_p),  # [out] 输出缓冲区(可选项),可以为NULL或非NULL
        ("dwOutSize", ctypes.c_ulong),  # [in] lpOutBuffer 的大小
        ("lpStatusBuffer", ctypes.c_void_p),  # [out] 状态缓冲区(XML格式),可以为NULL或非NULL
        ("dwStatusSize", ctypes.c_ulong),  # [in] lpStatusBuffer 的大小
        ("lpXmlBuffer", ctypes.c_void_p),  # [in/out] 当 byDataType = 1 时使用,xml 格式的数据
        ("dwXmlSize", ctypes.c_ulong),  # [in/out] lpXmlBuffer 的大小,可以在函数调用时修改实际的大小
        ("byDataType", ctypes.c_byte),  # [in] 数据类型/格式,0-使用 lpInBuffer/lpOutBuffer,1-使用 XML 格式 lpXmlBuffer
        ("byRes", ctypes.c_byte * 23)  # [in] 保留字节
    ]


LPNET_DVR_STD_CONFIG = POINTER(NET_DVR_STD_CONFIG)

# # 设置 NET_DVR_GetSTDConfig 的参数
# gis_info = NET_DVR_GIS_INFO()
# gis_info.dwSize = ctypes.sizeof(gis_info)
# get_STD_info = NET_DVR_STD_CONFIG()
# # get_STD_info.lpOutBuffer = byref(gis_info)
# get_STD_info.lpOutBuffer = ctypes.cast(ctypes.pointer(gis_info), ctypes.c_void_p)
# get_STD_info.dwOutSize = ctypes.sizeof(gis_info)
# get_STD_info.lpCondBuffer = ctypes.c_void_p(1)
# get_STD_info.dwCondSize = 4
# lpBytesReturned = ctypes.c_uint32()
#
# # 调用 NET_DVR_GetSTDConfig 函数
# if not device.Objdll.NET_DVR_GetSTDConfig(c_long(device.lUserID), 3711, 0, get_STD_info, sizeof(get_STD_info),
#                                           ctypes.byref(lpBytesReturned)):
#     print(f"Error: {device.Objdll.NET_DVR_GetLastError()}")
# else:
#     # 获取到 gis_info 结构体中的数据
#     print(f"fLongitude: {gis_info.fHorizontalValue}")
#     print(f"fLatitude: {gis_info.fVerticalValue}")
iUserID = c_long(device.lUserID)


# 这个是寻找绝对坐标值的方法,这个没问题
def getGisInfo():
    # 创建 NET_DVR_STD_CONFIG 实例并设置其字段
    std_cfg = NET_DVR_STD_CONFIG()
    std_cfg.dwSize = sizeof(std_cfg)
    lchannel = c_int(1)
    std_cfg.lpCondBuffer = cast(byref(lchannel), c_void_p)
    std_cfg.dwCondSize = sizeof(lchannel)

    # 创建 NET_DVR_GIS_INFO 实例并获取其指针
    gis_info = NET_DVR_GIS_INFO()
    std_cfg.lpOutBuffer = cast(byref(gis_info), c_void_p)
    std_cfg.dwOutSize = sizeof(gis_info)

    # 调用 API 函数
    result = device.Objdll.NET_DVR_GetSTDConfig(iUserID, 3711, byref(std_cfg))

    if result is False:  # 假设错误码为非0值表示失败
        print(f"查询GIS信息失败，错误码：{device.Objdll.NET_DVR_GetLastError()}")
    # else:
    #     print("查询GIS成功\n")
    # print(f"fLongitude: {gis_info.fHorizontalValue}")  # 这个可以 当前视场角
    # print(f"fLatitude: {gis_info.fVerticalValue}")  # 这个可以 当前视场角
    # print(f"fLatitude: {gis_info.struPtzPos.fPanPos}")  # 这个可以输出 PTZ坐标值
    viewing_angle_dict = {'x': gis_info.fHorizontalValue,
                          'y': gis_info.fVerticalValue}
    return viewing_angle_dict


def get_pos_sdk():
    dw_returned = ctypes.c_uint16(0)
    # 创建一个PTZ的结构体
    ptzpos = NET_DVR_PTZPOS()

    res = device.Objdll.NET_DVR_GetDVRConfig(device.lUserID, NET_DVR_GET_PTZPOS, 1, byref(ptzpos), 255,
                                             byref(dw_returned))
    if not res:
        print('获取PTZ坐标信息失败')
        return None
    else:
        return ptzpos


def HexToDecMa(x):
    # 十进制转换为十六进制
    x = int(hex(x)[2:].upper()) / 10
    return x


def pos_sdk():
    dw_returned = ctypes.c_uint16(0)
    # 创建一个PTZ的结构体
    ptzpos = NET_DVR_PTZPOS()

    res = device.Objdll.NET_DVR_GetDVRConfig(device.lUserID, NET_DVR_GET_PTZPOS, 1, byref(ptzpos), 255,
                                             byref(dw_returned))
    if not res:
        print('获取PTZ坐标信息失败')

    TempPosture = [0, 0, 0]
    TempPosture[0] = HexToDecMa(ptzpos.wPanPos)
    TempPosture[1] = HexToDecMa(ptzpos.wTiltPos)
    TempPosture[2] = HexToDecMa(ptzpos.wZoomPos)
    if TempPosture[1] > 90.0:
        TempPosture[1] = TempPosture[1] - 360.0
    # print("此时P的角度为：" + str(TempPosture[0]))
    # print("此时T的角度为：" + str(TempPosture[1]))
    # print("此时Z的角度为：" + str(TempPosture[2]))
    lst = [round(x, 1) for x in TempPosture]
    # print("**************", lst)
    return lst


def getGisInfo_ptz():
    # 创建 NET_DVR_STD_CONFIG 实例并设置其字段
    std_cfg = NET_DVR_STD_CONFIG()
    std_cfg.dwSize = sizeof(std_cfg)
    lchannel = c_int(1)
    std_cfg.lpCondBuffer = cast(byref(lchannel), c_void_p)
    std_cfg.dwCondSize = sizeof(lchannel)

    # 创建 NET_DVR_GIS_INFO 实例并获取其指针
    gis_info = NET_DVR_GIS_INFO()
    std_cfg.lpOutBuffer = cast(byref(gis_info), c_void_p)
    std_cfg.dwOutSize = sizeof(gis_info)

    # 调用 API 函数
    result = device.Objdll.NET_DVR_GetSTDConfig(iUserID, 3711, byref(std_cfg))

    if result is False:  # 假设错误码为非0值表示失败
        print(f"查询GIS信息失败，错误码：{device.Objdll.NET_DVR_GetLastError()}")
    # else:
    #     print("查询GIS成功\n")
    # print(f"fLongitude: {gis_info.fHorizontalValue}")  # 这个可以 当前视场角
    # print(f"fLatitude: {gis_info.fVerticalValue}")  # 这个可以 当前视场角
    # print(f"fLatitude: {gis_info.struPtzPos.fPanPos}")  # 这个可以输出 PTZ坐标值
    pos = [gis_info.struPtzPos.fPanPos, gis_info.struPtzPos.fTiltPos, gis_info.struPtzPos.fZoomPos]
    return pos


def absoute_coordinate(result_dict):
    viewing_angle_dict = getGisInfo()
    print(viewing_angle_dict)
    pos_now = pos_sdk()
    absoute_coordinate_dict = {}
    bound_coordinate_dict = {}
    pos_object = []
    H = 360
    L = 640
    for key, value in result_dict.items():
        absoute_coordinate_temp_list = []
        bound_coordinate_temp_list = []
        for i in range(len(value)):
            x0 = value[i][0]
            y0 = value[i][1]
            x1 = value[i][2]
            y1 = value[i][3]
            x0 = ((x0 * L) / 1000)
            y0 = ((y0 * H) / 1000)
            x1 = ((x1 * L) / 1000)
            y1 = ((y1 * H) / 1000)
            length = x1 - x0
            height = y1 - y0
            center_coordinate = [((x0 + x1) / 2), ((y0 + y1) / 2)]
            print("what center")
            print(center_coordinate)
            if center_coordinate[0] > (L / 2):
                delt_x = np.rad2deg(np.arctan(
                    (center_coordinate[0] - L / 2) / (L / 2) * np.tan(np.deg2rad(viewing_angle_dict['x'] / 2))))
                pos_object.append((pos_now[0] - delt_x))
            else:
                delt_x = np.rad2deg(
                    np.arctan(
                        (L / 2 - center_coordinate[0]) / (L / 2) * np.tan(np.deg2rad(viewing_angle_dict['x'] / 2))))
                pos_object.append((pos_now[0] + delt_x))
            if center_coordinate[1] > (H / 2):
                delt_y = np.rad2deg(
                    np.arctan(
                        (center_coordinate[1] - H / 2) / (H / 2) * np.tan(np.deg2rad(viewing_angle_dict['y'] / 2))))
                pos_object.append((pos_now[1] - delt_y))

            else:
                delt_y = np.rad2deg(
                    np.arctan(
                        (H / 2 - center_coordinate[1]) / (H / 2) * np.tan(np.deg2rad(viewing_angle_dict['y'] / 2))))
                pos_object.append((pos_now[1] + delt_y))
            print(delt_x)
            print(delt_y)
            # pos_object = [(pos_now[0] - delt_x), (pos_now[1] - delt_y), pos_now[2]]
            pos_object.append(pos_now[2])
            if pos_object[1] <= -5:
                pos_object[1] = -5
                # bound_coordinate_temp_list.append([0, 1, 0])
                # center_coordinate[1] = 480 - (height / 2)
                # delt_y_res = np.rad2deg(
                #     np.arctan(
                #         (center_coordinate[1] - 480 / 2) / (480 / 2) * np.tan(np.deg2rad(viewing_angle_dict['y'] / 2))))
                #
                # pos_object[1] = pos_now[1] - delt_y_res
            else:
                bound_coordinate_temp_list.append([0, 0, 0])
            absoute_coordinate_temp_list.append(pos_object)
            print(absoute_coordinate_temp_list)
        absoute_coordinate_dict[key] = absoute_coordinate_temp_list
        bound_coordinate_dict[key] = bound_coordinate_temp_list
    print("okla")
    print(absoute_coordinate_dict)
    return absoute_coordinate_dict


# 存疑方法
def bound_center_y():
    viewing_angle_dict = getGisInfo()
    pos_now = getpos_sdk.pos_sdk()
    delt_y = pos_now[1] - (-5)
    H = 360
    y = (H / 2) * ((np.tan(np.deg2rad(delt_y)) / (np.tan(np.deg2rad(viewing_angle_dict['y'] / 2)))) + 1)
    return y


def bbox_center_true(result_dict, absoute_coordinate_dict):
    L = 640
    H = 360
    for key, value in result_dict.items():
        temp_list = []
        for i in range(len(value)):
            x0 = value[i][0]
            y0 = value[i][1]
            x1 = value[i][2]
            y1 = value[i][3]
            x0 = ((x0 * L) / 1000)
            y0 = ((y0 * H) / 1000)
            x1 = ((x1 * L) / 1000)
            y1 = ((y1 * H) / 1000)
            length = x1 - x0
            height = y1 - y0
            # x0 = (720 / 2) - (length / 2)
            # x1 = x0 + length
            # y0 = (480 / 2) - (height / 2)
            # y1 = y0 + height
            # bbox_object = [x0, y0, x1, y1]
            # temp_list.append(bbox_object)
            # draw_bbox_dict[key] = temp_list
            if absoute_coordinate_dict[key][i][1] == -5:
                y_center = bound_center_y()


def translate_z(L, H, result_dict, absoute_coordinate_dict):
    # L = 640
    # H = 360
    onvif_dict = {}
    for key, value in absoute_coordinate_dict.items():
        temp_list = []
        for i in range(len(value)):
            temp_list.append(sdktoonvif(value[i]))
        onvif_dict[key] = temp_list
    import camera_config.camera_config
    kH1 = camera_config.camera_config.CAMERA_CONFIG['horizontal']['k1']
    kH2 = camera_config.camera_config.CAMERA_CONFIG['horizontal']['k2']
    kH3 = camera_config.camera_config.CAMERA_CONFIG['horizontal']['k3']
    kV1 = camera_config.camera_config.CAMERA_CONFIG['vertical']['k1']
    kV2 = camera_config.camera_config.CAMERA_CONFIG['vertical']['k2']
    kV3 = camera_config.camera_config.CAMERA_CONFIG['vertical']['k3']
    viewing_angle_dict = getGisInfo()
    pos_now = getpos_sdk.pos_sdk()
    for key, value in result_dict.items():
        # temp_list = []
        for i in range(len(value)):
            x0 = value[i][0]
            y0 = value[i][1]
            x1 = value[i][2]
            y1 = value[i][3]
            x0 = ((x0 * L) / 1000)
            y0 = ((y0 * H) / 1000)
            x1 = ((x1 * L) / 1000)
            y1 = ((y1 * H) / 1000)
            length = x1 - x0
            height = y1 - y0
            print("让我看老框值")
            print(length)
            print(height)
            # 问题所在
            if absoute_coordinate_dict[key][i][1] == -5:
                y_center = bound_center_y()
                print("让我看看新的y中心点")
                print(y_center)
                height_new = 2 * (H - y_center)
                length_new = (length / height) * height_new
                print("让我看看新的框值")
                print(length_new)
                print(height_new)
                FOVH_need = np.rad2deg(
                    2 * np.arctan((length / length_new) * np.tan(np.deg2rad((viewing_angle_dict['x']) / 2))))
                FOVV_need = np.rad2deg(
                    2 * np.arctan((height / height_new) * np.tan(np.deg2rad((viewing_angle_dict['y']) / 2))))
                print("让我看看视场角")
                print(FOVH_need)
                print(FOVV_need)
                z1 = (kH2 / (math.log(FOVH_need / kH1))) - kH3
                z2 = (kV2 / (math.log(FOVV_need / kV1))) - kV3
                z = (z1 + z2) / 2
                onvif_dict[key][i][2] = z
                print("让我瞧瞧z")
                print(z1)
                print(z2)
                print(z)
            else:
                if (length / height) >= (L / H):
                    length_new = L
                    height_new = (height / length) * length_new
                    print("让我看看新的框值")
                    print(length_new)
                    print(height_new)
                    FOVH_need = np.rad2deg(
                        2 * np.arctan((length / length_new) * np.tan(np.deg2rad((viewing_angle_dict['x']) / 2))))
                    FOVV_need = np.rad2deg(
                        2 * np.arctan((height / height_new) * np.tan(np.deg2rad((viewing_angle_dict['y']) / 2))))
                    print("让我看看视场角")
                    print(FOVH_need)
                    print(FOVV_need)
                    z1 = (kH2 / (np.log(FOVH_need / kH1))) - kH3
                    z2 = (kV2 / (np.log(FOVV_need / kV1))) - kV3
                    z = (z1 + z2) / 2
                    onvif_dict[key][i][2] = z
                    print("让我瞧瞧z")
                    print(z1)
                    print(z2)
                    print(z)
                else:
                    height_new = H
                    length_new = (length / height) * height_new
                    print("让我看看新的框值")
                    print(length_new)
                    print(height_new)
                    FOVH_need = np.rad2deg(
                        2 * np.arctan((length / length_new) * np.tan(np.deg2rad((viewing_angle_dict['x']) / 2))))
                    FOVV_need = np.rad2deg(
                        2 * np.arctan((height / height_new) * np.tan(np.deg2rad((viewing_angle_dict['y']) / 2))))
                    print("让我看看视场角")
                    print(FOVH_need)
                    print(FOVV_need)
                    z1 = (kH2 / (np.log(FOVH_need / kH1))) - kH3
                    z2 = (kV2 / (np.log(FOVV_need / kV1))) - kV3
                    z = (z1 + z2) / 2
                    onvif_dict[key][i][2] = z
                    print("让我瞧瞧z")
                    print(z1)
                    print(z2)
                    print(z)
    return onvif_dict


def translate_z_new(result_dict, absoute_coordinate_dict):
    onvif_dict = {}
    for key, value in absoute_coordinate_dict.items():
        temp_list = []
        for i in range(len(value)):
            temp_list.append(sdktoonvif(value[i]))
        onvif_dict[key] = temp_list
    import camera_config.camera_config
    kH1 = camera_config.camera_config.CAMERA_CONFIG['horizontal']['k1']
    kH2 = camera_config.camera_config.CAMERA_CONFIG['horizontal']['k2']
    kH3 = camera_config.camera_config.CAMERA_CONFIG['horizontal']['k3']
    kV1 = camera_config.camera_config.CAMERA_CONFIG['vertical']['k1']
    kV2 = camera_config.camera_config.CAMERA_CONFIG['vertical']['k2']
    kV3 = camera_config.camera_config.CAMERA_CONFIG['vertical']['k3']
    viewing_angle_dict = getGisInfo()
    pos_now = getpos_sdk.pos_sdk()
    H = 480
    L = 720
    for key, value in result_dict.items():
        temp_list = []
        for i in range(len(value)):
            x0 = value[i][0]
            y0 = value[i][1]
            x1 = value[i][2]
            y1 = value[i][3]
            x0 = ((x0 * 720) / 1000)
            y0 = ((y0 * 480) / 1000)
            x1 = ((x1 * 720) / 1000)
            y1 = ((y1 * 480) / 1000)
            length = x1 - x0
            height = y1 - y0
            print("让我看老框值")
            print(length)
            print(height)
            if absoute_coordinate_dict[key][i][1] == -5:
                print("丸辣，T值到不了中心吧？")
                y_center = bound_center_y()
                print("让我看看新的y中心点")
                print(y_center)
                # height_new = 2 * (H - y_center)
                # length_new = (length / height) * height_new
                # print("让我看看新的框值")
                # print(length_new)
                # print(height_new)
                # FOVH_need = np.rad2deg(
                #     2 * np.arctan((length / length_new) * np.tan(np.deg2rad((viewing_angle_dict['x']) / 2))))
                # FOVV_need = np.rad2deg(
                #     2 * np.arctan((height / height_new) * np.tan(np.deg2rad((viewing_angle_dict['y']) / 2))))
                FOVV_need = np.rad2deg(
                    2 * np.arctan(np.tan((viewing_angle_dict['y']) / 2) * (((height + 2 * y_center) / H) - 1)))
                print("让我看看视场角")
                # print(FOVH_need)
                print(FOVV_need)
                # z1 = (kH2 / (np.log(FOVH_need / kH1))) - kH3
                z2 = (kV2 / (np.log(FOVV_need / kV1))) - kV3
                # z = (z1 + z2) / 2
                onvif_dict[key][i][2] = z2
                print("让我瞧瞧z")
                # print(z1)
                print(z2)
                # print(z)
            else:
                if (length / height) >= (L / H):
                    length_new = L
                    height_new = (height / length) * length_new
                    print("让我看看新的框值")
                    print(length_new)
                    print(height_new)
                    FOVH_need = np.rad2deg(
                        2 * np.arctan((length / length_new) * np.tan(np.deg2rad((viewing_angle_dict['x']) / 2))))
                    FOVV_need = np.rad2deg(
                        2 * np.arctan((height / height_new) * np.tan(np.deg2rad((viewing_angle_dict['y']) / 2))))
                    print("让我看看视场角")
                    print(FOVH_need)
                    print(FOVV_need)
                    z1 = (kH2 / (np.log(FOVH_need / kH1))) - kH3
                    z2 = (kV2 / (np.log(FOVV_need / kV1))) - kV3
                    z = (z1 + z2) / 2
                    onvif_dict[key][i][2] = z
                    print("让我瞧瞧z")
                    print(z1)
                    print(z2)
                    print(z)
                else:
                    height_new = H
                    length_new = (length / height) * height_new
                    print("让我看看新的框值")
                    print(length_new)
                    print(height_new)
                    FOVH_need = np.rad2deg(
                        2 * np.arctan((length / length_new) * np.tan(np.deg2rad((viewing_angle_dict['x']) / 2))))
                    FOVV_need = np.rad2deg(
                        2 * np.arctan((height / height_new) * np.tan(np.deg2rad((viewing_angle_dict['y']) / 2))))
                    print("让我看看视场角")
                    print(FOVH_need)
                    print(FOVV_need)
                    z1 = (kH2 / (np.log(FOVH_need / kH1))) - kH3
                    z2 = (kV2 / (np.log(FOVV_need / kV1))) - kV3
                    z = (z1 + z2) / 2
                    onvif_dict[key][i][2] = z
                    print("让我瞧瞧z")
                    print(z1)
                    print(z2)
                    print(z)
    return onvif_dict


# pos = [50.384, 30.203, 2]


def DEC2HEX_doc(x):
    # 十六进制转化为十进制
    x = int(str(int(x * 10)), 16)
    return x


def gotopos_sdk(pos):
    # iUserID
    # class NET_DVR_PTZPOS(Structure):
    # _fields_=[
    #    ("wAction", ctypes.c_uint16),
    #    ("wPanPos", ctypes.c_uint16),
    #    ("wTiltPos", ctypes.c_uint16),
    #    ("wZoomPos", ctypes.c_uint16)]
    # LPNET_DVR_PTZPOS = POINTER(NET_DVR_PTZPOS)
    if pos[1] < 0:
        pos[1] = pos[1] + 360
    ptzpos = NET_DVR_PTZPOS()
    ptzpos.wAction = 1
    ptzpos.wPanPos = DEC2HEX_doc(pos[0])
    ptzpos.wTiltPos = DEC2HEX_doc(pos[1])
    ptzpos.wZoomPos = DEC2HEX_doc(pos[2])
    ptzpos_str = LPNET_DVR_PTZPOS(ptzpos)
    let = device.Objdll.NET_DVR_SetDVRConfig(iUserID, 292, 1, ptzpos_str, byref(ptzpos))
    # print(let) #1为正确返回


class NET_DVR_FOCUSMODE_CFG(Structure):
    _fields_ = [
        ("dwSize", c_uint32),
        ("byFocusMode", c_uint8),  # 对焦模式 0-手动 1-自动 2-半自动
        ("byAutoFocusMode", c_uint8),  # 自动对焦模式 0-默认 1-A区 2-B区 3-AB区 4-C区
        ("wMinFocusDistance", c_uint16),  # 最小对焦距离，单位CM，0-无效 0xffff-默认
        ("byZoomSpeedLevel", c_uint8),  # 变倍速度等级 1-3
        ("byFocusSpeedLevel", c_uint8),  # 对焦速度等级 1-3
        ("byOpticalZoom", c_uint8),  # 光学变倍 0-255
        ("byDigtitalZoom", c_uint8),  # 数字变倍 0-255
        ("fOpticalZoomLevel", c_float),  # 光学变倍倍率 [1,32] 步长0.5
        ("dwFocusPos", c_uint32),  # 焦点位置 [0x1000, 0xC000]
        ("byFocusDefinitionDisplay", c_uint8),  # 对焦清晰度显示 0~100
        ("byFocusSensitivity", c_uint8),  # 对焦灵敏度 [0,2]
        ("byRes1", c_uint8 * 2),  # 保留
        ("dwRelativeFocusPos", c_uint32),  # 相对焦点位置 [0~4000]
        ("byRes", c_uint8 * 48)  # 保留字段
    ]


LPNET_DVR_FOCUSMODE_CFG = POINTER(NET_DVR_FOCUSMODE_CFG)


def focus_sdk(n=5, threshold=10, max_t=2):  # n是循环次数    threshold是数值震荡的阈值    max_t是最大运行2秒
    start_time = time.perf_counter_ns()
    dw_returned = ctypes.c_uint16(0)
    FOCUSMODE_CFG = NET_DVR_FOCUSMODE_CFG()
    focus_history = deque(maxlen=n)  # 记录最近 n 次 focus 值

    while True:
        time.sleep(0.02)
        res = device.Objdll.NET_DVR_GetDVRConfig(iUserID, 3305, 1, byref(FOCUSMODE_CFG), 255, byref(dw_returned))
        if not res:
            print('获取聚焦信息失败')
            continue
        print("-------------------------聚焦信息 总结构体：",FOCUSMODE_CFG)
        focus_value = FOCUSMODE_CFG.dwFocusPos
        focus_history.append(focus_value)
        print("-------------------------聚焦信息 ",focus_history)
        # print("res", res)
        # print("聚焦模式:", FOCUSMODE_CFG.byFocusMode)
        # print("focus值:", focus_value)
        # print("dwRelativeFocusPos值:", FOCUSMODE_CFG.dwRelativeFocusPos)
        # print("聚焦灵敏度:", FOCUSMODE_CFG.byFocusSensitivity )
        n_t = time.perf_counter_ns()
        # 检查最近 n 次的变化幅度是否都在阈值以内
        if len(focus_history) == n and max(focus_history) - min(focus_history) <= threshold:
            u_t = n_t - start_time
            print("聚焦值稳定,停止循环,用时:", n_t, "-秒:", u_t / 1_000_000_000)
            return True
        if (n_t - start_time) / 1_000_000_000 > max_t:
            print(f"自动聚焦超时 ({max_t} 秒)，停止。")
            return False

def new_focus_sdk(n=10, stable_count=5, max_t=5, change_threshold=10):
    """
    改进版对焦判断函数
    参数:
    - n: 历史记录长度
    - stable_count: 连续稳定次数
    - max_t: 最大对焦时间(秒)
    - change_threshold: 最小变化阈值（如果连续变化小于此值，认为稳定）
    """
    start_time = time.perf_counter_ns()
    dw_returned = ctypes.c_uint16(0)
    FOCUSMODE_CFG = NET_DVR_FOCUSMODE_CFG()

    focus_history = deque(maxlen=n)  # 记录focus值
    stable_counter = 0  # 连续稳定计数器

    print("开始自动对焦...")

    # 先获取初始值，等待对焦开始
    time.sleep(0.1)

    while True:
        current_time = time.perf_counter_ns()
        elapsed_seconds = (current_time - start_time) / 1_000_000_000

        # 超时检查
        if elapsed_seconds > max_t:
            print(f"自动聚焦超时 ({max_t}秒)，最后focus值: {focus_history[-1] if focus_history else 'N/A'}")
            return False

        # 获取聚焦信息
        res = device.Objdll.NET_DVR_GetDVRConfig(
            iUserID,
            3305,
            1,
            byref(FOCUSMODE_CFG),
            sizeof(FOCUSMODE_CFG),
            byref(dw_returned)
        )

        if not res:
            print('获取聚焦信息失败')
            time.sleep(0.05)
            continue

        # 获取当前focus值
        focus_value = FOCUSMODE_CFG.dwFocusPos

        # 检查对焦模式
        focus_mode = FOCUSMODE_CFG.byFocusMode
        if focus_mode != 0 and focus_mode != 2:  # 不是自动或半自动模式
            print(f"警告: 当前对焦模式为 {focus_mode}，建议使用自动对焦模式(0)")

        focus_history.append(focus_value)

        # 打印对焦值变化
        print(f"对焦值: {focus_value}, 历史长度: {len(focus_history)}")

        # 检查是否有足够的历史数据
        if len(focus_history) >= 2:
            # 计算最近两次的变化量
            recent_change = abs(focus_history[-1] - focus_history[-2])
            print(f"最近变化: {recent_change}")

            # 判断是否稳定
            if recent_change <= change_threshold:
                stable_counter += 1
                print(f"稳定计数: {stable_counter}/{stable_count}")

                # 如果连续稳定足够次数
                if stable_counter >= stable_count:
                    # 进一步验证：检查最近几次的整体变化
                    if len(focus_history) >= stable_count + 1:
                        recent_values = list(focus_history)[-stable_count - 1:]
                        total_change = max(recent_values) - min(recent_values)

                        if total_change <= change_threshold * 1.5:
                            total_time = elapsed_seconds
                            print(f"聚焦完成，用时: {total_time:.3f}秒")
                            print(f"最终focus值: {focus_value}")
                            print(f"连续{stable_count}次变化小于{change_threshold}")
                            return True
            else:
                # 如果有明显变化，重置稳定计数器
                stable_counter = 0
                print(f"检测到变化({recent_change})，重置稳定计数")

        # 根据对焦状态调整等待时间
        if len(focus_history) < 5:
            time.sleep(0.04)  # 开始时等待稍长
        else:
            time.sleep(0.02)  # 正常采样间隔

def send_ptz_once(pos):
    """
    非阻塞：只负责把 PTZ 目标下发给相机，不等待到位。
    返回 True/False 表示下发是否成功。

    pos: [pan, tilt, zoom]，单位/量纲与 gotopos_sdk_sync_e 一致（度 + 你的 zoom 标尺）
    """
    try:
        # 不要原地修改外部引用
        pos = [float(pos[0]), float(pos[1]), float(pos[2])]

        # ===== 角度归一化（照抄你的函数语义）=====
        if pos[1] < 0:
            pos[1] = pos[1] + 360

        if pos[0] < 0:
            pos[0] = pos[0] + 360

        # 你原代码里 pos[0] > 360 不处理，这里保持一致
        # if pos[0] > 360:
        #     pos[0] = pos[0]

        # ===== 组包 =====
        ptzpos = NET_DVR_PTZPOS()
        ptzpos.wAction = 1

        g_p = DEC2HEX_doc(pos[0])
        g_t = DEC2HEX_doc(pos[1])
        g_z = DEC2HEX_doc(pos[2])

        ptzpos.wPanPos = g_p
        ptzpos.wTiltPos = g_t
        ptzpos.wZoomPos = g_z

        ptzpos_str = LPNET_DVR_PTZPOS(ptzpos)

        # ===== 下发（关键：这里只下发，不进入等待循环）=====
        let = device.Objdll.NET_DVR_SetDVRConfig(iUserID, 292, 1, ptzpos_str, byref(ptzpos))

        if let == 1:
            # 可选日志：调试用，稳定后可注释
            # print("SEND_PTZ_ONCE OK:", pos)
            return True
        else:
            # 可选：读取 SDK 错误码（如果你工程里有 NET_DVR_GetLastError）
            # err = device.Objdll.NET_DVR_GetLastError()
            # print("SEND_PTZ_ONCE FAIL, err=", err, "pos=", pos)
            return False

    except Exception as e:
        print("SEND_PTZ_ONCE EXCEPTION:", repr(e))
        return False

# 前后两个pos一致两次便退出
def gotopos_sdk_sync_e(pos):
    if pos[1] < 0:
        pos[1] = pos[1] + 360

    if pos[0] < 0:
        pos[0] = pos[0] + 360
    if pos[0] > 360:
        pos[0] = pos[0]
    ptzpos = NET_DVR_PTZPOS()
    ptzpos.wAction = 1
    g_p = DEC2HEX_doc(pos[0])
    g_t = DEC2HEX_doc(pos[1])
    g_z = DEC2HEX_doc(pos[2])
    ptzpos.wPanPos = g_p
    ptzpos.wTiltPos = g_t
    ptzpos.wZoomPos = g_z
    ptzpos_str = LPNET_DVR_PTZPOS(ptzpos)

    let = device.Objdll.NET_DVR_SetDVRConfig(iUserID, 292, 1, ptzpos_str, byref(ptzpos))
    if let == 1:
        start_time = time.perf_counter_ns()
        print(f"gotopos_sdk_sync开始时间: {start_time}")

        p_pos = None
        number_of_times = 0
        ERROR_THRESHOLD = 1  # 允许误差 1
        TIMEOUT = 2  # 超时 2 秒

        while True:
            time.sleep(0.02)
            pos_now = pos_sdk()
            if pos_now is None:
                print("get_pos_sdk失败!")
                return False

            np = pos_now[0]
            nt = pos_now[1]
            nz = pos_now[2]

            # ===== 连续相等5次退出逻辑 =====
            if p_pos == pos_now:
                number_of_times += 1
                if number_of_times >= 5:
                    end_time = time.perf_counter_ns()
                    u_t = end_time - start_time
                    print(f"ptz连续5次位置相等，认为已到目标 {pos}，用时: {u_t} -秒: {u_t / 1_000_000_000}")
                    return True
            else:
                number_of_times = 0
                p_pos = pos_now
            # =================================

            if nz >= 20:
                if nt < 0:
                    nt = nt + 360
                    if (abs(pos[0] - np) <= ERROR_THRESHOLD and
                            abs(pos[1] - nt) <= 5 and
                            abs(pos[2] - nz) <= 4):
                        end_time = time.perf_counter_ns()
                        u_t = end_time - start_time
                        print("ptz对到", pos, "目标，用时:", u_t, "-秒:", u_t / 1_000_000_000)
                        return True
                else:
                    if (abs(pos[0] - np) <= ERROR_THRESHOLD and
                            abs(pos[1] - nt) <= ERROR_THRESHOLD and
                            abs(pos[2] - nz) <= 4):
                        end_time = time.perf_counter_ns()
                        u_t = end_time - start_time
                        print("ptz对到", pos, "目标，用时:", u_t, "-秒:", u_t / 1_000_000_000)
                        return True
            else:
                if nt < 0:
                    nt = nt + 360
                    if (abs(pos[0] - np) <= ERROR_THRESHOLD and
                            abs(pos[1] - nt) <= 5 and
                            abs(pos[2] - nz) <= ERROR_THRESHOLD):
                        end_time = time.perf_counter_ns()
                        u_t = end_time - start_time
                        print("ptz对到", pos, "目标，用时:", u_t, "-秒:", u_t / 1_000_000_000)
                        return True
                else:
                    if (abs(pos[0] - np) <= ERROR_THRESHOLD and
                            abs(pos[1] - nt) <= ERROR_THRESHOLD and
                            abs(pos[2] - nz) <= ERROR_THRESHOLD):
                        end_time = time.perf_counter_ns()
                        u_t = end_time - start_time
                        print("ptz对到", pos, "目标，用时:", u_t, "-秒:", u_t / 1_000_000_000)
                        return True

            if (time.perf_counter_ns() - start_time) / 1_000_000_000 > TIMEOUT:
                print("PTZ 运动超时，可能未能到达目标位置，当前ptz位置:", [np, nt, nz], ",目标ptz位置:", pos)
                return False

        return True
    else:
        return False


def calculate_focal_length(sensor_width, sensor_height, hfov_degrees, vfov_degrees):
    # 将视场角从度转换为弧度
    hfov_radians = math.radians(hfov_degrees)
    vfov_radians = math.radians(vfov_degrees)

    # 计算水平焦距
    focal_length_horizontal = sensor_width / (2 * math.tan(hfov_radians / 2))
    print(focal_length_horizontal)

    # 计算垂直焦距
    focal_length_vertical = sensor_height / (2 * math.tan(vfov_radians / 2))
    print(focal_length_vertical)

    # 计算有效焦距（可以取水平和垂直焦距的平均值）
    effective_focal_length = (focal_length_horizontal + focal_length_vertical) / 2
    print(effective_focal_length)

    return focal_length_horizontal, focal_length_vertical, effective_focal_length


def base_absoute_coordinate_test_invert(result_dict, z_max=19.0, p=0.1, n=1.1, s=0.0, X=5.13, Y=2.89, f=5.35):
    viewing_angle_dict = getGisInfo()
    print("viewing_angle_dict:", viewing_angle_dict)
    pos_now = pos_sdk()
    print("pos_now:", pos_now)
    r_test = {}
    H = 1440
    L = 2560

    for key1, value1 in result_dict.items():
        r_test[key1] = snapshot_base(value1, pos_now, p, n, s, L, H, z_max, viewing_angle_dict)
    print("okla")
    print(r_test)
    return r_test, pos_now


def absoute_coordinate_test_invert(pos_now, viewing_angle_dict, result_dict, pan_offset_value, tilt_offset_value,
                                   z_max=19.0, p=0.1, n=1.1, s=0.0, X=5.13, Y=2.89,
                                   f=5.35):  # X为传感器宽度 Y为传感器高度 f为有效焦距 #n是目标框放大系数       s是建模时候分层面缩小系数

    absoute_coordinate_dict = {}
    # H = 360
    # L = 640
    H = 1440
    L = 2560
    r_test = {}
    for key1, value1 in result_dict.items():
        final_path = snapshot_gsoa(value1, pos_now, p, n, s, L, H, z_max, pan_offset_value, tilt_offset_value,
                                   viewing_angle_dict)
        r_test[key1] = final_path

    return r_test, pos_now


def absoute_coordinate_test_invert_new(pos_now, viewing_angle_dict, result_dict, pan_offset_value, tilt_offset_value,
                                       z_max=19.0, p=0.1, n=1.1, s=0.0, X=5.13, Y=2.89,
                                       f=5.35):  # X为传感器宽度 Y为传感器高度 f为有效焦距 #n是目标框放大系数       s是建模时候分层面缩小系数

    absoute_coordinate_dict = {}
    # H = 360
    # L = 640
    H = 1440
    L = 2560
    r_test = {}
    for key1, value1 in result_dict.items():
        final_path = snapshot_gsoa_new(value1, pos_now, p, n, s, L, H, z_max, pan_offset_value, tilt_offset_value,
                                       viewing_angle_dict)
        r_test[key1] = final_path

    return r_test, pos_now


def get_all_p(result_dict):
    pos_now = pos_sdk()
    print("pos_now:", pos_now)
    H = 1440
    L = 2560
    r_test = {}
    for key1, value1 in result_dict.items():
        final_path = get_all_Boundary_point(value1, pos_now, 0.03, L, H)
        r_test[key1] = final_path
    return r_test


def absoute_coordinate_cvtest(L, H, result_dict, X, Y, f):  # X为传感器宽度 Y为传感器高度 f为有效焦距
    viewing_angle_dict = getGisInfo()
    print(viewing_angle_dict)
    pos_now = pos_sdk()
    absoute_coordinate_dict = {}
    x0_sensor = X / 2
    y0_sensor = Y / 2
    center_psycial = [x0_sensor, y0_sensor]
    for key, value in result_dict.items():
        absoute_coordinate_temp_list = []
        for i in range(len(value)):
            pos_object = []
            x0 = value[i][0]
            y0 = value[i][1]
            x1 = value[i][2]
            y1 = value[i][3]
            center_coordinate = [((x0 + x1) / 2), ((y0 + y1) / 2)]
            object_psycial = [(center_coordinate[0] * X) / L, (center_coordinate[1] * Y) / H]
            print("what center")
            print(center_coordinate)
            temp = math.sqrt(((object_psycial[1] - center_psycial[1]) ** 2) + (f ** 2))
            print(temp)
            temp1 = math.sin(
                math.atan((object_psycial[1] - center_psycial[1]) / f) + np.deg2rad(pos_now[1]))
            print(temp1)
            a1 = math.asin((math.sqrt(((object_psycial[1] - center_psycial[1]) ** 2) + (f ** 2))) / (math.sqrt(
                (object_psycial[0] - center_psycial[0]) ** 2 + (
                        object_psycial[1] - center_psycial[1]) ** 2 + f ** 2)) * math.sin(
                math.atan((object_psycial[1] - center_psycial[1]) / f) + np.deg2rad(pos_now[1])))
            ac = a1 - np.deg2rad(pos_now[1])  # 与中心的垂直夹角
            # bc为与中心的水平角
            if object_psycial[0] - center_psycial[0] >= 0:
                bc = math.asin(math.sin(math.atan((object_psycial[0] - center_psycial[0]) / math.sqrt(
                    (object_psycial[1] - center_psycial[1]) ** 2 + f ** 2))) / math.cos(a1))
                bc_now = np.rad2deg(bc)
                pos_object.append(pos_now[0] - bc_now)
            else:
                bc = math.asin(math.sin(math.atan((center_psycial[0] - object_psycial[0]) / math.sqrt(
                    (object_psycial[1] - center_psycial[1]) ** 2 + f ** 2))) / math.cos(a1))
                bc_now = np.rad2deg(bc)
                pos_object.append(pos_now[0] + bc_now)
            ac_now = np.rad2deg(ac)
            # bc_now = np.rad2deg(bc)
            print("ac和bc")
            print(ac_now)
            print(bc_now)
            # pos_object = [(pos_now[0] + bc_now), (pos_now[1] - ac_now), pos_now[2]]
            if (pos_now[1] - ac_now) <= -5.0:
                pos_object.append(-5.0000)
            else:
                pos_object.append(pos_now[1] - ac_now)
            pos_object.append(pos_now[2])
            absoute_coordinate_temp_list.append(pos_object)
        absoute_coordinate_dict[key] = absoute_coordinate_temp_list
    print("okla")
    print(absoute_coordinate_dict)
    return absoute_coordinate_dict


viewing_angle_dict = getGisInfo()
# pos = [200, -1, 1.0]
# gotopos_sdk(pos)
calculate_focal_length(4.98, 2.8, viewing_angle_dict['x'], viewing_angle_dict['y'])


# 对角线按照18/2.8（海康给出的1英寸=18mm），焦距为5.83 宽度为5.60 高度为3.15
# 对角线按照16/2.8，焦距为5.19 宽度为4.98 高度为2.80（现在在用这个）
# sdk输出Zoom=1没变倍时的焦距，精确到小数点后两位  f为5.35，按照此值计算宽度为5.13,高度为2.89

def translate_Z(edge):
    print("开始算z了！！！！！！！！！！！！！！！！")
    print("edge:", edge)
    import camera_config.camera_config
    kH1 = camera_config.camera_config.CAMERA_CONFIG['horizontal']['k1']
    kH2 = camera_config.camera_config.CAMERA_CONFIG['horizontal']['k2']
    kH3 = camera_config.camera_config.CAMERA_CONFIG['horizontal']['k3']
    kV1 = camera_config.camera_config.CAMERA_CONFIG['vertical']['k1']
    kV2 = camera_config.camera_config.CAMERA_CONFIG['vertical']['k2']
    kV3 = camera_config.camera_config.CAMERA_CONFIG['vertical']['k3']
    viewing_angle_dict = getGisInfo()
    print("getGisInfo:", viewing_angle_dict)
    length = (edge * 640) / 1000
    height = (edge * 360) / 1000

    FOVH_need = np.rad2deg(
        2 * np.arctan((length / 640) * np.tan(np.deg2rad((viewing_angle_dict['x']) / 2))))
    FOVV_need = np.rad2deg(
        2 * np.arctan((height / 360) * np.tan(np.deg2rad((viewing_angle_dict['y']) / 2))))
    print(FOVH_need)
    print(FOVV_need)
    z1 = (kH2 / (np.log(FOVH_need / kH1))) - kH3
    z2 = (kV2 / (np.log(FOVV_need / kV1))) - kV3
    z = (z1 + z2) / 2  # 放大到z倍
    new_z = onviftosdk_z(z)
    return new_z


def translate_Z_t(w, h):
    print("开始算z了！！！！！！！！！！！！！！！！")
    print("w:", w)
    print("h:", h)
    import camera_config.camera_config
    kH1 = camera_config.camera_config.CAMERA_CONFIG['horizontal']['k1']
    kH2 = camera_config.camera_config.CAMERA_CONFIG['horizontal']['k2']
    kH3 = camera_config.camera_config.CAMERA_CONFIG['horizontal']['k3']
    kV1 = camera_config.camera_config.CAMERA_CONFIG['vertical']['k1']
    kV2 = camera_config.camera_config.CAMERA_CONFIG['vertical']['k2']
    kV3 = camera_config.camera_config.CAMERA_CONFIG['vertical']['k3']
    viewing_angle_dict = getGisInfo()
    print("getGisInfo:", viewing_angle_dict)
    length = w
    height = h

    FOVH_need = np.rad2deg(
        2 * np.arctan((length / 640) * np.tan(np.deg2rad((viewing_angle_dict['x']) / 2))))
    FOVV_need = np.rad2deg(
        2 * np.arctan((height / 360) * np.tan(np.deg2rad((viewing_angle_dict['y']) / 2))))
    print(FOVH_need)
    print(FOVV_need)
    z1 = (kH2 / (np.log(FOVH_need / kH1))) - kH3
    z2 = (kV2 / (np.log(FOVV_need / kV1))) - kV3
    z = (z1 + z2) / 2  # 放大到z倍
    new_z = onviftosdk_z(z)
    return new_z

def screenshot_save_api(text):
    # print("我进到截图里了")
    # logging.info("我进到截图里了")
    image_data = NET_DVR_JPEGPARA()
    image_data.wPicSize = 0xff
    image_data.wPicQuality = 0
    image_data_pointer = LPNET_DVR_JPEGPARA(image_data)
    # image_data_pointer = byref(image_data) # byref的作用在于，获取ctypes定义的变量的指针/地址
    now = datetime.datetime.now()
    file_name = now.strftime("%Y%m%d_%H%M%S")
    sJpegPicFileName = bytes(f"/sdcard/ptz/ptz_new_control/image_save/{text+'-'+file_name}.jpg", "ascii")  # 这个地方可以为utf-8 也可以为ascii
    if sys.platform == "win32":
        logger.info("Win平台，自动切换文件保存路径为：D:/pyprogramfile/yolov8_bytetrack/img_save")
        sJpegPicFileName = bytes(f"D:/pyprogramfile/yolov8_bytetrack/img_save/{text+'-'+file_name}.png", "ascii")
    let = device.Objdll.NET_DVR_CaptureJPEGPicture(c_long(device.lUserID), c_long(1), image_data_pointer,
                                                   sJpegPicFileName)
    logger.info("目标图片捕获成功!")
    return file_name


def screenshot_save_api_test(text):
    # print("我进到截图里了")
    # logging.info("我进到截图里了")
    image_data = NET_DVR_JPEGPARA()
    image_data.wPicSize = 0xff
    image_data.wPicQuality = 0
    image_data_pointer = LPNET_DVR_JPEGPARA(image_data)
    # image_data_pointer = byref(image_data) # byref的作用在于，获取ctypes定义的变量的指针/地址
    now = datetime.datetime.now()
    file_name = now.strftime("%Y%m%d_%H%M%S")
    sJpegPicFileName = bytes(f"/sdcard/ptz/ptz_new_control/image_save/{text+'-'+file_name}.jpg", "ascii")  # 这个地方可以为utf-8 也可以为ascii
    if sys.platform == "win32":
        logger.info("Win平台，自动切换文件保存路径为：D:/pyprogramfile/yolov8_bytetrack/test_img_zoom")
        sJpegPicFileName = bytes(f"D:/pyprogramfile/yolov8_bytetrack/test_img_zoom/{text+'-'+file_name}.png", "ascii")
    let = device.Objdll.NET_DVR_CaptureJPEGPicture(c_long(device.lUserID), c_long(1), image_data_pointer,
                                                   sJpegPicFileName)
    logger.info("目标图片捕获成功!")
    return file_name

def screenshot_save_api_test2(text):
    # print("我进到截图里了")
    # logging.info("我进到截图里了")
    image_data = NET_DVR_JPEGPARA()
    image_data.wPicSize = 0xff
    image_data.wPicQuality = 0
    image_data_pointer = LPNET_DVR_JPEGPARA(image_data)
    # image_data_pointer = byref(image_data) # byref的作用在于，获取ctypes定义的变量的指针/地址
    now = datetime.datetime.now()
    file_name = now.strftime("%Y%m%d_%H%M%S")
    sJpegPicFileName = bytes(f"/sdcard/ptz/ptz_new_control/image_save/{text+'-'+file_name}.jpg", "ascii")  # 这个地方可以为utf-8 也可以为ascii
    if sys.platform == "win32":
        logger.info("Win平台，自动切换文件保存路径为：D:/pyprogramfile/yolov8_bytetrack/test_img_zoom")
        sJpegPicFileName = bytes(f"D:/pyprogramfile/yolov8_bytetrack/zoom_test_multi_strategy/test_img_zoom/{text+'-'+file_name}.png", "ascii")
    let = device.Objdll.NET_DVR_CaptureJPEGPicture(c_long(device.lUserID), c_long(1), image_data_pointer,
                                                   sJpegPicFileName)
    logger.info("目标图片捕获成功!")
    return file_name