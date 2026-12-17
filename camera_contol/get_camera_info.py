import math
import time
from ctypes import *
import ctypes
from collections import deque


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


def getGisInfo(device):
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
    result = device.Objdll.NET_DVR_GetSTDConfig(c_long(device.lUserID), 3711, byref(std_cfg))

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


#位姿
class NET_DVR_PTZPOS(Structure):
    _fields_=[
        ("wAction", ctypes.c_uint16),
        ("wPanPos", ctypes.c_uint16),
        ("wTiltPos", ctypes.c_uint16),
        ("wZoomPos", ctypes.c_uint16)]
LPNET_DVR_PTZPOS = POINTER(NET_DVR_PTZPOS)

NET_DVR_GET_PTZPOS = 293  # 云台获取PTZ位置

def pos_sdk(device):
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


def gotopos_sdk_sync_e(device, pos, timeout=10.0, poll_interval=0.02,
                       stable_count=5, pan_tolerance=1.0,
                       tilt_tolerance=1.0, zoom_tolerance=1.0,
                       stability_threshold=0.1, stable_duration=0.3):
    """Move to an absolute PTZ position and wait until it is stably reached.

    Compatibility is preserved for existing ``(device, pos)`` calls.  Success
    now requires the reported PTZ position to remain inside the requested
    tolerances and change by no more than ``stability_threshold`` for
    ``stable_count`` consecutive samples for at least ``stable_duration``
    seconds.  Merely observing an unchanged position away from the target is
    not considered success.
    """

    if pos is None or len(pos) < 3:
        print("PTZ目标位置无效:", pos)
        return False

    try:
        target_pan = float(pos[0]) % 360.0
        target_tilt = float(pos[1])
        target_zoom = float(pos[2])
        numeric_values = (
            target_pan, target_tilt, target_zoom, float(timeout),
            float(poll_interval), float(pan_tolerance),
            float(tilt_tolerance), float(zoom_tolerance),
            float(stability_threshold), float(stable_duration),
        )
        if not all(math.isfinite(value) for value in numeric_values):
            raise ValueError("PTZ参数必须是有限数值")
        if timeout <= 0 or poll_interval <= 0 or stable_count <= 0:
            raise ValueError("timeout、poll_interval和stable_count必须大于0")
        if min(pan_tolerance, tilt_tolerance, zoom_tolerance,
               stability_threshold, stable_duration) < 0:
            raise ValueError("容差不能为负数")
    except (TypeError, ValueError) as exc:
        print("PTZ目标或等待参数无效:", pos, exc)
        return False

    # The SDK expects pan/tilt angles in [0, 360).  Keep separate command and
    # comparison values so the caller's ``pos`` list is never modified.
    command_pan = target_pan
    command_tilt = target_tilt % 360.0
    target = [target_pan, target_tilt, target_zoom]

    ptzpos = NET_DVR_PTZPOS()
    ptzpos.wAction = 1
    ptzpos.wPanPos = DEC2HEX_doc(command_pan)
    ptzpos.wTiltPos = DEC2HEX_doc(command_tilt)
    ptzpos.wZoomPos = DEC2HEX_doc(target_zoom)
    ptzpos_str = LPNET_DVR_PTZPOS(ptzpos)

    sent = device.Objdll.NET_DVR_SetDVRConfig(
        device.lUserID, 292, 1, ptzpos_str, byref(ptzpos)
    )
    if sent != 1:
        print("PTZ位置指令发送失败，目标:", target)
        return False

    def angle_error_degrees(expected, actual):
        return abs((float(actual) - float(expected) + 180.0) % 360.0 - 180.0)

    def position_change(previous, current):
        return max(
            angle_error_degrees(previous[0], current[0]),
            angle_error_degrees(previous[1], current[1]),
            abs(float(current[2]) - float(previous[2])),
        )

    start_time = time.perf_counter_ns()
    print(f"gotopos_sdk_sync开始时间: {start_time}")
    previous_pos = None
    stable_samples = 0
    stable_since_ns = None
    last_pos = None
    last_errors = None

    while True:
        time.sleep(poll_interval)
        pos_now = pos_sdk(device)
        if pos_now is None or len(pos_now) < 3:
            print("get_pos_sdk失败!")
            return False

        current = [float(pos_now[0]), float(pos_now[1]), float(pos_now[2])]
        pan_error = angle_error_degrees(target_pan, current[0])
        tilt_error = angle_error_degrees(target_tilt, current[1])
        zoom_error = abs(target_zoom - current[2])
        last_pos = current
        last_errors = [pan_error, tilt_error, zoom_error]

        in_tolerance = (
            pan_error <= pan_tolerance
            and tilt_error <= tilt_tolerance
            and zoom_error <= zoom_tolerance
        )
        is_stable = (
            previous_pos is None
            or position_change(previous_pos, current) <= stability_threshold + 1e-9
        )

        if in_tolerance:
            if is_stable:
                if stable_samples == 0:
                    stable_since_ns = time.perf_counter_ns()
                stable_samples += 1
            else:
                # This is the first in-tolerance sample after a visible move.
                stable_samples = 1
                stable_since_ns = time.perf_counter_ns()
        else:
            stable_samples = 0
            stable_since_ns = None

        now_ns = time.perf_counter_ns()
        stable_elapsed_s = (
            (now_ns - stable_since_ns) / 1_000_000_000
            if stable_since_ns is not None else 0.0
        )
        if stable_samples >= stable_count and stable_elapsed_s >= stable_duration:
            elapsed_ns = now_ns - start_time
            print(
                "PTZ已到达并稳定在目标", target,
                "，当前位置:", current,
                "，误差:", last_errors,
                "，稳定时长(秒):", stable_elapsed_s,
                "，用时(秒):", elapsed_ns / 1_000_000_000,
            )
            return True

        previous_pos = current
        elapsed_s = (time.perf_counter_ns() - start_time) / 1_000_000_000
        if elapsed_s > timeout:
            print(
                "PTZ运动超时，未稳定到达目标。当前位置:", last_pos,
                "，目标:", target,
                "，误差:", last_errors,
                "，连续稳定样本:", stable_samples,
            )
            return False

def HexToDecMa(x):
    # 十进制转换为十六进制
    x = int(hex(x)[2:].upper()) / 10
    return x

def DEC2HEX_doc(x):
    # 十六进制转化为十进制
    x = int(str(int(x * 10)), 16)
    return x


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


def new_focus_sdk(device, n=10, stable_count=5, max_t=5, change_threshold=10):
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

        iUserID = c_long(device.lUserID)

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


def focus_sdk(device, n=5, threshold=10, max_t=2):  # n是循环次数    threshold是数值震荡的阈值    max_t是最大运行2秒
    start_time = time.perf_counter_ns()
    dw_returned = ctypes.c_uint16(0)
    FOCUSMODE_CFG = NET_DVR_FOCUSMODE_CFG()
    focus_history = deque(maxlen=n)  # 记录最近 n 次 focus 值

    while True:
        # time.sleep(0.02)
        res = device.Objdll.NET_DVR_GetDVRConfig(device.lUserID, 3305, 1, byref(FOCUSMODE_CFG), 255, byref(dw_returned))
        if not res:
            print('获取聚焦信息失败')
            continue

        focus_value = FOCUSMODE_CFG.dwFocusPos
        focus_history.append(focus_value)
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
