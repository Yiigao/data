from device_driver.device_init import Device
from device_driver.HCNetSDK import *
point_frame = NET_DVR_POINT_FRAME()
point_frame_ptr = LPNET_DVR_POINT_FRAME()


def start_up(self):
    lRet = self.Objdll.NET_DVR_PTZControl_Other(self.lUserID, 1, TILT_UP, 0)  # 最后一个参数，0是启动，1是停止
    if lRet == 0:
        print('Start ptz control fail, error code is: %d' % self.Objdll.NET_DVR_GetLastError())
    else:
        print('Start ptz control success')


def stop_up(self):
    lRet = self.Objdll.NET_DVR_PTZControl_Other(self.lUserID, 1, TILT_UP, 1)
    if lRet == 0:
        print('Stop ptz control fail, error code is: %d' % self.Objdll.NET_DVR_GetLastError())
    else:
        print('Stop ptz control success')


def start_down(self):
    lRet = self.Objdll.NET_DVR_PTZControl_Other(self.lUserID, 1, TILT_DOWN, 0)
    if lRet == 0:
        print('Start ptz control fail, error code is: %d' % self.Objdll.NET_DVR_GetLastError())
    else:
        print('Start ptz control success')


def stop_down(self):
    lRet = self.Objdll.NET_DVR_PTZControl_Other(self.lUserID, 1, TILT_DOWN, 1)
    if lRet == 0:
        print('Stop ptz control fail, error code is: %d' % self.Objdll.NET_DVR_GetLastError())
    else:
        print('Stop ptz control success')


def start_right(self):
    print(self.lUserID)
    lRet = self.Objdll.NET_DVR_PTZControl_Other(self.lUserID, 1, PAN_RIGHT, 0)
    if lRet == 0:
        print('Start ptz control fail, error code is: %d' % self.Objdll.NET_DVR_GetLastError())
    else:
        print('Start ptz control success')


def stop_right(self):
    lRet = self.Objdll.NET_DVR_PTZControl_Other(self.lUserID, 1, PAN_RIGHT, 1)
    if lRet == 0:
        print('Stop ptz control fail, error code is: %d' % self.Objdll.NET_DVR_GetLastError())
    else:
        print('Stop ptz control success')


def start_left(self):
    lRet = self.Objdll.NET_DVR_PTZControl_Other(self.lUserID, 1, PAN_LEFT, 0)
    if lRet == 0:
        print('Start ptz control fail, error code is: %d' % self.Objdll.NET_DVR_GetLastError())
    else:
        print('Start ptz control success')


def stop_left(self):
    lRet = self.Objdll.NET_DVR_PTZControl_Other(self.lUserID, 1, PAN_LEFT, 1)
    if lRet == 0:
        print('Stop ptz control fail, error code is: %d' % self.Objdll.NET_DVR_GetLastError())
    else:
        print('Stop ptz control success')


def start_up_left(self):
    lRet = self.Objdll.NET_DVR_PTZControl_Other(self.lUserID, 1, UP_LEFT, 0)
    if lRet == 0:
        print('Stop ptz control fail, error code is: %d' % self.Objdll.NET_DVR_GetLastError())
    else:
        print('Stop ptz control success')


def stop_up_left(self):
    lRet = self.Objdll.NET_DVR_PTZControl_Other(self.lUserID, 1, UP_LEFT, 1)
    if lRet == 0:
        print('Stop ptz control fail, error code is: %d' % self.Objdll.NET_DVR_GetLastError())
    else:
        print('Stop ptz control success')


def start_down_left(self):
    lRet = self.Objdll.NET_DVR_PTZControl_Other(self.lUserID, 1, DOWN_LEFT, 0)
    if lRet == 0:
        print('Stop ptz control fail, error code is: %d' % self.Objdll.NET_DVR_GetLastError())
    else:
        print('Stop ptz control success')


def stop_down_left(self):
    lRet = self.Objdll.NET_DVR_PTZControl_Other(self.lUserID, 1, DOWN_LEFT, 1)
    if lRet == 0:
        print('Stop ptz control fail, error code is: %d' % self.Objdll.NET_DVR_GetLastError())
    else:
        print('Stop ptz control success')


def start_up_right(self):
    lRet = self.Objdll.NET_DVR_PTZControl_Other(self.lUserID, 1, UP_RIGHT, 0)
    if lRet == 0:
        print('Stop ptz control fail, error code is: %d' % self.Objdll.NET_DVR_GetLastError())
    else:
        print('Stop ptz control success')


def stop_up_right(self):
    lRet = self.Objdll.NET_DVR_PTZControl_Other(self.lUserID, 1, UP_RIGHT, 1)
    if lRet == 0:
        print('Stop ptz control fail, error code is: %d' % self.Objdll.NET_DVR_GetLastError())
    else:
        print('Stop ptz control success')


def start_down_right(self):
    lRet = self.Objdll.NET_DVR_PTZControl_Other(self.lUserID, 1, DOWN_RIGHT, 0)
    if lRet == 0:
        print('Stop ptz control fail, error code is: %d' % self.Objdll.NET_DVR_GetLastError())
    else:
        print('Stop ptz control success')


def stop_down_right(self):
    lRet = self.Objdll.NET_DVR_PTZControl_Other(self.lUserID, 1, DOWN_RIGHT, 1)
    if lRet == 0:
        print('Stop ptz control fail, error code is: %d' % self.Objdll.NET_DVR_GetLastError())
    else:
        print('Stop ptz control success')


def start_zoomin(self):
    lRet = self.Objdll.NET_DVR_PTZControl_Other(self.lUserID, 1, ZOOM_IN, 0)
    if lRet == 0:
        print('Start ptz control fail, error code is: %d' % self.Objdll.NET_DVR_GetLastError())
    else:
        print('Start ptz control success')


def stop_zoomin(self):
    lRet = self.Objdll.NET_DVR_PTZControl_Other(self.lUserID, 1, ZOOM_IN, 1)
    if lRet == 0:
        print('Stop ptz control fail, error code is: %d' % self.Objdll.NET_DVR_GetLastError())
    else:
        print('Stop ptz control success')


def start_zoomout(self):
    lRet = self.Objdll.NET_DVR_PTZControl_Other(self.lUserID, 1, ZOOM_OUT, 0)
    if lRet == 0:
        print('Start ptz control fail, error code is: %d' % self.Objdll.NET_DVR_GetLastError())
    else:
        print('Start ptz control success')


def stop_zoomout(self):
    lRet = self.Objdll.NET_DVR_PTZControl_Other(self.lUserID, 1, ZOOM_OUT, 1)
    if lRet == 0:
        print('Stop ptz control fail, error code is: %d' % self.Objdll.NET_DVR_GetLastError())
    else:
        print('Stop ptz control success')


def gotopos_sdk(self, pos):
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
    let = self.Objdll.NET_DVR_SetDVRConfig(self.lUserID, 292, 1, ptzpos_str, byref(ptzpos))
    return let
    # print(let) #1为正确返回


import time

def gotopos_sdk_test(self, pos):
    pos = list(pos)
    pos[0] = float(pos[0]) % 360.0
    if pos[1] < 0:
        pos[1] += 360.0

    ptzpos = NET_DVR_PTZPOS()
    ptzpos.wAction = 1
    ptzpos.wPanPos = DEC2HEX_doc(pos[0])
    ptzpos.wTiltPos = DEC2HEX_doc(pos[1])
    ptzpos.wZoomPos = DEC2HEX_doc(pos[2])
    ptzpos_str = LPNET_DVR_PTZPOS(ptzpos)

    # 仅测量底层SDK调用开始至返回的时间
    command_start = time.perf_counter_ns()

    let = self.Objdll.NET_DVR_SetDVRConfig(
        self.lUserID, 292, 1, ptzpos_str, byref(ptzpos)
    )

    command_end = time.perf_counter_ns()

    # 保存最近一次调用的数据，供测试脚本读取
    self.last_ptz_command_time_s = (
        command_end - command_start
    ) / 1_000_000_000
    self.last_ptz_command_result = int(let)

    return let

def DEC2HEX_doc(x):
    # 十六进制转化为十进制
    x = int(str(int(x * 10)), 16)
    return x











