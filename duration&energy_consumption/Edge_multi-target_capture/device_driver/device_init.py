import os
import sys
import logging
import ctypes
from ctypes import create_string_buffer, byref, c_long
from device_driver.HCNetSDK import *
from config.logger_config import get_logger

logger = get_logger(__name__)

# === 摄像头登录信息 ===
DEV_IP = create_string_buffer(os.environ["CAMERA_IP"].encode("utf-8"))
DEV_PORT = 8000
DEV_USER_NAME = create_string_buffer(os.environ["CAMERA_USER_NAME"].encode("utf-8"))
DEV_PASSWORD = create_string_buffer(os.environ["CAMERA_PASSWORD"].encode("utf-8"))


# === SDK 初始化配置 ===
def SetSDKInitCfg(obj_dll, str_path):
    import sys
    import os
    from ctypes import create_string_buffer, byref, c_int
    from device_driver.HCNetSDK import NET_DVR_LOCAL_SDK_PATH

    is_windows = sys.platform == "win32"
    strPath = str_path.encode('gbk' if is_windows else 'utf-8')
    print("设置SDK配置（禁用SSL验证）")

    # 1. 设置组件路径
    sdk_ComPath = NET_DVR_LOCAL_SDK_PATH()
    sdk_ComPath.sPath = strPath
    obj_dll.NET_DVR_SetSDKInitCfg(2, byref(sdk_ComPath))

    # 2. 设置 OpenSSL 路径
    crypto_lib = (b'\\libcrypto-1_1-x64.dll' if is_windows else b'/libcrypto.so.1.1')
    ssl_lib = (b'\\libssl-1_1-x64.dll' if is_windows else b'/libssl.so.1.1')

    obj_dll.NET_DVR_SetSDKInitCfg(3, create_string_buffer(strPath + crypto_lib))
    obj_dll.NET_DVR_SetSDKInitCfg(4, create_string_buffer(strPath + ssl_lib))

    # 3. 禁用 SSL 证书验证
    disable_ssl_verify = c_int(0)
    obj_dll.NET_DVR_SetSDKInitCfg(8, byref(disable_ssl_verify))
    print("SSL证书验证已禁用（通过参数8）")

    # 4. 设置证书目录
    cert_dir = os.path.join(str_path, "cert")
    os.makedirs(cert_dir, exist_ok=True)
    clean_cert_path = os.path.abspath(cert_dir).encode('utf-8')
    obj_dll.NET_DVR_SetSDKInitCfg(7, create_string_buffer(clean_cert_path))
    print(f"证书路径已设置为: {clean_cert_path.decode()}")

    print("SDK配置完成\n")
    logger.info("SDK配置完成")


# === 登录设备 ===
def LoginDev(obj_dll):
    device_info = NET_DVR_DEVICEINFO_V30()
    lUserId = obj_dll.NET_DVR_Login_V30(
        DEV_IP,
        DEV_PORT,
        DEV_USER_NAME,
        DEV_PASSWORD,
        byref(device_info)
    )
    return lUserId, device_info


# === 主设备类 ===
class Device:
    __instance = None
    __first_init = True

    def __new__(cls, *args, **kwargs):
        if cls.__instance is None:
            cls.__instance = super().__new__(cls)
        return cls.__instance

    def __init__(self, lib_path=None):
        if not self.__first_init:
            return

        is_windows = sys.platform == "win32"
        print("当前平台:", sys.platform)

        # 以 device_init.py 自身位置为基准构造路径
        base_dir = os.path.dirname(os.path.abspath(__file__))

        if lib_path is None:
            if is_windows:
                lib_path = os.path.join(base_dir, "lib", "win")
            else:
                lib_path = os.path.join(base_dir, "lib", "linux")

        lib_path = os.path.abspath(lib_path)
        print("SDK目录:", lib_path)

        sdk_lib = 'HCNetSDK.dll' if is_windows else 'libhcnetsdk.so'
        playctrl_lib = 'PlayCtrl.dll' if is_windows else 'libPlayCtrl.so'

        sdk_path = os.path.join(lib_path, sdk_lib)
        playctrl_path = os.path.join(lib_path, playctrl_lib)

        print("HCNetSDK路径:", sdk_path)
        print("PlayCtrl路径:", playctrl_path)

        if not os.path.exists(sdk_path):
            raise FileNotFoundError(f"SDK库未找到: {sdk_path}")

        # Windows 下增加 DLL 搜索目录，避免依赖库找不到
        if is_windows and hasattr(os, "add_dll_directory"):
            os.add_dll_directory(lib_path)

        # 加载 HCNetSDK
        try:
            self.Objdll = ctypes.WinDLL(sdk_path) if is_windows else ctypes.CDLL(sdk_path)
            print(f"Successfully loaded SDK: {sdk_path}")
        except Exception as e:
            raise RuntimeError(f"加载SDK失败: {e}")

        # 加载 PlayCtrl
        if os.path.exists(playctrl_path):
            try:
                self.Playctrldll = ctypes.WinDLL(playctrl_path) if is_windows else ctypes.CDLL(playctrl_path)
                print(f"Successfully loaded PlayCtrl: {playctrl_path}")
            except Exception as e:
                print(f"Warning: Failed to load PlayCtrl library: {e}")
                logger.warning("PlayCtrl加载失败: %s", e)
                self.Playctrldll = None
        else:
            print("PlayCtrl库未找到，继续执行...")
            logger.warning("PlayCtrl库未找到，允许继续执行!")
            self.Playctrldll = None

        # 兼容属性名：供预览代码直接使用
        self.obj_dll = self.Objdll
        self.play_ctrl_dll = self.Playctrldll

        # SDK 初始化配置
        SetSDKInitCfg(self.Objdll, lib_path)

        # SDK 初始化
        if not self.Objdll.NET_DVR_Init():
            err = self.Objdll.NET_DVR_GetLastError()
            print(f"Warning: SDK初始化失败，错误码: {err}")
            logger.error("SDK初始化失败，错误码: %s", err)
        else:
            print("SDK初始化成功")

        # 在SDK初始化后、登录前设置接收超时（毫秒）。
        # 适当延长等待用于排查Linux下错误10；不能修复持续断连或设备拒绝。
        if not self.Objdll.NET_DVR_SetRecvTimeOut(10000):
            logger.warning("设置SDK接收超时失败，错误码: %s",
                           self.Objdll.NET_DVR_GetLastError())

        # 启用日志
        log_dir = os.path.join(lib_path, "SdkLog_Python")
        os.makedirs(log_dir, exist_ok=True)
        if not self.Objdll.NET_DVR_SetLogToFile(3, bytes(log_dir, encoding="utf-8"), False):
            print("Warning: 设置日志目录失败")

        self.ptzpos = NET_DVR_PTZPOS()

        # 登录设备
        self.lUserID, _ = LoginDev(self.Objdll)
        self.user_id = self.lUserID  # 兼容预览代码

        if self.lUserID == -1:
            err = self.Objdll.NET_DVR_GetLastError()
            print(f"Warning: 登录设备失败，错误码: {err}")
            logger.error("登录设备失败，错误码: %s", err)
            self.lUserID = -1
            self.user_id = -1
        else:
            print(f"登录成功，用户ID: {self.lUserID}")
            logger.info("登录成功，用户ID: %s", self.lUserID)

        # 预览相关状态
        self.real_play_handle = -1
        self.play_port = c_long(-1)
        self.real_data_cb = None
        self.dec_cb = None

        self.__first_init = False
