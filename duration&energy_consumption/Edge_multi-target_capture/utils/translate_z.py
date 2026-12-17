from config.camera_config import *
import numpy as np

def translate_Z(length, height, viewing_angle_dict, canvas_w=2560, canvas_h=1440):
    kH1 = CAMERA_CONFIG['horizontal']['k1']
    kH2 = CAMERA_CONFIG['horizontal']['k2']
    kH3 = CAMERA_CONFIG['horizontal']['k3']
    kV1 = CAMERA_CONFIG['vertical']['k1']
    kV2 = CAMERA_CONFIG['vertical']['k2']
    kV3 = CAMERA_CONFIG['vertical']['k3']

    length = max(float(length), 1.0)
    height = max(float(height), 1.0)

    FOVH_need = np.rad2deg(
        2 * np.arctan((length / float(canvas_w)) * np.tan(np.deg2rad((viewing_angle_dict['x']) / 2.0)))
    )
    FOVV_need = np.rad2deg(
        2 * np.arctan((height / float(canvas_h)) * np.tan(np.deg2rad((viewing_angle_dict['y']) / 2.0)))
    )

    eps = 1e-6
    FOVH_need = max(FOVH_need, kH1 + eps)
    FOVV_need = max(FOVV_need, kV1 + eps)

    z1 = (kH2 / (np.log(FOVH_need / kH1))) - kH3
    z2 = (kV2 / (np.log(FOVV_need / kV1))) - kV3
    z = min(z1,z2)
    return onviftosdk_z(z)



def onviftosdk_z(x):
    return (22 * x + 1)