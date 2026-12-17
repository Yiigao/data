import math
import numpy as np


def re_absoute_coordinate_test_invert(
    pos_now, c_x, c_y, viewing_angle_dict,
    pan_offset_value=0, tilt_offset_value=0,
    fov_w=2560, fov_h=1440, X=5.13, Y=2.89,
    reverse_pan=False,
    reverse_tilt=False
):
    f = (X / 2) / (math.tan(np.deg2rad(viewing_angle_dict['x'] / 2)))
    center_psycial = [X / 2, Y / 2]
    object_psycial = [(c_x * X) / fov_w, (c_y * Y) / fov_h]

    a1 = math.asin(
        (math.sqrt(((object_psycial[1] - center_psycial[1]) ** 2) + (f ** 2))) /
        (math.sqrt((object_psycial[0] - center_psycial[0]) ** 2 +
                   (object_psycial[1] - center_psycial[1]) ** 2 + f ** 2)) *
        math.sin(math.atan((object_psycial[1] - center_psycial[1]) / f) + np.deg2rad(pos_now[1]))
    )
    ac = a1 - np.deg2rad(pos_now[1])
    ac_now = np.rad2deg(ac)

    if object_psycial[0] - center_psycial[0] >= 0:
        bc = math.asin(
            math.sin(math.atan((object_psycial[0] - center_psycial[0]) /
                               math.sqrt((object_psycial[1] - center_psycial[1]) ** 2 + f ** 2))) / math.cos(a1)
        )
    else:
        bc = math.asin(
            math.sin(math.atan((center_psycial[0] - object_psycial[0]) /
                               math.sqrt((object_psycial[1] - center_psycial[1]) ** 2 + f ** 2))) / math.cos(a1)
        )
    bc_now = np.rad2deg(bc)

    if object_psycial[0] - center_psycial[0] >= 0:
        pan = pos_now[0] + bc_now if reverse_pan else pos_now[0] - bc_now
    else:
        pan = pos_now[0] - bc_now if reverse_pan else pos_now[0] + bc_now

    tilt = (pos_now[1] + ac_now) if reverse_tilt else (pos_now[1] - ac_now)

    pan += pan_offset_value
    tilt += tilt_offset_value
    if tilt < -5:
        tilt = -5

    pan = float(np.round(pan, 1))
    tilt = float(np.round(tilt, 1))
    return [pan, tilt]


def re_absoute_coordinate_test_invert_true(
    pos_now, c_x, c_y, viewing_angle_dict,
    pan_offset_value=0, tilt_offset_value=0,
    fov_w=2560, fov_h=1440, X=5.13, Y=2.89,
    reverse_pan=True,
    reverse_tilt=True
):
    f = (X / 2) / (math.tan(np.deg2rad(viewing_angle_dict['x'] / 2)))
    center_psycial = [X / 2, Y / 2]
    object_psycial = [(c_x * X) / fov_w, (c_y * Y) / fov_h]

    a1 = math.asin(
        (math.sqrt(((object_psycial[1] - center_psycial[1]) ** 2) + (f ** 2))) /
        (math.sqrt((object_psycial[0] - center_psycial[0]) ** 2 +
                   (object_psycial[1] - center_psycial[1]) ** 2 + f ** 2)) *
        math.sin(math.atan((object_psycial[1] - center_psycial[1]) / f) + np.deg2rad(pos_now[1]))
    )
    ac = a1 - np.deg2rad(pos_now[1])
    ac_now = np.rad2deg(ac)

    if object_psycial[0] - center_psycial[0] >= 0:
        bc = math.asin(
            math.sin(math.atan((object_psycial[0] - center_psycial[0]) /
                               math.sqrt((object_psycial[1] - center_psycial[1]) ** 2 + f ** 2))) / math.cos(a1)
        )
    else:
        bc = math.asin(
            math.sin(math.atan((center_psycial[0] - object_psycial[0]) /
                               math.sqrt((object_psycial[1] - center_psycial[1]) ** 2 + f ** 2))) / math.cos(a1)
        )
    bc_now = np.rad2deg(bc)

    if object_psycial[0] - center_psycial[0] >= 0:
        pan = pos_now[0] + bc_now if reverse_pan else pos_now[0] - bc_now
    else:
        pan = pos_now[0] - bc_now if reverse_pan else pos_now[0] + bc_now

    tilt = (pos_now[1] + ac_now) if reverse_tilt else (pos_now[1] - ac_now)

    pan += pan_offset_value
    tilt += tilt_offset_value
    if tilt < -5:
        tilt = -5

    pan = float(np.round(pan, 1))
    tilt = float(np.round(tilt, 1))
    return [pan, tilt]