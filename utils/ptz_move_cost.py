import math

def t_x(x):
    """
    计算 x 方向的时间代价。
    """
    if x >= 0:
        return 0.4244954668441346 * math.pow(x, 0.26633709799724753)
    else:
        x2 = -x
        return 0.4244954668441346 * math.pow(x2, 0.26633709799724753)


def t_y(y):
    """
    计算 y 方向的时间代价。
    """
    if y >= 0:
        return 0.30136612962263964 * math.pow(y, 0.32298884814638495)
    else:
        y2 = -y
        return 0.30136612962263964 * math.pow(y2, 0.32298884814638495)


def t_z(z):
    """
    计算 z 方向的时间代价。
    """
    if z >= 0:
        return 0.3145807285048562 * math.pow(z, 0.790858763302901)
    else:
        z2 = -z
        return 0.3145807285048562 * math.pow(z2, 0.790858763302901)


def stay_time(dz):
    """
    计算停留时间
    :param dx: x方向变化量
    :param dy: y方向变化量
    :param dz: z方向变化量
    :return: 停留时间
    """
    if dz == 0:
        return 0.0
    else:
        return 0.3 + max(0.0, abs(dz) - 1.0) / 10.0


def ang_diff_deg(a, b):
    """最短角差（度），返回 [0,180]"""
    d = (a - b) % 360.0
    return min(d, 360.0 - d)

def travel_time_ptz(pA, pB):
    """
    PTZ 运动 + 对焦时间成本
    pA/pB = (pan_deg, tilt_deg, zoom_unit)
    """
    dp = ang_diff_deg(pB[0], pA[0])
    dt = ang_diff_deg(pB[1], pA[1])
    dz = abs(pB[2] - pA[2])
    return max(t_x(dp), t_y(dt), t_z(dz)) + stay_time(dz)
