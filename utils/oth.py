import math

def truncate_number(value, decimals):
    """
    截断数字到指定小数位数（不四舍五入）
    :param value: 原始数值
    :param decimals: 保留的小数位数
    :return: 截断后的数值
    """
    multiplier = 10 ** decimals
    return math.floor(value * multiplier) / multiplier

def format_coordinates(data, precision_xy=2, precision_z=1):
    """
    处理坐标数组：前两个值保留2位小数，第三个值保留1位小数（截断，不四舍五入）
    :param data: 包含三元组的列表，如 [[x,y,z], [x,y,z], ...]
    :param precision_xy: 前两个坐标保留的小数位数（默认2）
    :param precision_z: 第三个坐标保留的小数位数（默认1）
    :return: 处理后的新列表
    """
    result = []
    for item in data:
        if len(item) >= 3:
            x = truncate_number(item[0], precision_xy)
            y = truncate_number(item[1], precision_xy)
            z = truncate_number(item[2], precision_z)
            result.append([x, y, z])
        else:
            # 如果元素长度不足3，原样保留
            result.append(item)
    return result