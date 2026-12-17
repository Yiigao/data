# -*- coding: utf-8 -*-
"""跨零点路径测试。放在原项目根目录，在 PyCharm 中直接运行。
沿用附件 device_driver / camera_contol 的登录、发指令和读位置接口。
不抓拍，不检测目标。仅实际硬件执行后才能得出结论。
"""
import csv
import json
import math
import os
import time
from datetime import datetime

# ================= 用户配置 =================
PAN_LEFT = 350.0
PAN_RIGHT = 10.0
REPEATS = 2                     # 每方向两次，共四次正式转动
FIXED_ZOOM = 1.0
POLL_SECONDS = 0.02
TIMEOUT_SECONDS = 30.0
PAN_TOLERANCE = 0.3
TILT_TOLERANCE = 0.3
ZOOM_TOLERANCE = 0.2
STABLE_SECONDS = 0.5
MAX_READ_GAP = 0.30             # 超过此采样间隔，不自动判定最短路径
RESTORE_INITIAL = True
OUTPUT_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           'pan_wrap_results')


def signed_pan_delta(a, b):
    """a -> b 的有符号圆周增量；只适用于足够密集的相邻采样。"""
    return (b - a + 180.0) % 360.0 - 180.0


def read_position(sdk):
    pos = sdk.pos_sdk()
    if pos is None or len(pos) < 3:
        raise RuntimeError('PTZ位置读回失败')
    p, t, z = map(float, pos[:3])
    if not all(math.isfinite(x) for x in (p, t, z)):
        raise RuntimeError('PTZ位置包含无效数值')
    if t > 180.0:
        t -= 360.0
    return [p % 360.0, t, z]


def send_position(sdk, target):
    p, t, z = target
    # 与原程序的 SDK 编码一致。用原有异步发送接口，不使用等待到位封装。
    encoded = [p % 360.0, t if t >= 0.0 else t + 360.0, z]
    if not sdk.send_ptz_once(encoded):
        raise RuntimeError('SDK运动指令发送失败')


def move_and_record(sdk, target, path):
    records = []
    before = read_position(sdk)
    start = time.perf_counter()
    fields = ['elapsed_s', 'pan_deg', 'tilt_deg', 'zoom', 'read_ok', 'error']
    with open(path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        def save(pos, elapsed, error=''):
            row = dict(elapsed_s=elapsed, pan_deg=pos[0] if pos else '',
                       tilt_deg=pos[1] if pos else '', zoom=pos[2] if pos else '',
                       read_ok=bool(pos), error=error)
            writer.writerow(row)
            f.flush()
            records.append(row)

        save(before, 0.0)
        send_position(sdk, target)
        command_seconds = time.perf_counter() - start
        stable_since = None
        arrival_seconds = None
        arrived = False
        while time.perf_counter() - start < TIMEOUT_SECONDS:
            try:
                current = read_position(sdk)
            except Exception as exc:
                save(None, time.perf_counter() - start, repr(exc))
                stable_since = None
                time.sleep(POLL_SECONDS)
                continue
            elapsed = time.perf_counter() - start
            save(current, elapsed)
            within = (abs(signed_pan_delta(current[0], target[0])) <= PAN_TOLERANCE
                      and abs(current[1] - target[1]) <= TILT_TOLERANCE
                      and abs(current[2] - target[2]) <= ZOOM_TOLERANCE)
            if within:
                if stable_since is None:
                    stable_since = elapsed
                if elapsed - stable_since >= STABLE_SECONDS:
                    arrived = True
                    arrival_seconds = stable_since
                    break
            else:
                stable_since = None
            time.sleep(POLL_SECONDS)
    return records, arrived, command_seconds, arrival_seconds


def assess(records, target_pan, arrived, command_seconds, arrival_seconds):
    valid = [r for r in records if r['read_ok']]
    pans = [r['pan_deg'] for r in valid]
    times = [r['elapsed_s'] for r in valid]
    steps = [signed_pan_delta(a, b) for a, b in zip(pans, pans[1:])]
    expected = signed_pan_delta(pans[0], target_pan)
    path_length = sum(abs(x) for x in steps)
    # 350->10 最短路径全部位于零点附近；中间大角度是长路径的直接证据。
    far_positions = [p for p in pans if 45.0 < p < 315.0]
    moving_samples = [p for p in pans[1:]
                      if abs(signed_pan_delta(pans[0], p)) > PAN_TOLERANCE
                      and abs(signed_pan_delta(p, target_pan)) > PAN_TOLERANCE]
    max_gap = max([b-a for a, b in zip(times, times[1:])] or [float('inf')])
    max_step = max([abs(x) for x in steps] or [0.0])
    verdict = 'INCONCLUSIVE'
    if far_positions:
        verdict = 'LONG_ROUTE_OBSERVED'
    elif (arrived and len(moving_samples) >= 2 and max_gap <= MAX_READ_GAP
          and max_step < 45.0 and path_length <= abs(expected) + 3.0
          and abs(sum(steps) - expected) <= 2.0):
        verdict = 'SHORT_ROUTE_SUPPORTED'
    return dict(verdict=verdict, arrived=arrived, start_pan=pans[0],
                target_pan=target_pan, theoretical_short_deg=abs(expected),
                observed_sampled_travel_deg=path_length,
                intermediate_samples=len(moving_samples),
                max_read_gap_s=max_gap, max_sample_step_deg=max_step,
                command_call_s=command_seconds,
                first_stable_arrival_s=arrival_seconds,
                note='采样路径仅为观测证据；采样稀疏或未到位时不认定最短路径。')


def main():
    from device_driver.new_device_instance import get_device
    from camera_contol import base_control_sdk, get_camera_info

    device = get_device()

    class SDKAdapter:
        @staticmethod
        def pos_sdk():
            return get_camera_info.pos_sdk(device)

        @staticmethod
        def send_ptz_once(pos):
            result = base_control_sdk.gotopos_sdk(device, list(pos))
            # 原函数可能没有 return（返回None），不能据此认定发送失败。
            if result is False:
                return False
            return True

    sdk = SDKAdapter()
    out = os.path.join(OUTPUT_ROOT, datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    os.makedirs(out, exist_ok=True)
    initial = read_position(sdk)
    tilt = initial[1]
    results = []
    print('初始PTZ:', initial)
    print('测试350°与10°跨零点往返；固定tilt=', tilt, 'zoom=', FIXED_ZOOM)
    print('结果目录:', out)
    if not (PAN_LEFT == 350.0 and PAN_RIGHT == 10.0):
        raise ValueError('本脚本的自动判定针对350°/10°测试，请保留这两个配置值')
    try:
        for repeat in range(1, REPEATS + 1):
            for start_pan, end_pan in [(PAN_LEFT, PAN_RIGHT), (PAN_RIGHT, PAN_LEFT)]:
                name = 'repeat%02d_%g_to_%g' % (repeat, start_pan, end_pan)
                _, ready, _, _ = move_and_record(
                    sdk, [start_pan, tilt, FIXED_ZOOM],
                    os.path.join(out, name + '_prepare.csv'))
                if not ready:
                    raise RuntimeError('初始位置准备超时：' + name)
                print('\n正式测试:', name)
                records, arrived, command_s, arrival_s = move_and_record(
                    sdk, [end_pan, tilt, FIXED_ZOOM],
                    os.path.join(out, name + '_trajectory.csv'))
                report = assess(records, end_pan, arrived, command_s, arrival_s)
                report.update(test=name, repeat=repeat)
                results.append(report)
                print('判定:', report['verdict'], '采样累计转角:',
                      round(report['observed_sampled_travel_deg'], 3),
                      '度；中间运动采样数:', report['intermediate_samples'])
                with open(os.path.join(out, 'summary.json'), 'w', encoding='utf-8') as f:
                    json.dump(dict(initial_ptz=initial, tests=results), f,
                              ensure_ascii=False, indent=2)
                if not arrived:
                    raise RuntimeError('正式运动未到位，停止后续测试')
    finally:
        if RESTORE_INITIAL:
            try:
                _, restored, _, _ = move_and_record(sdk, initial,
                                                   os.path.join(out, 'restore.csv'))
                print('恢复初始PTZ:', '成功' if restored else '超时，请检查相机位置')
            except Exception as exc:
                print('恢复初始PTZ失败:', repr(exc))
        print('轨迹与判定已保存在:', out)


if __name__ == '__main__':
    main()
