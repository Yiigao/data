#!/usr/bin/env python3
"""按v3日志识别图片任务，测量SCP上传耗时与CPU（Linux/Android，标准库）。

离线预览，不连接远端：
  python3 measure_scp_upload_v3.py --input ~/simple_results_v3 --dry-run
实际测量（需另行执行）：
  python3 measure_scp_upload_v3.py --input ~/simple_results_v3 --host my-server --remote-dir /data/capture_uploads

只选择rounds.jsonl中completed的方法轮次，排除common_detection。
每任务上传wide.jpg及detail_*.jpg；按批次/方法/场景选前2轮，0表示全部。
上传CPU包含Python控制进程与SCP/SSH子进程；进程CPU逐条按逻辑核数归一化。
setup与upload分开计时，上传包含SCP启动、认证、传输和退出。
密钥认证、主机密钥校验、默认SCP协议、禁用连接复用与压缩均沿用旧脚本。
"""
import argparse
import csv
import json
import math
import os
import re
import resource
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from summarize_upload_stats_v3 import summarize, write_csv


def discover(root, wide_name='wide.jpg', pattern='detail_*.jpg'):
    root = root.expanduser().resolve()
    tasks, skipped, seen = [], [], set()
    for log in sorted(root.rglob('rounds.jsonl')):
        if 'common_detection' in log.relative_to(root).parts:
            continue
        batch = log.parent
        for line in log.read_text(encoding='utf-8-sig').splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            method, scene, rnd = record['method'], record['scene'], int(record['round'])
            if rnd < 1 or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', method):
                raise ValueError(f'非法方法或轮次：{log}: {method}, {rnd}')
            key = (str(batch.resolve()), method, scene, rnd)
            if key in seen:
                raise ValueError(f'重复方法轮次：{key}')
            seen.add(key)
            identity = dict(batch=batch.name, batch_source=str(batch.resolve()), method=method, scene=scene, round=rnd)
            if record['status'] != 'completed':
                skipped.append(dict(identity, status=record['status']))
                continue
            folder = batch/f'round_{rnd:03d}'/method
            wide = folder/wide_name
            if not wide.is_file():
                raise ValueError(f'缺少广角图：{wide}')
            details = sorted(p for p in folder.glob(pattern) if p.is_file() and p != wide)
            files = [wide, *details]
            if len(details) != int(record['captures']):
                raise ValueError(f'图片数与captures不符：{folder}: {len(details)} != {record["captures"]}')
            for p in files:
                if not p.resolve().is_relative_to(root):
                    raise ValueError(f'图片链接指向输入目录外：{p}')
            tasks.append(dict(identity, source=folder.relative_to(root).as_posix(),
                              detections=record.get('detections', 'NA'), files=files,
                              file_count=len(files), detail_count=len(details), bytes=sum(p.stat().st_size for p in files)))
    if not tasks:
        raise ValueError(f'未找到有图片的完整v3方法轮次：{root}')
    return tasks, skipped


def select_rounds(tasks, limit):
    groups = defaultdict(list)
    for row in tasks:
        groups[row['batch_source'], row['method'], row['scene']].append(row)
    selected = []
    for rows in groups.values():
        rows = sorted(rows, key=lambda r: r['round'])
        selected.extend(rows[:limit] if limit else rows)
    order = {'ptz-nova': 0, 'ogsoa-gro': 1}
    return sorted(selected, key=lambda r: (r['batch_source'], r['scene'], r['round'], order.get(r['method'], 2), r['method']))


def cpu_snapshot():
    # /proc/stat前8列已包含guest，不能再加guest/guest_nice。
    with Path('/proc/stat').open() as f:
        fields = f.readline().split()
    if fields[0] != 'cpu' or len(fields) < 5:
        raise RuntimeError('无法读取/proc/stat的整机CPU计数')
    ticks = [int(v) for v in fields[1:9]]
    own = resource.getrusage(resource.RUSAGE_SELF)
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    return (own.ru_utime + own.ru_stime, children.ru_utime + children.ru_stime,
            sum(ticks), ticks[3] + (ticks[4] if len(ticks) > 4 else 0))


def utc(ns):
    return datetime.fromtimestamp(ns/1e9, timezone.utc).isoformat()


def command(cmd, timeout):
    """完整回收命令后读取子进程CPU，避免只测到Python等待时的低占用。"""
    cores = os.cpu_count() or 1
    with tempfile.TemporaryFile() as error_file:
        start_ns = time.time_ns()
        before = cpu_snapshot()
        start = time.perf_counter()
        proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                stderr=error_file, start_new_session=True)
        timed_out = False
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
        except BaseException:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
            raise
        elapsed = time.perf_counter() - start
        after = cpu_snapshot()
        end_ns = time.time_ns()
        error_file.seek(0, os.SEEK_END)
        error_file.seek(max(0, error_file.tell()-4000))
        error = error_file.read().decode('utf-8', errors='replace')
    own, children, total, idle = [b-a for a, b in zip(before, after)]
    cpu_s = own + children
    raw = 100*cpu_s/elapsed if elapsed > 0 else None
    system = 100*(total-idle)/total if total > 0 and 0 <= idle <= total else None
    return dict(returncode=124 if timed_out else proc.returncode, duration_s=elapsed,
                started_utc=utc(start_ns), finished_utc=utc(end_ns), start_unix_ns=start_ns, end_unix_ns=end_ns,
                logical_cpus=cores, controller_cpu_s=own, children_cpu_s=children, process_cpu_s=cpu_s,
                process_cpu_percent=raw, process_machine_percent=raw/cores if raw is not None else None,
                system_cpu_percent=system, system_total_ticks=total, system_idle_ticks=idle,
                error=('timeout\n' if timed_out else '') + error)


def plan_summary(tasks):
    groups = defaultdict(list)
    for task in tasks:
        groups[task['batch'], task['batch_source'], task['method']].append(task)
    return [dict(batch=b, batch_source=s, method=m, method_rounds=len(rs),
                 file_count=sum(r['file_count'] for r in rs), bytes=sum(r['bytes'] for r in rs))
            for (b, s, m), rs in sorted(groups.items())]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--input', type=Path, default=Path.home()/'simple_results_v3')
    ap.add_argument('--output-dir', type=Path, default=Path(__file__).resolve().parent/'outputs'/'scp_upload_v3')
    ap.add_argument('--host')
    ap.add_argument('--remote-dir', help='远端绝对目录，仅允许英文字母、数字、/_-.')
    ap.add_argument('--port', type=int)
    ap.add_argument('--ssh-config', type=Path)
    ap.add_argument('--identity', type=Path)
    ap.add_argument('--repeat', type=int, default=1)
    ap.add_argument('--rounds-per-method', '--rounds-per-scene', dest='rounds_per_method', type=int, default=2,
                    help='每批次/方法/场景选择前N轮，默认2；0为全部')
    ap.add_argument('--timeout', type=float, default=600)
    ap.add_argument('--wide-name', default='wide.jpg')
    ap.add_argument('--detail-pattern', default='detail_*.jpg')
    ap.add_argument('--dry-run', action='store_true', help='只生成清单，无网络、无上传测量值')
    args = ap.parse_args()
    if args.rounds_per_method < 0 or args.repeat < 1 or not math.isfinite(args.timeout) or args.timeout <= 0:
        ap.error('轮数不能为负；repeat和timeout必须为正')
    if args.port is not None and not 1 <= args.port <= 65535:
        ap.error('port范围1–65535')
    root = args.input.expanduser().resolve()
    if not root.is_dir():
        ap.error('--input必须是v3结果根目录或单个批次目录')
    tasks, skipped = discover(root, args.wide_name, args.detail_pattern)
    tasks = select_rounds(tasks, args.rounds_per_method)
    if not args.dry_run:
        if not args.host or not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.@-]*', args.host):
            ap.error('--host必须是SSH主机别名或user@hostname')
        if not args.remote_dir or not re.fullmatch(r'/[A-Za-z0-9_./-]*', args.remote_dir):
            ap.error('--remote-dir必须是绝对路径，仅支持英文字母、数字、/_-.')
        if not shutil.which('ssh') or not shutil.which('scp'):
            ap.error('需要安装ssh和scp')
        cpu_snapshot()
    session = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:8]
    out = args.output_dir.expanduser()/session
    out.mkdir(parents=True)
    (out/'manifest.json').write_text(json.dumps([{**r, 'files':list(map(str, r['files']))} for r in tasks], ensure_ascii=False, indent=2), encoding='utf-8')
    (out/'skipped_rounds.json').write_text(json.dumps(skipped, ensure_ascii=False, indent=2), encoding='utf-8')
    write_csv(out/'upload_plan_by_batch_method.csv', plan_summary(tasks))
    (out/'settings.json').write_text(json.dumps({**vars(args), 'session':session,
        'measurement_kind':'dry_run_plan_only' if args.dry_run else 'scp_upload',
        'cpu_scope':'Python controller + reaped SCP/SSH children; local system CPU; upload interval only',
        'cpu_normalization':'process_cpu_percent / logical_cpus; duration-weighted summary',
        'timing':'upload_s includes SCP startup, authentication, transfer and exit; setup_s is separate',
        'protocol':'local scp default; no compression; no connection multiplexing'}, default=str, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'{len(tasks)}个方法轮次，{len(plan_summary(tasks))}个批次/方法分组，{sum(r["file_count"] for r in tasks)}个文件。')
    print(out)
    if args.dry_run:
        print('仅生成离线清单；未连接远端，未生成上传耗时或CPU实测值。')
        return
    common = ['-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes', '-o', 'ConnectTimeout=20',
              '-o', 'ControlMaster=no', '-o', 'ControlPath=none', '-o', 'Compression=no']
    if args.ssh_config:
        common += ['-F', str(args.ssh_config.expanduser().resolve())]
    if args.identity:
        common += ['-i', str(args.identity.expanduser().resolve())]
    ssh_port = ['-p', str(args.port)] if args.port is not None else []
    scp_port = ['-P', str(args.port)] if args.port is not None else []
    identity_fields = ['batch','batch_source','method','scene','round','source','detections','file_count','detail_count','bytes']
    cpu_fields = ['logical_cpus','controller_cpu_s','children_cpu_s','process_cpu_s','process_cpu_percent',
                  'process_machine_percent','system_cpu_percent','system_total_ticks','system_idle_ticks']
    fields = identity_fields + ['repeat','remote_path','setup_started_utc','setup_finished_utc','setup_s',
        'upload_started_utc','upload_finished_utc','upload_start_unix_ns','upload_end_unix_ns','upload_s'] + cpu_fields + ['status','returncode','error']
    record_count = 0
    try:
        with (out/'upload_rounds.csv').open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            f.flush()
            for repeat in range(1, args.repeat+1):
                for i, task in enumerate(tasks, 1):
                    remote = f'{args.remote_dir.rstrip("/")}/{session}/repeat_{repeat:03d}/item_{i:05d}'
                    row = {k:task[k] for k in identity_fields}
                    row.update(repeat=repeat, remote_path=remote, upload_s='NA')
                    setup = command(['ssh', *common, *ssh_port, args.host, 'mkdir -p -- '+shlex.quote(remote)], args.timeout)
                    row.update(setup_started_utc=setup['started_utc'], setup_finished_utc=setup['finished_utc'], setup_s=setup['duration_s'])
                    result = setup
                    if setup['returncode'] == 0:
                        result = command(['scp', '-q', *common, *scp_port, *map(str, task['files']), f'{args.host}:{remote}/'], args.timeout)
                        row.update(upload_started_utc=result['started_utc'], upload_finished_utc=result['finished_utc'],
                                   upload_start_unix_ns=result['start_unix_ns'], upload_end_unix_ns=result['end_unix_ns'], upload_s=result['duration_s'])
                        row.update({k:result[k] for k in cpu_fields})
                        row['status'] = 'ok' if result['returncode'] == 0 else 'upload_failed'
                    else:
                        row['status'] = 'setup_failed'
                    row.update(returncode=result['returncode'], error=result['error'])
                    writer.writerow(row)
                    f.flush()
                    record_count += 1
                    print(f'{repeat}/{args.repeat} {i}/{len(tasks)} {task["batch"]} {task["method"]} {row["status"]} {row["upload_s"]}')
                    if result['returncode'] != 0:
                        raise RuntimeError(f'{row["status"]}: {result["error"]}; 详见{out/"upload_rounds.csv"}')
    finally:
        if record_count:
            _, summary = summarize([out/'upload_rounds.csv'])
            write_csv(out/'upload_summary.csv', summary)


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, ValueError, OSError) as exc:
        print(f'错误：{exc}', file=sys.stderr)
        sys.exit(1)
