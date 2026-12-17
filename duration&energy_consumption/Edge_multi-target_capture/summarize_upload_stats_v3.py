#!/usr/bin/env python3
"""汇总 v3 上传实测CSV，按批次、方法分别统计，仅依赖标准库。

python3 summarize_upload_stats_v3.py --input ./outputs/scp_upload_v3/某次会话

输入为 upload_rounds.csv 或包含该文件的目录，不读取抓拍耗时来代替上传实测。
默认每个上传会话独立统计；--merge-sessions 可显式合并会话，仍不跨批次/方法。
耗时取成功测量的算术均值；CPU按upload_s加权，进程CPU先逐条除以logical_cpus。
"""
import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

MISSING = ('', 'NA', 'None', 'null')


def number(value, context):
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f'非法非负数值 {context}: {value}')
    return value


def normalized_process_cpu(row, context):
    value = row.get('process_cpu_percent', '').strip()
    if value in MISSING:
        return 'NA'
    cores = number(row.get('logical_cpus', ''), context + ' logical_cpus')
    if cores <= 0 or not cores.is_integer():
        raise ValueError(f'logical_cpus必须为正整数：{context}')
    return number(value, context + ' process_cpu_percent') / cores


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summarize(files, merge=False):
    groups, details, seen = defaultdict(list), [], set()
    required = {'batch', 'batch_source', 'method', 'scene', 'round', 'source',
                'repeat', 'status', 'upload_s', 'file_count', 'bytes',
                'logical_cpus', 'process_cpu_percent', 'system_cpu_percent'}
    for file in files:
        file = file.resolve()
        with file.open(encoding='utf-8-sig', newline='') as f:
            reader = csv.DictReader(f)
            if not required <= set(reader.fieldnames or []):
                raise ValueError(f'{file} 缺少v3列：{sorted(required-set(reader.fieldnames or []))}')
            for line, raw in enumerate(reader, 2):
                context = f'{file}:{line}'
                row = dict(raw)
                key = (str(file), row['batch_source'], row['method'], row['scene'],
                       int(row['round']), int(row['repeat']))
                if key in seen:
                    raise ValueError(f'{context} 重复测量记录：{key[1:]}')
                seen.add(key)
                row['session'] = 'merged' if merge else str(file)
                row['input_csv'] = str(file)
                if row['status'] == 'ok':
                    row['upload_s'] = number(row['upload_s'], context + ' upload_s')
                    row['file_count'] = number(row['file_count'], context + ' file_count')
                    row['bytes'] = number(row['bytes'], context + ' bytes')
                    row['process_machine_percent'] = normalized_process_cpu(row, context)
                    value = row['system_cpu_percent'].strip()
                    row['system_cpu_percent'] = 'NA' if value in MISSING else number(value, context + ' system_cpu_percent')
                    if row['system_cpu_percent'] != 'NA' and row['system_cpu_percent'] > 100:
                        raise ValueError(f'{context} 整机CPU超过100%')
                details.append(row)
                groups[row['session'], row['batch_source'], row['batch'], row['method']].append(row)
    if not details:
        raise ValueError('输入记录为空；dry-run清单不是上传实测记录。')
    summary = []
    for (session, source, batch, method), rows in sorted(groups.items()):
        ok = [r for r in rows if r['status'] == 'ok']
        times = [r['upload_s'] for r in ok]
        wall = sum(times)
        result = dict(session=session, batch=batch, batch_source=source, method=method,
                      scenes=len({r['scene'] for r in rows}),
                      rounds=len({(r['scene'], r['round']) for r in rows}),
                      attempts=len(rows), successful=len(ok), failed=len(rows)-len(ok),
                      upload_mean_s=statistics.mean(times) if times else 'NA',
                      upload_min_s=min(times) if times else 'NA',
                      upload_max_s=max(times) if times else 'NA',
                      upload_median_s=statistics.median(times) if times else 'NA',
                      mean_files=statistics.mean(r['file_count'] for r in ok) if ok else 'NA',
                      MiB_per_s=sum(r['bytes'] for r in ok)/1048576/wall if wall else 'NA')
        for field, prefix in (('process_machine_percent', 'process_cpu'), ('system_cpu_percent', 'system_cpu')):
            valid = [r for r in ok if r[field] != 'NA' and r['upload_s'] > 0]
            duration = sum(r['upload_s'] for r in valid)
            result[field] = sum(r[field]*r['upload_s'] for r in valid)/duration if duration else 'NA'
            result[prefix+'_valid_measurements'] = len(valid)
            result[prefix+'_valid_duration_s'] = duration
        summary.append(result)
    return details, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, default=Path(__file__).resolve().parent/'outputs'/'upload_statistics_v3')
    parser.add_argument('--merge-sessions', action='store_true')
    args = parser.parse_args()
    src = args.input.expanduser().resolve()
    files = sorted(src.rglob('upload_rounds.csv')) if src.is_dir() else [src]
    if not files:
        parser.error('未找到upload_rounds.csv；需先实际测量，dry-run只生成上传清单。')
    details, summary = summarize(files, args.merge_sessions)
    out = args.output_dir.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out/'upload_round_details.csv', details)
    write_csv(out/'upload_by_batch_method.csv', summary)
    (out/'统计说明.txt').write_text(
        '按上传会话、批次来源和方法分别统计；仅--merge-sessions合并会话，不跨批次或方法。\n'
        '耗时为成功测量的算术均值，包含SCP启动、认证、传输、退出，不含远端建目录setup_s。\n'
        'process_machine_percent=process_cpu_percent/logical_cpus：逐条按核数归一化，表示上传任务占整机CPU容量的百分比。\n'
        '进程范围为Python控制进程及其已回收的SCP/SSH子进程（含子进程已回收的后代），不含远端服务器CPU。\n'
        'system_cpu_percent为本机全部进程的整机CPU占用率，不再除以核心数。\n'
        '两项CPU分别按upload_s加权；缺失值记NA，各自报告有效测量数和有效时长。\n'
        '失败测量保留明细并计数，不作为0参与均值；没有成功测量的组记NA。\n'
        '进程归一化以整机满载为100%；极短区间可能受计数精度影响，读数不截断。\n'
        '每个上传任务包含该方法的wide.jpg及detail_*.jpg，不包含公共检测目录。\n'
        '这些是事后独立上传实验；没有把均值与抓拍耗时相加冒充配对端到端总耗时。\n', encoding='utf-8')
    print(f'读取{len(files)}个CSV、{len(details)}条测量；输出{len(summary)}个批次/方法分组。')
    print(out/'upload_by_batch_method.csv')


if __name__ == '__main__':
    main()
