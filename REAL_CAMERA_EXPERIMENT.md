# 真实摄像头路径执行实验

## 已核实的现有数据

- `summary.json` 的 `execution_mode` 为 `simulated`，Fig. 12 使用的是运动模型和每次抓拍 0.1 s 的固定开销，不是真实摄像头实测值。
- 数据包含 285 个场景：19 个目标数量、3 个重叠等级、每个设置 5 个场景。
- 每个场景均保存 PTZ-NOVA、OGSOA-GRO 和 Greedy 的完整 PTZ 路径。
- 现有模拟代码未把返回初始 PTZ 位姿计入 `visit_capture_time_s`。

## 实验程序

`real_camera_route_experiment.py` 直接读取已保存路径，不重新建模或规划。每次运行执行以下流程：

1. 在计时前将摄像头复位到场景的初始 PTZ 位姿；
2. 逐点同步等待摄像头到位，检查实际 PTZ 误差；
3. 等待自动对焦稳定并保存抓拍图像；
4. 记录返回前时间，以便与 Fig. 12 的原模型值比较；
5. 返回初始 PTZ 位姿，并另外记录闭环总时间；
6. 立即追加保存逐点日志，支持中断后继续。

三种方法在每个场景中的执行顺序由固定种子打乱，以减小方法顺序和设备温升带来的系统偏差。

## 摄像头冷却保护

冷却时间不计入路线执行时间。程序默认在每条路线后冷却 3 s，失败后同样冷却 3 s，每累计 10 条路线冷却 10 s。冷却状态保存在 `cooling_state.json` 中；即使程序中断或重启，也会先补足剩余冷却时间再发送下一条摄像头指令。每次冷却安排同时追加到 `cooling_history.jsonl`。

如设备手册要求更长的冷却周期，可通过以下参数调整：

```powershell
--cooldown-between-runs-seconds 3 `
--cooldown-after-failure-seconds 3 `
--extended-cooldown-every-runs 10 `
--extended-cooldown-seconds 10
```

当前代码无法读取设备内部温度，因此该机制属于保守的工作周期保护，不能替代设备自身的过热保护。

## 建议执行顺序

先检查一个场景，不连接或移动摄像头：

```powershell
python .\real_camera_route_experiment.py --target-counts 10 --overlaps low --scenes 0 --dry-run
```

再用同一场景做硬件预实验：

```powershell
python .\real_camera_route_experiment.py --target-counts 10 --overlaps low --scenes 0 --confirm-device-motion
```

检查 `real_camera_results/runs.csv`、逐点 JSON 日志和抓拍图像均正常后，再执行完整实验：

```powershell
python .\real_camera_route_experiment.py --confirm-device-motion
```

完整实验共有 855 条路线。若中断，重新执行同一命令会跳过已经成功完成的路线。失败路线不会被跳过。

如需先做覆盖整个规模范围的分层实验，可使用：

```powershell
python .\real_camera_route_experiment.py --target-counts 10,30,50,70,100 --confirm-device-motion
```

论文主结果建议采用完整实验；分层版本适合作为设备和程序验证，不应在未说明抽样范围的情况下替代完整结果。

## 输出及统计定义

- `runs.jsonl`：不可变的逐次执行原始日志，包含每个路径点的目标/实际 PTZ、运动耗时、对焦耗时、SDK 抓拍调用耗时、文件就绪等待耗时、抓拍并保存总耗时和成功状态。
- `runs.csv`：每条路线一行，便于检查和制图。
- `aggregated_results.csv`：按目标数、重叠等级和方法汇总；`sample_std` 是跨场景/重复执行的样本标准差。
- `measured_open_route_total_s`：从第一个路径指令开始，到最后一次抓拍完成；与当前 Fig. 12 的模型统计范围最接近。
- `measured_closed_route_total_s`：在上述时间基础上包含返回初始 PTZ 位姿；适用于论文对“闭合路径”的定义。
- `capture_sdk_time_s`：单张图片从调用摄像头抓拍接口到接口返回的时间；该 SDK 在同一次调用中完成抓拍、JPEG 编码和保存，无法进一步可靠拆分为纯曝光时间与纯磁盘写入时间。
- `image_save_wait_time_s`：抓拍接口返回后，等待图片文件存在且大小大于 0 的额外时间。
- `image_capture_and_save_time_s`：以上两部分之和，是单张图片完整的抓拍并保存时间。路线级总和记录为 `measured_image_capture_and_save_s`。

正式报告前，应明确选择其中一个计时范围作为主指标；另一个可作为补充结果。不要把模型计算值继续称为 measured execution time。
