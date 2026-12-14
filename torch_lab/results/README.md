# A 组实验记录

[metrics.csv](metrics.csv) 为统一格式的基准表。[environment.json](environment.json) 保留原目录名和环境参数。基准与调参分开记录。

- baseline_raw 保存基准计时，单位为纳秒。changes 的 index 是从 0 开始的 CIFAR-10 测试集索引。
- threads_initial 为三轮粗调，threads_fine 和 threads_repeat 为相同参数的两次五轮测试。原始波动均保留。
- batch 为单线程批量测试。reference 记录每组前后的固定参考耗时。probe 为独立运行的进程 CPU 时间诊断。
- raw、rounds、summary 分别表示逐次、逐轮和汇总数据。时间列 ms 表示毫秒，images_s 表示每秒图片数。
