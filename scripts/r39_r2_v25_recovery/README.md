# R39 R2 v2.5 队列恢复

此服务等待原队列退出。原队列运行期间不修改训练进程、脚本或数据。原队列退出或主机重启后，服务核对现有训练、评价和配对结果，复用有效结果，继续未完成的实验。原队列的 12 小时限制仍适用于原进程，恢复队列没有总时长上限。

恢复队列使用现有 V100 共享租约，每次租约最多 180 分钟。租约忙时等待，其他失败最多连续重试三次后停止。恢复队列的训练每 200 步原子保存 LoRA 参数、优化器、梯度缩放器和随机状态。重启后从最近完整检查点继续，截去未提交的日志。原队列的训练没有中途检查点，若中断，该轮需从头训练。评价中断后重新执行该轮评价。已完成的原始文件保留，恢复产物放在原运行目录的 recovery 子目录。

恢复队列仅使用原冻结数据和开发面板。原有匹配实验优先复用，扩展实验仍为探索用途。校验失败时停止并保留日志。未授予正式模型资格。

共享租约会将名称匹配 r[0-9]+- 的服务视为训练任务。恢复服务名称必须避开该前缀，防止自身阻塞队列。

安装到约定工作树后，将 mt-pruning-v25-recovery.service 复制到 ~/.config/systemd/user/，运行 systemctl --user daemon-reload 和 systemctl --user enable --now mt-pruning-v25-recovery.service。主机用户启用 linger 时可随重启启动。服务完成后由 complete.json 防止再次运行。可用 systemctl --user status mt-pruning-v25-recovery.service 和 journalctl --user -u mt-pruning-v25-recovery.service 查看状态。需要暂停时先停用服务，再检查共享租约和其临时单元是否仍在运行。

CPU 测试可运行 python -B -m unittest -v test_recovery。GPU 中断恢复仍需在实际训练中观察。
