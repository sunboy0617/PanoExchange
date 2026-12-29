# 样例说明

请先按[根目录 README](../README.md)安装统一环境并配置模型路径。
2/3/4-agent 样例均已包含首帧、完整 caption 和相机轨迹，无需重新标注 caption。
目前训练权重尚未公开；仅下载代码和样例输入不能完成端到端生成。

```bash
GPU=0 bash scripts/inference/demo_2agent.sh
GPU=0 bash scripts/inference/demo_3agent.sh
GPU=0 bash scripts/inference/demo_4agent.sh
```

每个命令使用一张 GPU。结果保存在 `outputs/demos/<example>/`，缓存保存在
`cache/demos/<example>/`，这两类文件不随仓库发布。
详细参数见[英文样例说明](README.md)。
