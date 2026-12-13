# 使用说明

安装和快速开始见[项目首页](../README.md)。

## 命令行

```bash
python main.py --sources examples/example.txt --domain "材料微观结构建模" --domain-en "material microstructure modeling" --mode dashscope --model qwen-plus --output outputs --output-format both
```

`--sources` 支持多个 PDF、TXT、Markdown、目录或直接文本。每篇文献最多读取前 5000 个字符。`--domain-en` 可指定 OpenAlex 英文检索词。输出目录包含 `hypothesis_report_*.md`、`raw_data_*.json` 和可选的 Word、PDF、LaTeX 文件。论文模板可能需要进一步整理才能编译。

## 模型配置

`dashscope` 使用百炼 OpenAI 兼容接口，`native` 使用 DashScope 原生接口，`local` 使用 OpenAI 兼容的本地服务。参考 `.env.example` 配置。模型调用和文献检索可能产生费用或受到网络限制。

## 可选实验后端

图形界面实验选项首先匹配预设领域。设置 `SCIENTIST_SSH_HOST` 和 `SCIENTIST_REMOTE_WORKDIR` 后，可通过 SSH 执行服务器上的预设案例。案例目录在 `experiment_runner.py` 的 `KNOWN_CASES` 中配置，需自行准备 `experiment.py`、`plot.py`、运行依赖及免交互 SSH/SCP。任务最长等待 40 分钟。

未匹配案例或服务器不可用时，系统生成 `backend: mock` 的模拟结果和图表。默认不开启实验选项。模拟数据仅用于展示流程。

## 主要文件

| 文件 | 用途 |
| --- | --- |
| `main.py` | 文献处理、角色编排、检索和报告组装 |
| `llm_interface.py` | Qwen 接口适配 |
| `triz_tools.py` | TRIZ 参数、矛盾矩阵与工具 |
| `app_gui.py` | Gradio 前端和缓存 |
| `experiment_runner.py` | 可选服务器和模拟实验后端 |
| `export_report.py` | Word / PDF 输出 |
| `test_triz_tools.py`、`test_cross_discipline.py` | 离线规则自检 |
