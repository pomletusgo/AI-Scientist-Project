# MultiAgent-Scientist

面向科研问题发现和研究方案设计的多智能体原型。输入研究领域描述与 PDF / TXT 文献，利用 Qwen 生成结构化研究计划，并可生成 LaTeX 论文初稿。本项目为挑战杯 XH-202619 赛题开发。

## 工作流程

1. 提取文献文本，识别研究问题及已有工作的局限。
2. 使用 TRIZ 矛盾分析和大模型整合研究思路。
3. 通过 OpenAlex 搜索候选文献，去重并按标题相关性筛选。
4. 生成方法、实验设计和研究计划，可选生成论文章节。
5. 通过命令行或 Gradio 页面预览并导出结果。

系统按问题分析、知识整合、方法设计、实验规划、综合写作、论文写作划分六类角色。论文撰写仅在 `paper` 或 `both` 模式执行。

## 快速开始

需要 Python 3.10 及以上、可用模型服务和 OpenAlex 网络连接。

```bash
cd MultiAgent-Scientist
python -m venv .venv
```

Windows PowerShell：

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
$env:DASHSCOPE_API_KEY = "你的百炼 API Key"
python main.py --sources examples/example.txt --domain "材料微观结构建模" --mode dashscope --model qwen-plus --output outputs
```

Linux / macOS：

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
export DASHSCOPE_API_KEY="你的百炼 API Key"
python main.py --sources examples/example.txt --domain "材料微观结构建模" --mode dashscope --model qwen-plus --output outputs
```

也可在运行目录创建 `.env`，参考 [配置示例](MultiAgent-Scientist/.env.example)。启动页面：

```bash
python app_gui.py
```

在本机浏览器访问 `http://127.0.0.1:7860`，填写领域并上传文献。更多选项见[使用说明](MultiAgent-Scientist/README.md)。

## 输出和使用边界

- 默认生成 Markdown 研究计划和结构化中间结果 JSON，并尝试导出 Word 和 PDF。PDF 导出依赖 Windows Microsoft Edge。
- `--output-format both` 额外生成 LaTeX 论文草稿。`paper` 模式当前同样生成研究计划。
- OpenAlex 返回候选文献元数据。模型可能产生错误的事实、引用或推理，生成内容和参考文献需要研究者核验。
- 前端实验选项可以调用自行配置的远程服务器执行预设案例；服务器不可用或未匹配案例时生成明确标记为 `mock` 的模拟数据，模拟数据不能作为真实实验结果。
- `MultiAgent-Scientist/` 是本说明介绍的多智能体应用；仓库根目录和 `AI-Scientist/` 中还保留其他科研流水线与复现材料。

## 离线自检

```bash
cd MultiAgent-Scientist
python test_triz_tools.py
python test_cross_discipline.py
```

这两组测试覆盖 TRIZ 规则和跨学科预设，不需要 API Key。完整生成流程需要模型服务及网络。
