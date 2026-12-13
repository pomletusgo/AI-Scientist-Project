#!/usr/bin/env python3
"""
app_gui.py —— MultiAgent-Scientist 演示前端（Gradio · 深色现代风）

视觉参考 Nano Banana / Google AI Studio 系界面：
深色渐变背景、玻璃拟态卡片、居中英雄区、示例芯片、渐变主按钮。

输入领域 + 文献 PDF/TXT → 一键生成《科学假设与研究计划》
（10 个标准字段，自动附带 md / PDF / Word 三件套下载）

运行:  python app_gui.py
      浏览器打开 http://127.0.0.1:7860
"""

import glob
import hashlib
import json
import os
import shutil
import time

import gradio as gr

from main import run_pipeline
from experiment_runner import run_experiment

# ---------------------------------------------------------------------------
# 生成结果缓存：按「领域 + 文献内容 + 输出选项」哈希，
# 相同输入第二次生成直接秒回上次的三件套，无需重跑流水线。
# 删除 outputs/cache 目录即可清空缓存。
# ---------------------------------------------------------------------------
CACHE_DIR = os.path.join("outputs", "cache")
CACHE_INDEX = os.path.join(CACHE_DIR, "index.json")


def _load_cache_index():
    if os.path.exists(CACHE_INDEX):
        try:
            return json.load(open(CACHE_INDEX, encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _save_cache_index(idx):
    os.makedirs(CACHE_DIR, exist_ok=True)
    json.dump(idx, open(CACHE_INDEX, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)


def _fpath(f):
    """兼容 gradio 4（TemporaryFileWrapper 对象，有 .name）与
    gradio 6（直接给字符串路径）两种返回值。"""
    if isinstance(f, str):
        return f
    return getattr(f, "name", None) or getattr(f, "path", None)


def _cache_key(domain, files, output_format, cloud_train, mode, model):
    h = hashlib.sha256()
    h.update(domain.strip().encode("utf-8"))
    for f in sorted(files, key=_fpath):
        h.update(os.path.basename(_fpath(f)).encode("utf-8"))
        with open(_fpath(f), "rb") as fin:
            for chunk in iter(lambda: fin.read(65536), b""):
                h.update(chunk)
    h.update(("|%s|%s|%s|%s" % (output_format, bool(cloud_train), mode, model.strip())).encode("utf-8"))
    return h.hexdigest()[:16]


def _method_figures():
    """报告总括图（report_figures.json 中「方法论」一节的技术路线图）。
    该图与具体实验案例无关，云端实验模式下也应保留。"""
    try:
        from export_report import load_figures
        return [f for f in load_figures() if f.get("section") == "方法论"]
    except Exception:
        return []

# ---------------------------------------------------------------------------
# 自定义样式：深色渐变 + 玻璃卡片 + 渐变按钮 + 分段控件
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
/* 页面背景：深色渐变 */
body, .gradio-container {
    background: radial-gradient(1200px 600px at 15% -10%, rgba(79,124,255,0.28), transparent 60%),
                radial-gradient(1000px 500px at 110% 10%, rgba(122,92,255,0.20), transparent 55%),
                radial-gradient(900px 700px at 50% 120%, rgba(0,163,163,0.12), transparent 60%),
                #0b1020 !important;
    color: #e5e9f2;
    font-family: "Segoe UI", "PingFang SC", "Microsoft YaHei", system-ui, sans-serif;
}
.gradio-container { max-width: 1000px !important; margin: 0 auto !important; }

/* 英雄区 */
.hero { text-align: center; margin: 6px 0 4px 0; }
.hero h1 {
    font-size: 30px; font-weight: 700; letter-spacing: 0.5px; margin: 0 0 6px 0;
    background: linear-gradient(100deg, #7ea2ff 0%, #b39dff 55%, #6ee7e0 100%);
    -webkit-background-clip: text; background-clip: text; color: transparent;
}
.hero p { color: #9aa5c0; font-size: 14px; margin: 0; }
.badges { display: flex; gap: 8px; justify-content: center; flex-wrap: wrap; margin: 12px 0 2px 0; }
.badge {
    font-size: 12px; color: #b9c6e8; padding: 4px 12px; border-radius: 999px;
    background: rgba(255,255,255,0.06); border: 1px solid rgba(255,255,255,0.12);
}

/* 玻璃卡片 */
.panel {
    background: rgba(255,255,255,0.045) !important;
    border: 1px solid rgba(255,255,255,0.10) !important;
    border-radius: 16px !important; padding: 18px 20px !important;
    box-shadow: 0 8px 30px rgba(0,0,0,0.35);
}
.panel-title {
    font-size: 13px; font-weight: 600; color: #7ea2ff; letter-spacing: 2px;
    text-transform: uppercase; margin: 2px 0 8px 2px;
}

/* 标签与输入 */
label, .wrap label span { color: #c6cfe4 !important; font-size: 13px; }
textarea, input[type="text"], .file-dropzone {
    background: rgba(11,16,32,0.65) !important; color: #e5e9f2 !important;
    border: 1px solid rgba(255,255,255,0.14) !important; border-radius: 10px !important;
}
textarea::placeholder, input::placeholder { color: #5d6a8c !important; }
textarea:focus, input[type="text"]:focus { border-color: #7ea2ff !important; }

/* 分段控件（单选组） */
.radio-group { display: flex !important; gap: 8px; flex-wrap: wrap; }
.radio-group .wrap {
    background: rgba(255,255,255,0.05) !important; border: 1px solid rgba(255,255,255,0.12) !important;
    border-radius: 10px !important; padding: 7px 14px !important;
}
.radio-group .wrap.selected { border-color: #7ea2ff !important; background: rgba(79,124,255,0.16) !important; }
.radio-group input[type="radio"] { accent-color: #7ea2ff; }

/* 示例芯片 */
.examples { margin-top: 2px; }
.examples .example {
    background: rgba(255,255,255,0.06) !important; color: #b9c6e8 !important;
    border: 1px solid rgba(255,255,255,0.14) !important; border-radius: 999px !important;
    font-size: 12.5px !important; padding: 5px 14px !important;
}
.examples .example:hover { border-color: #7ea2ff !important; color: #dbe4ff !important; }

/* 主按钮 */
button.primary {
    background: linear-gradient(120deg, #4f7cff 0%, #7a5cff 100%) !important;
    border: none !important; border-radius: 12px !important;
    font-weight: 600 !important; font-size: 15px !important; letter-spacing: 1px;
    padding: 12px 0 !important; color: #fff !important;
    box-shadow: 0 6px 22px rgba(79,124,255,0.45);
    transition: all .18s ease;
}
button.primary:hover {
    box-shadow: 0 8px 30px rgba(122,92,255,0.6);
    transform: translateY(-1px);
}

/* 下载按钮 */
.download-row { gap: 10px; }
.download-row .file-preview {
    background: rgba(255,255,255,0.05) !important;
    border: 1px solid rgba(255,255,255,0.12) !important; border-radius: 12px !important;
}
.download-row .file-preview .filename, .download-row .file-preview .preview {
    color: #c6cfe4 !important;
}

/* 报告预览卡片 */
.preview-panel { min-height: 200px; }
.preview-panel .prose { color: #d7ddec !important; }
.preview-panel h2 { color: #8fb0ff !important; border-bottom: 1px solid rgba(255,255,255,0.15); padding-bottom: 4px; }
.preview-panel h3 { color: #b9c6e8 !important; }
.preview-panel hr { border-color: rgba(255,255,255,0.12) !important; }
.preview-panel img { border-radius: 8px; }

/* 页脚 */
.footer { text-align: center; color: #5d6a8c; font-size: 12px; margin-top: 14px; }

/* 进度条 */
.progress-wrap { border: none !important; background: transparent !important; }
"""


def generate(domain, files, mode, model, output_format, cloud_train, progress=gr.Progress()):
    if not domain or not domain.strip():
        return "## ⚠️ 请先填写研究领域", None, None, None, None

    # ---- 缓存检查：相同输入直接返回上次生成结果 ----
    cache_idx = _load_cache_index()
    key = None
    if files:
        key = _cache_key(domain, files, output_format, cloud_train, mode, model)
        entry = cache_idx.get(key)
        need = ["md", "pdf", "docx"] + (["tex"] if output_format in ("paper", "both") else [])
        if entry and all(os.path.exists(entry.get(ext, "")) for ext in need):
            try:
                report_text = open(entry["report"], encoding="utf-8").read()
                progress(1.0, desc="命中缓存，直接返回上次结果")
                return ("\n\n> ⚡ 已命中缓存：直接返回上次生成结果（生成时间 "
                        + entry.get("created", "未知")
                        + "）。删除 outputs/cache 目录可清空缓存。\n\n"
                        + report_text,
                        entry["md"], entry["pdf"], entry["docx"],
                        entry.get("tex"))
            except Exception as e:
                print("[GUI] 缓存读取失败，重新生成:", e)

    progress(0.05, desc="准备输入文献...")
    # 把上传的文件落到 outputs/uploads/
    upload_dir = os.path.join("outputs", "uploads")
    os.makedirs(upload_dir, exist_ok=True)
    sources = []
    if files:
        for f in files:
            dst = os.path.join(upload_dir, os.path.basename(_fpath(f)))
            with open(_fpath(f), "rb") as fin, open(dst, "wb") as fout:
                fout.write(fin.read())
            sources.append(dst)
    if not sources:
        return "## ⚠️ 请至少上传一篇文献 PDF/TXT", None, None, None, None

    progress(0.15, desc="六智能体流水线运行中（问题分析 → 知识整合 → 文献检索 → 方法设计 → 实验规划 → 综合写作）")
    model_arg = model.strip() or None
    # 开启云端实验时，先不嵌入静态案例结果图（避免旧案例图与新领域不匹配），
    # 但保留「方法论」总括图（通用技术路线图，与新领域无关）
    report = run_pipeline(
        literature_sources=sources,
        domain=domain.strip(),
        output_dir="outputs",
        mode=mode,
        model_override=model_arg,
        output_paper=(output_format in ("paper", "both")),
        figures=_method_figures() if cloud_train else None,
    )

    if cloud_train:
        progress(0.4, desc="☁️ 云端真实实验：检测服务器并执行训练...")
        raw_paths = sorted(glob.glob("outputs/raw_data_*.json"),
                           key=os.path.getmtime, reverse=True)
        if raw_paths:
            exp = run_experiment(domain.strip(), raw_paths[0], "outputs",
                                 use_server=True, progress=progress)
            progress(0.9, desc=f"重建三件套（嵌入 {exp['backend']} 实验图 + 方法总括图）...")
            try:
                from main import assemble_report
                from export_report import report_to_pdf, report_to_docx
                raw = json.load(open(raw_paths[0], encoding="utf-8"))
                all_figs = exp["figures"] + _method_figures()
                report = assemble_report(raw, figures=all_figs)
                latest_md = sorted(glob.glob("outputs/hypothesis_report_*.md"),
                                   key=os.path.getmtime, reverse=True)[0]
                base = latest_md.rsplit(".", 1)[0]
                open(latest_md, "w", encoding="utf-8").write(report)
                try:
                    report_to_pdf(report, base + ".pdf", base_dir=os.path.abspath("outputs"))
                except Exception as e:
                    print("[GUI] PDF 重建失败（旧 PDF 可能被查看器占用）:", e)
                report_to_docx(raw, base + ".docx", figures=all_figs)
                print(f"[GUI] 云端实验完成: backend={exp['backend']}, 嵌入 {len(all_figs)} 张图")
            except Exception as e:
                print("[GUI] 实验图嵌入失败:", e)
        else:
            print("[GUI] 未找到 raw_data，跳过云端实验")

    progress(0.95, desc="导出 PDF / Word ...")
    # 找到本次生成的三件套
    latest = {}
    for ext in ("md", "pdf", "docx"):
        cands = sorted(glob.glob(f"outputs/hypothesis_report_*.{ext}"),
                       key=os.path.getmtime, reverse=True)
        if cands:
            latest[ext] = cands[0]
    # paper/both 模式还会生成完整论文 LaTeX
    if output_format in ("paper", "both"):
        tex_cands = sorted(glob.glob("outputs/full_paper_*.tex"),
                           key=os.path.getmtime, reverse=True)
        if tex_cands:
            latest["tex"] = tex_cands[0]

    # ---- 写入缓存：下次相同输入秒回 ----
    if key:
        try:
            entry = {"created": time.strftime("%Y-%m-%d %H:%M:%S"),
                     "domain": domain.strip()}
            for ext, path in latest.items():
                if path and os.path.exists(path):
                    dst = os.path.join(CACHE_DIR, key + "." + ext)
                    shutil.copy(path, dst)
                    entry[ext] = dst
            report_file = os.path.join(CACHE_DIR, key + ".report.md")
            with open(report_file, "w", encoding="utf-8") as fout:
                fout.write(report)
            entry["report"] = report_file
            cache_idx[key] = entry
            _save_cache_index(cache_idx)
            print("[GUI] 已写入缓存:", key)
        except Exception as e:
            print("[GUI] 缓存写入失败:", e)

    progress(1.0, desc="完成")
    return (
        report,
        latest.get("md"),
        latest.get("pdf"),
        latest.get("docx"),
        latest.get("tex"),
    )


EXAMPLES = [
    ["肠道菌群与癌症免疫治疗"],
    ["引力光线偏折的启发式推导与物理教学"],
    ["机器学习辅助材料微观结构建模"],
    ["行星反照率与全球温度飙升"],
]

with gr.Blocks(title="MultiAgent-Scientist 科学假设生成系统") as demo:
    # ---------- 英雄区 ----------
    gr.HTML("""
    <div class="hero">
      <h1>🧪 MultiAgent-Scientist</h1>
      <p>输入一篇原论文，六智能体协作产出可验证的《科学假设与研究计划》——md / PDF / Word 一键导出</p>
      <div class="badges">
        <span class="badge">⚡ Qwen 千问 · 阿里云百炼</span>
        <span class="badge">🤝 六智能体流水线</span>
        <span class="badge">🔍 OpenAlex 文献检索</span>
        <span class="badge">🧭 TRIZ 创新推导</span>
      </div>
    </div>
    """)

    # ---------- 输入卡片 ----------
    with gr.Column(elem_classes="panel"):
        gr.HTML('<div class="panel-title">① 输入</div>')
        domain = gr.Textbox(
            label="研究领域",
            placeholder="描述你想研究的领域，例如：肠道菌群与癌症免疫治疗",
            lines=1, max_lines=2,
        )
        gr.Examples(EXAMPLES, inputs=[domain], label=None)
        files = gr.Files(label="原论文 PDF / TXT（可多选）", file_types=[".pdf", ".txt"])
        with gr.Row():
            mode = gr.Radio(["dashscope", "local"], value="dashscope",
                            label="模型接入",
                            info="dashscope = 阿里云百炼（正式参赛通道）")
            model = gr.Textbox(label="模型名称（留空用默认）", value="",
                               placeholder="qwen-plus / qwen-max / qwen-turbo")
            output_format = gr.Radio(["report", "paper", "both"], value="report",
                                     label="输出内容",
                                     info="report = 10 字段研究计划")
            cloud_train = gr.Checkbox(value=False,
                                      label="☁️ 云端真实实验",
                                      info="已配置服务器且匹配案例时执行实验，否则生成模拟数据；模拟结果不代表真实实验。")
        btn = gr.Button("🚀 生成科学假设与研究计划", variant="primary")

    # ---------- 输出卡片 ----------
    with gr.Column(elem_classes="panel preview-panel"):
        gr.HTML('<div class="panel-title">② 报告预览</div>')
        md_out = gr.Markdown()
        with gr.Row(elem_classes="download-row"):
            dl_md = gr.File(label="📄 Markdown 版")
            dl_pdf = gr.File(label="📕 PDF 版")
            dl_docx = gr.File(label="📘 Word 版")
            dl_tex = gr.File(label="📖 论文 LaTeX 版（paper/both 模式）")

    gr.HTML('<div class="footer">MultiAgent-Scientist · 挑战杯 XH-202619 · 生成内容与参考文献需人工核验</div>')

    btn.click(generate, [domain, files, mode, model, output_format, cloud_train],
              [md_out, dl_md, dl_pdf, dl_docx, dl_tex])


if __name__ == "__main__":
    demo.queue().launch(server_name="127.0.0.1", server_port=7860, show_error=True, css=CUSTOM_CSS)
