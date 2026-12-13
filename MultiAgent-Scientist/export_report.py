#!/usr/bin/env python3
"""
export_report.py —— 将《科学假设与研究计划》导出为 PDF / Word

  report_to_pdf (md → 排版 HTML → Edge 无头打印 PDF)
  report_to_docx(all_results → Word 文档, 10 个标准字段带标题层级)
"""

import json
import os
import re
import subprocess
import tempfile
import time

import markdown

EDGE_PATHS = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
]

HTML_CSS = """
<style>
  @page { size: A4; margin: 18mm 16mm; }
  body {
    font-family: "Microsoft YaHei", "SimSun", sans-serif;
    font-size: 10.5pt; line-height: 1.7; color: #1a1a1a;
    max-width: 800px; margin: 0 auto;
  }
  h1 { font-size: 17pt; text-align: center; margin: 0 0 2mm 0; }
  h1 + p { text-align: center; color: #666; font-size: 9pt; }
  h2 {
    font-size: 13pt; margin: 8mm 0 2mm 0; padding-bottom: 1mm;
    border-bottom: 2px solid #0033cc; color: #0033cc;
  }
  h3 { font-size: 11pt; margin: 4mm 0 1mm 0; color: #333; }
  ul, ol { margin: 1mm 0 2mm 0; padding-left: 6mm; }
  li { margin-bottom: 1mm; }
  strong { color: #000; }
  hr { border: none; border-top: 1px solid #ddd; margin: 5mm 0; }
  blockquote { margin: 1mm 0; padding-left: 4mm; border-left: 3px solid #ccc; color: #555; }
  code { font-family: Consolas, monospace; font-size: 9pt; background: #f4f4f4; padding: 0 1mm; }
  em { color: #333; }
  img { display: block; margin: 3mm auto; max-width: 100%; }
  img + em { display: block; text-align: center; font-size: 9pt; color: #555; margin-top: 1mm; }
</style>
"""


def load_figures(output_dir="outputs"):
    """读取 report_figures.json（若存在），返回 figures 列表（含绝对路径与 md 相对路径）"""
    cfg_path = os.path.join(os.getcwd(), "report_figures.json")
    if not os.path.exists(cfg_path):
        return []
    cfg = json.load(open(cfg_path, encoding="utf-8"))
    figures = []
    for sec, items in cfg.items():
        for it in items:
            f = it.get("file", "")
            if not f:
                continue
            abs_p = os.path.abspath(f)
            figures.append({
                "section": sec,
                "abs": abs_p,
                "rel": os.path.relpath(abs_p, os.path.abspath(output_dir)).replace("\\", "/"),
                "caption": it.get("caption", ""),
                "caption_en": it.get("caption_en", ""),
            })
    return figures


def md_to_html(md_text, base_dir=None):
    body = markdown.markdown(md_text, extensions=["extra"])
    if base_dir:
        # 图片相对路径改为绝对路径，保证浏览器能加载
        def _abs(m):
            src = m.group(1)
            if re.match(r"^(https?:|file:|/|[a-zA-Z]:[\\/])", src):
                return m.group(0)
            return f'src="{os.path.join(base_dir, src).replace(os.sep, "/")}"'
        body = re.sub(r'src="([^"]+)"', _abs, body)
    return f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>科学假设与研究计划</title>
{HTML_CSS}
</head><body>
{body}
</body></html>"""


def _find_edge():
    for p in EDGE_PATHS:
        if os.path.exists(p):
            return p
    return None


def html_to_pdf(html_path, pdf_path):
    edge = _find_edge()
    if edge is None:
        raise RuntimeError("未找到 Edge 浏览器，无法打印 PDF")
    url = "file:///" + html_path.replace("\\", "/")
    pdf_path = os.path.abspath(pdf_path)  # Edge 按自身工作目录解析相对路径
    # 每次用独立 profile，避免残留的无头 Edge 进程占用 profile 锁导致静默失败
    profile = os.path.join(tempfile.gettempdir(), f"edge_pdf_profile_{os.getpid()}")
    cmd = [edge, "--headless=new", "--no-sandbox", "--disable-gpu",
           f"--user-data-dir={profile}", "--no-pdf-header-footer",
           f"--print-to-pdf={pdf_path}", url]
    # 先清除可能残留的旧 PDF，避免轮询误判"已生成"
    if os.path.exists(pdf_path):
        os.remove(pdf_path)
    proc = subprocess.run(cmd, capture_output=True, timeout=120)
    if proc.returncode != 0:
        err = (proc.stderr or b"").decode("utf-8", errors="replace")[-600:]
        raise RuntimeError(f"Edge 打印失败 (rc={proc.returncode})：{err}")
    # Edge 启动器进程可能先于浏览器子进程退出，PDF 落盘有延迟 —— 轮询等待
    # （此期间 HTML 源文件保持存活，避免浏览器读取时文件已被清理）
    for _ in range(60):
        if os.path.exists(pdf_path) and os.path.getsize(pdf_path) > 0:
            break
        time.sleep(0.5)
    if not os.path.exists(pdf_path) or os.path.getsize(pdf_path) == 0:
        raise RuntimeError(f"Edge 打印失败 (rc=0)：等待超时，PDF 未生成 {pdf_path}")


def report_to_pdf(md_text, out_pdf, base_dir=None):
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as f:
        f.write(md_to_html(md_text, base_dir=base_dir))
        html_path = f.name
    try:
        html_to_pdf(html_path, out_pdf)
    finally:
        os.unlink(html_path)
    return out_pdf


def report_to_docx(all_results, out_docx, figures=None):
    """从原始 JSON 构建 Word 版《科学假设与研究计划》(10 个标准字段)

    figures: 可选, [{"section": "方法论", "abs": "...", "caption": "图 1:..."}]
    """
    from docx import Document
    from docx.shared import Pt, RGBColor, Inches
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml.ns import qn

    problems = all_results.get("problems", {})
    rationale = all_results.get("rationale", {})
    methods = all_results.get("methods", {})
    experiments = all_results.get("experiments", {})
    writing = all_results.get("writing", {})
    real_papers = all_results.get("real_papers", [])
    figs_by_sec = {}
    for f in (figures or []):
        figs_by_sec.setdefault(f.get("section", ""), []).append(f)

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Microsoft YaHei"
    style.font.size = Pt(10.5)
    style.element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")

    def heading(text, level=1):
        h = doc.add_heading(text, level=level)
        for run in h.runs:
            run.font.color.rgb = RGBColor(0x00, 0x33, 0xCC)
            run.font.name = "Microsoft YaHei"
            run.element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")
        return h

    def para(text, bold=False):
        p = doc.add_paragraph()
        r = p.add_run(text)
        r.bold = bold
        return p

    def add_figures(section):
        for f in figs_by_sec.get(section, []):
            abs_p = f.get("abs", "")
            if not abs_p or not os.path.exists(abs_p):
                continue
            doc.add_picture(abs_p, width=Inches(5.8))
            doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
            cap = doc.add_paragraph()
            cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
            cr = cap.add_run(f.get("caption", ""))
            cr.italic = True
            cr.font.size = Pt(9)

    doc.add_heading("科学假设与研究计划", level=0)
    from datetime import datetime
    para(f"生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # 1. 待研究问题
    heading("1. 待研究问题 (Problem Statement)")
    para(f"核心问题：{problems.get('primary_problem', 'N/A')}", bold=True)
    para("当前领域存在的具体局限性：")
    for i, p in enumerate(problems.get("problems", []), 1):
        para(f"{i}. {p.get('issue', 'N/A')}（严重程度：{p.get('severity', 'N/A')}）", bold=True)
        para(f"    文献依据：{p.get('evidence', 'N/A')}")

    # 2. 解决思路
    heading("2. 解决思路 (Rationale)")
    para(rationale.get("rationale", "N/A"))
    if rationale.get("innovation_angle"):
        heading("创新点", level=2)
        para(rationale.get("innovation_angle"))
    if rationale.get("feasibility"):
        heading("可行性论证", level=2)
        para(rationale.get("feasibility"))

    # 3. 技术手段
    heading("3. 必要的技术手段 (Technical Details)")
    for category, items in methods.get("technical_stack", {}).items():
        heading(category, level=2)
        if isinstance(items, list):
            for item in items:
                doc.add_paragraph(item, style="List Bullet")
        else:
            para(str(items))

    # 4. 数据集
    heading("4. 数据集 (Datasets)")
    ds = experiments.get("datasets", {})
    heading("Source（假设推演依据的历史数据）", level=2)
    src_data = ds.get("source", {})
    para(f"名称：{src_data.get('name', 'N/A')}")
    para(f"来源：{src_data.get('url', 'N/A')}")
    para(f"说明：{src_data.get('description', 'N/A')}")
    heading("Target（验证实验所需的拟采集数据特征）", level=2)
    tgt_data = ds.get("target", {})
    para(f"特征：{', '.join(tgt_data.get('features', []))}")
    para(f"采集方式：{tgt_data.get('collection_method', 'N/A')}")

    # 5-6. 标题 + 摘要
    heading("5. 标题 (Paper Title)")
    para(writing.get("paper_title", "N/A"))
    heading("6. 摘要 (Paper Abstract)")
    para(writing.get("abstract", "N/A"))
    if writing.get("keywords"):
        para("关键词：" + ", ".join(writing.get("keywords", [])))

    # 7. 方法论
    heading("7. 方法论 (Methods)")
    for step, desc in methods.get("methods", {}).items():
        para(f"{step}：{desc}")
    if methods.get("model_architecture"):
        heading("模型架构", level=2)
        para(methods.get("model_architecture"))
    if methods.get("expected_challenges"):
        heading("预期挑战", level=2)
        for c in methods.get("expected_challenges", []):
            doc.add_paragraph(c, style="List Bullet")

    add_figures("方法论")

    # 8. 实验设计
    heading("8. 实验设计 (Experiments)")
    heading("基线对比 (Baselines)", level=2)
    for b in experiments.get("baselines", []):
        doc.add_paragraph(f"{b.get('name', 'N/A')}：{b.get('description', 'N/A')}（选用理由：{b.get('why_chosen', 'N/A')}）",
                          style="List Bullet")
    heading("评估指标 (Metrics)", level=2)
    for m in experiments.get("metrics", []):
        doc.add_paragraph(f"{m.get('name', 'N/A')}：{m.get('formula', 'N/A')}（解读：{m.get('interpretation', 'N/A')}）",
                          style="List Bullet")

    # 9. 实验结果
    heading("9. 实验结果 (Results)")
    er = experiments.get("expected_results", {})
    heading("定量结果（含公式推导）", level=2)
    para(er.get("quantitative", "N/A"))
    heading("定性结果", level=2)
    para(er.get("qualitative", "N/A"))
    heading("实验可行性验证", level=2)
    para(er.get("feasibility_analysis", "N/A"))

    add_figures("实验结果")

    # 10. 参考论文（真实文献）
    heading("10. 参考论文 (References)")
    if real_papers:
        para("以下文献均检索自 OpenAlex 开放学术库，真实可查，严禁虚构。")
        for i, p in enumerate(real_papers[:15], 1):
            line = f"[{i}] {p.get('authors', 'N/A')} ({p.get('year', 'N/A')}). {p.get('title', 'N/A')}. {p.get('venue', 'N/A')}."
            if p.get("doi"):
                line += f" DOI: {p['doi']}"
            para(line)
    else:
        para("（本次运行未检索到真实文献。系统严禁虚构参考文献。）")

    para("本报告由 MultiAgent-Scientist 系统自动生成，基于 Qwen 千问系列大模型；参考文献经 OpenAlex 真实文献库核验。")

    doc.save(out_docx)
    return out_docx
