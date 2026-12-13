#!/usr/bin/env python3
"""
MultiAgent-Scientist：基于 Qwen 的多智能体科学假设生成系统

输入：文献 PDF / 文本 / 领域描述
输出：标准化的《科学假设与研究计划》
"""

import json
import os
import sys
import argparse
import time as time_mod
from datetime import datetime
from llm_interface import create_qwen_client, call_qwen

# Windows 控制台编码容错:任何代码页下中文输出不崩溃(GBK 下正常显示)
if sys.platform == "win32":
    for _s in (sys.stdout, sys.stderr):
        if hasattr(_s, "reconfigure"):
            try:
                _s.reconfigure(errors="replace")
            except Exception:
                pass

# --- 文献搜索（Semantic Scholar API，免费不需要 Key）---
import re
import requests
import backoff

@backoff.on_exception(backoff.expo, requests.exceptions.HTTPError, max_tries=3)
def search_real_papers(query, limit=5):
    """搜索真实论文 —— OpenAlex（免费不限流）"""
    rsp = requests.get(
        "https://api.openalex.org/works",
        params={
            "search": query,
            "per_page": limit,
            "sort": "cited_by_count:desc",
        },
        timeout=15,
    )
    rsp.raise_for_status()
    data = rsp.json()
    papers = []
    for w in data.get("results", []):
        authors = ", ".join([
            a.get("author", {}).get("display_name", "")
            for a in w.get("authorships", [])[:3]
        ])
        papers.append({
            "title": w.get("title", ""),
            "authors": authors,
            "year": w.get("publication_year", ""),
            "venue": w.get("primary_location", {}).get("source", {}).get("display_name", ""),
            "citations": w.get("cited_by_count", 0),
            "doi": w.get("doi", ""),
            "abstract": "",
        })
    return papers


def extract_keywords(literature_text, top_n=12):
    """从英文文献中提取高频实词，用于构建 OpenAlex 检索词（中文无空格无法切词）"""
    import re
    from collections import Counter
    stop = set("""the a an of and or to in for on with is are was were be been being
that this these those it its as at by from we our you your their they he she can may
will would could should not no but if then than so also which who whom such into over
under between among within after before while via using use used based et al have has
had do does did more most some any all both each other new been across order
through above below others another every those where when during without upon per
results methods study data analysis model models approach approaches shown found
show may might could one two three first second third however therefore thus although
because significant patients groups patient group identify identified""".split())
    words = re.findall(r"[A-Za-z][A-Za-z-]{4,}", literature_text.lower())
    c = Counter(w for w in words if w not in stop)
    return [w for w, _ in c.most_common(top_n)]

# ============================================================
# JSON 调用辅助：解析失败（空内容/截断）时以更大预算重试
# ============================================================
def call_json(client, model, messages, mode, temperature=0.7, max_tokens=4096):
    for attempt in (0, 1):
        mt = max_tokens if attempt == 0 else max(max_tokens * 2, 8192)
        msgs = messages
        if attempt == 1:
            msgs = messages + [{
                "role": "user",
                "content": "（系统提示：请直接输出完整 JSON 对象，不要思考过程，不要省略任何字段，"
                           "不要输出 JSON 以外的任何文字。）",
            }]
        resp = call_qwen(msgs, client, model, temperature=temperature, max_tokens=mt, mode=mode)
        parsed = _extract_json(resp)
        if "error" not in parsed:
            return parsed
    return parsed


# ============================================================
# Agent 1: 问题分析 Agent —— 识别领域局限性
# ============================================================
def agent_problem_analysis(client, model, literature_text, domain, mode):
    system = """你是一位资深科研评审专家。你的任务是：
1. 仔细阅读提供的文献内容
2. 识别该领域当前存在的 3-5 个具体局限性或未解决的问题
3. 对每个问题进行清晰表述，并评估其重要性

输出 JSON 格式：
```json
{
  "problems": [
    {"issue": "具体问题描述", "severity": "high/medium/low", "evidence": "从文献中哪里看出来的"}
  ],
  "primary_problem": "最值得研究的一个核心问题"
}
```"""
    prompt = f"""文献内容：
{literature_text[:8000]}

领域：{domain}

请分析上述文献，识别该领域当前存在的具体局限性。"""

    return call_json(client, model,
                     [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                     mode, temperature=0.7)


# ============================================================
# Agent 2: 知识整合 Agent —— TRIZ 矛盾分析 + 关联发现 + 推导创新思路
# ============================================================
def _triz_analysis(domain, primary_problem=""):
    """确定性 TRIZ 前置分析：领域预设矛盾 → 矛盾矩阵 → 推荐发明原理"""
    import triz_tools as triz

    key = (domain + " " + (primary_problem or "")).lower()
    if any(w in key for w in ("microbiome", "cancer", "medicine", "clinical",
                              "patient", "drug", "medical", "菌", "医学", "临床", "肿瘤", "癌")):
        preset = "medicine"
    elif any(w in key for w in ("galaxy", "lens", "astronomy", "star", "planet",
                                "physics", "天文", "物理", "引力")):
        preset = "physics"
    elif any(w in key for w in ("material", "alloy", "polymer", "microstructure",
                                "材料", "合金")):
        preset = "materials"
    elif any(w in key for w in ("climate", "ocean", "ecology", "气候", "生态", "海洋")):
        preset = "environmental"
    elif any(w in key for w in ("chem", "catalysis", "化学", "催化")):
        preset = "chemistry"
    elif any(w in key for w in ("nlp", "language", "text", "语言", "文本")):
        preset = "nlp"
    elif any(w in key for w in ("vision", "image", "图像", "视觉")):
        preset = "vision"
    else:
        preset = "classification"

    analysis = triz.suggest_contradictions(preset, primary_problem)
    lines = []
    for c in analysis.get("contradictions", [])[:3]:
        lines.append(f"- 技术矛盾：{c['statement']}（改善参数 {c['improving']}，恶化参数 {c['worsening']}）")
        prins = c.get("recommended_principles", [])[:4]
        if prins:
            ps = []
            for p in prins:
                if isinstance(p, dict):
                    ps.append(f"原理{p.get('number')} {p.get('name')}")
                else:
                    d = triz.get_principle_detail(p)
                    ps.append(f"原理{p} {d['name']}")
            lines.append(f"  推荐发明原理：{'；'.join(ps)}")
    triz_text = "\n".join(lines) if lines else "(无)"
    return preset, triz_text


def _fmt_triz_principles(prins):
    """把 triz_principles 归一化成 "原理X 名称：如何应用" 字符串列表（兼容模型返回 dict 的情况）"""
    out = []
    for p in prins or []:
        if isinstance(p, dict):
            pr = p.get("principle") or (f"原理{p.get('number')}" if p.get("number") else "")
            ap = p.get("application")
            out.append(f"{pr}：{ap}" if (pr and ap) else str(pr or ap or ""))
        else:
            out.append(str(p))
    return out


def agent_knowledge_integration(client, model, literature_text, problems, domain, mode):
    primary = problems.get("primary_problem", "") if isinstance(problems, dict) else ""
    triz_preset, triz_text = _triz_analysis(domain, primary)

    system = """你是一位跨学科研究科学家，精通 TRIZ（发明问题解决理论）。你的任务是：
1. 基于文献和已识别的问题，关联该领域及相关领域的已有工作
2. 内部运用 TRIZ 方法推导创新思路：把问题改写成研究领域特有的「技术矛盾」
   （改善某参数 A 的同时恶化参数 B），从矛盾矩阵推荐的发明原理中挑选 2-3 个，
   逐一思考如何用该原理破解矛盾
3. 输出完整的逻辑推导链条（Rationale）。重要：必须把 TRIZ 推导结果转写成自然的科研论述，
   全文严禁出现 "TRIZ"、"发明原理"、"技术矛盾"、"原理X/Segmentation" 等字样，
   只呈现推导得出的科学逻辑本身
4. 找出支持该思路的关键参考文献

输出 JSON 格式：
```json
{
  "rationale": "基于矛盾分析与原理应用推导出的解决思路（自然科研语言，无任何 TRIZ 术语）",
  "related_work": [{"title": "...", "authors": "...", "year": 2023, "relevance": "如何相关"}],
  "innovation_angle": "核心创新点是什么（自然科研语言）",
  "feasibility": "为什么这个思路可行"
}
```"""
    prompt = f"""文献内容：{literature_text[:8000]}
领域：{domain}
已识别的问题：{json.dumps(problems, ensure_ascii=False)}

TRIZ 前置分析（领域预设：{triz_preset}，仅供你内部推导参考）：
{triz_text}

请整合知识，用 TRIZ 方法推导创新解决思路，并在输出中以自然科研语言表达，不出现任何 TRIZ 术语。"""

    return call_json(client, model,
                     [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                     mode, temperature=0.8)


# ============================================================
# Agent 3: 方法设计 Agent —— 技术手段 + 实施步骤
# ============================================================
def agent_method_design(client, model, problems, rationale, domain, mode):
    system = """你是一位机器学习/数据科学方法专家。你的任务是：
1. 基于问题和解决思路，设计具体的技术方案
2. 列出验证假设所需的全部技术栈（统计方法、ML模型、深度学习框架等）
3. 给出详细的实施步骤（Methods），包括模型架构或实验流程

输出 JSON 格式：
```json
{
  "technical_stack": {
    "programming": ["Python 3.10", "PyTorch 2.x"],
    "ml_methods": ["具体方法1", "具体方法2"],
    "statistics": ["统计检验方法"],
    "frameworks": ["框架名称"],
    "hardware": ["GPU型号或计算资源需求"]
  },
  "methods": {
    "step_1": "...",
    "step_2": "...",
    "step_3": "...",
    "step_n": "..."
  },
  "model_architecture": "如果涉及神经网络，描述架构设计",
  "expected_challenges": ["可能的困难1", "可能的困难2"]
}
```"""
    prompt = f"""领域：{domain}
问题：{json.dumps(problems, ensure_ascii=False)}
解决思路：{json.dumps(rationale, ensure_ascii=False)}

请设计具体的技术方案和实施步骤。"""

    return call_json(client, model,
                     [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                     mode, temperature=0.6)


# ============================================================
# Agent 4: 实验规划 Agent —— 数据 + 基线 + 指标 + 结果
# ============================================================
def agent_experiment_planning(client, model, problems, rationale, methods, domain, mode):
    system = """你是一位实验设计专家。你的任务是：
1. 设计验证假设所需的完整实验方案
2. 指定 Source 数据（历史数据）和 Target 数据（需采集的数据特征）
3. 确定基线方法（Baselines）和评估指标（Metrics）
4. 在一定范围内进行公式推导或可行性验证，给出预期实验结果

输出 JSON 格式：
```json
{
  "datasets": {
    "source": {"name": "数据集名称", "url": "来源链接", "description": "为什么选这个数据"},
    "target": {"features": ["需要的特征1", "特征2"], "collection_method": "如何采集"}
  },
  "baselines": [
    {"name": "Baseline 1", "description": "...", "why_chosen": "..."}
  ],
  "metrics": [
    {"name": "指标名", "formula": "计算公式", "interpretation": "如何解读"}
  ],
  "expected_results": {
    "quantitative": "预期数值结果（附推导过程）",
    "qualitative": "定性预期",
    "feasibility_analysis": "实验可行性分析"
  }
}
```"""
    prompt = f"""领域：{domain}
问题：{json.dumps(problems, ensure_ascii=False)}
思路：{json.dumps(rationale, ensure_ascii=False)}
方法：{json.dumps(methods, ensure_ascii=False)}

请设计完整的实验方案。"""

    return call_json(client, model,
                     [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                     mode, temperature=0.6)


# ============================================================
# Agent 5: 综合写作 Agent —— 标题 + 摘要 + 整合报告
# ============================================================
def agent_synthesis_writing(client, model, all_results, domain, mode):
    system = """你是一位顶会论文作者和科学作家。你的任务是：
1. 基于前面所有 Agent 的输出，撰写完整的科学假设与研究计划
2. 生成符合学术规范的标题
3. 撰写包含背景、方法、预期结果的完整摘要

输出 JSON 格式：
```json
{
  "paper_title": "符合学术规范的论文标题",
  "abstract": "包含背景、方法、预期结果的完整摘要（200-300字）",
  "keywords": ["关键词1", "关键词2", "关键词3"]
}
```"""
    prompt = f"""所有前置分析结果：
{json.dumps(all_results, ensure_ascii=False, indent=2)}

领域：{domain}

请撰写标题和摘要，整合所有内容。"""

    return call_json(client, model,
                     [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                     mode, temperature=0.7)


# ============================================================
# Agent 6: 论文写作 —— 逐节生成完整学术论文
# ============================================================
def agent_paper_writing(client, model, all_results, domain, mode, real_papers=None):
    """逐节生成论文，每节独立调用，避免 JSON 解析失败"""
    import time

    writing = all_results.get("writing", {})
    title = writing.get("paper_title", "Research Paper")
    abstract = writing.get("abstract", "")

    paper_sections = {}
    section_prompts = [
        ("introduction", f"""Write the Introduction (~500 words) for the paper: "{title}"
Abstract: {abstract}
Problem: {json.dumps(all_results.get('problems', {}), ensure_ascii=False)[:500]}
Include: background, research gap, our proposed approach, contributions as bullet points.
Use \\cite{{...}} for references. Write ONLY the section content, no JSON wrapping."""),

        ("related_work", f"""Write the Related Work (~300 words) for the paper: "{title}"
Rationale: {json.dumps(all_results.get('rationale', {}), ensure_ascii=False)[:500]}
Compare with prior work on this topic. Highlight how our approach differs.
Use \\cite{{...}}. Write ONLY the section content."""),

        ("method", f"""Write the Method section (~500 words) for the paper: "{title}"
Methods: {json.dumps(all_results.get('methods', {}), ensure_ascii=False)[:1000]}
Include mathematical formulation with $$...$$ equations. Describe the approach step by step.
Write ONLY the section content."""),

        ("experimental_setup", f"""Write the Experimental Setup (~300 words) for the paper: "{title}"
Experiments: {json.dumps(all_results.get('experiments', {}), ensure_ascii=False)[:800]}
Describe datasets, baselines, metrics, and implementation details.
Write ONLY the section content."""),

        ("results", f"""Write the Results and Discussion (~400 words) for the paper: "{title}"
Expected Results: {json.dumps(all_results.get('experiments', {}).get('expected_results', {}), ensure_ascii=False)[:800]}
Present expected findings, discuss implications, note limitations honestly.
Write ONLY the section content."""),

        ("conclusion", f"""Write the Conclusion (~200 words) for the paper: "{title}"
Summarize the approach, key contributions, and 2-3 future directions.
Write ONLY the section content."""),
    ]

    system = "You are a paper author at NeurIPS/ICML. Write rigorous academic prose with LaTeX math."

    for i, (name, prompt) in enumerate(section_prompts):
        print(f"    [{i+1}/6] Writing {name}...")
        resp = call_qwen(
            [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            client, model, temperature=0.7, max_tokens=2048, mode=mode
        )
        paper_sections[name] = resp.strip()
        time.sleep(0.5)

    # 参考文献：直接用 Semantic Scholar 原始结果，LLM 不参与
    if real_papers:
        ref_lines = []
        for p in real_papers[:12]:
            ref_lines.append(f"{p['authors']} ({p['year']}). {p['title']}. {p['venue']}.")
        ref_resp = "\n".join(ref_lines)
    else:
        # fallback: LLM 生成
        ref_prompt = "List 5 well-known academic papers in this field. Format: Author (Year). Title. Venue."
        ref_resp = call_qwen(
            [{"role": "system", "content": system}, {"role": "user", "content": ref_prompt}],
            client, model, temperature=0.3, max_tokens=512, mode=mode
        )

    return {**paper_sections, "references_text": ref_resp}


def _latex_figures(figures, section):
    """把指定章节的图片转成 LaTeX figure 块"""
    blocks = []
    for f in (figures or []):
        if f.get("section") != section:
            continue
        rel = f.get("rel", f.get("abs", ""))
        if not rel:
            continue
        # 论文优先用英文图注(pdflatex 可编译);无 caption_en 时回退中文图注
        cap = (f.get("caption_en") or f.get("caption") or "").replace("&", "\\&").replace("%", "\\%")
        label = "fig:" + os.path.basename(rel).split(".")[0]
        blocks.append(
            "\\begin{figure}[htbp]\n"
            "\\centering\n"
            f"\\includegraphics[width=0.85\\linewidth]{{{rel}}}\n"
            f"\\caption{{{cap}}}\n"
            f"\\label{{{label}}}\n"
            "\\end{figure}"
        )
    return "\n".join(blocks)


_UNICODE_SUBSUP = {
    # 下标(Unicode → 普通字符,由 _latex_sanitize 组为数学下标)
    "₀": "0", "₁": "1", "₂": "2", "₃": "3", "₄": "4", "₅": "5", "₆": "6", "₇": "7", "₈": "8", "₉": "9",
    "ᵢ": "i", "ⱼ": "j", "ᵣ": "r", "ᵩ": "\\phi", "ᵤ": "u", "ᵥ": "v", "ₐ": "a", "ₑ": "e", "ₒ": "o", "ₓ": "x",
    # 上标(含正负号,如 3×10⁻⁶)
    "⁰": "0", "¹": "1", "²": "2", "³": "3", "⁴": "4", "⁵": "5", "⁶": "6", "⁷": "7", "⁸": "8", "⁹": "9",
    "⁺": "+", "⁻": "-",
}


def _latex_sanitize(text):
    """把 LLM 正文里的 Unicode 上下标转成可编译的 LaTeX 数学式
    (如 g₀₀ → \(g_{00}\)、10⁻⁶ → \(10^{-6}\));其余符号按 pdflatex + utf8 inputenc 兜底。
    """
    text = (text or "").replace("″", r"$''$").replace("′", r"$'$")

    def _sub_run(m):
        pre, run = m.group(1), m.group(2)
        is_sup = run[0] in "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻"
        body = "".join(_UNICODE_SUBSUP.get(ch, "") for ch in run)
        if not pre:
            return body
        cmd = "^{" if is_sup else "_{"
        return "\\(" + pre + cmd + body + "}\\)"

    return re.sub(r"([A-Za-z0-9]+)?([⁻⁺][0-9⁰¹²³⁴⁵⁶⁷⁸⁹]*|[₀₁₂₃₄₅₆₇₈₉ᵢⱼᵣᵩᵤᵥₐₑₒₓ⁰¹²³⁴⁵⁶⁷⁸⁹]+)",
                  _sub_run, text)


def _strip_dup_header(text, name):
    """去掉 LLM 输出开头重复的章节标题行(如 'Introduction'、'**Method**')"""
    lines = (text or "").split("\n")
    aliases = {name.lower(), name.lower().replace("_", " ")}
    if name == "results":
        aliases.add("results and discussion")
    if lines:
        first = lines[0].strip().strip("*").strip(" .:").lower()
        if first in aliases:
            lines = lines[1:]
    return "\n".join(lines)


def assemble_paper(all_results, figures=None):
    """将论文各章节组装为 LaTeX 文档(可选注入实验图片)"""
    paper = all_results.get("paper", {})
    writing = all_results.get("writing", {})
    # LLM 输出统一转成 pdflatex 可编译内容(Unicode 上下标兜底 + 去掉重复章节标题行)
    title = _latex_sanitize(writing.get("paper_title", "Research Paper"))
    abstract = _latex_sanitize(writing.get("abstract", ""))
    sec = {k: _strip_dup_header(_latex_sanitize(paper.get(k, "")), k) for k in
           ("introduction", "related_work", "method",
            "experimental_setup", "results", "conclusion")}

    # 格式化为 BibTeX 条目
    refs_text = paper.get("references_text", "")
    ref_entries = []
    for i, line in enumerate(refs_text.strip().split("\n"), 1):
        line = line.strip()
        if line and len(line) > 10:
            # 去掉可能的编号前缀
            if line[0].isdigit() and ". " in line[:4]:
                line = line.split(". ", 1)[-1]
            ref_entries.append(f"\\bibitem{{ref{i}}} {line}")

    refs = "\n".join(ref_entries) if ref_entries else "\\bibitem{ref1} Reference list to be completed."

    latex = r"""\documentclass[11pt]{article}
\usepackage[margin=1in]{geometry}
\usepackage{times}\usepackage[T1]{fontenc}\usepackage[utf8]{inputenc}
\usepackage{graphicx}\usepackage{amsmath,amssymb}\usepackage{hyperref}\usepackage{booktabs}
\title{""" + title + r"""}
\author{MultiAgent-Scientist \\ Based on Qwen Series}
\date{\today}
\begin{document}
\maketitle
\begin{abstract}
""" + abstract + r"""
\end{abstract}
\section{Introduction}
""" + sec["introduction"] + r"""
\section{Related Work}
""" + sec["related_work"] + r"""
\section{Method}
""" + sec["method"] + "\n" + _latex_figures(figures, "方法论") + r"""
\section{Experimental Setup}
""" + sec["experimental_setup"] + r"""
\section{Results and Discussion}
""" + sec["results"] + "\n" + _latex_figures(figures, "实验结果") + r"""
\section{Conclusion}
""" + sec["conclusion"] + r"""
\begin{thebibliography}{99}
""" + refs + r"""
\end{thebibliography}
\end{document}"""

    return latex


# ============================================================
# 辅助函数
# ============================================================
def _first_json_block(text):
    """返回从第一个 { 到其匹配 } 的子串（丢弃 JSON 对象之后的多余文字）"""
    s = text.find("{")
    if s < 0:
        return text
    depth = 0
    in_str = False
    esc = False
    for i in range(s, len(text)):
        c = text[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        else:
            if c == '"':
                in_str = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    return text[s:i + 1]
    return text[s:]


def _extract_json(text):
    """从 LLM 回复中提取 JSON（含常见损坏修复）"""
    import re
    # 尝试 ```json ... ``` 格式
    m = re.search(r'```json\s*(.*?)\s*```', text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            pass
    # 尝试直接解析
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # 尝试第一个完整 JSON 块（容忍 JSON 后多余文字）
    block = _first_json_block(text)
    try:
        return json.loads(block)
    except json.JSONDecodeError:
        pass
    # 修复尾逗号 + 字符串内裸换行（strict=False 允许控制字符）
    fixed = re.sub(r',\s*([}\]])', r'\1', block)
    try:
        return json.loads(fixed, strict=False)
    except json.JSONDecodeError:
        pass
    # 通用 JSON 修复库（修复未转义引号、截断等）
    try:
        from json_repair import repair_json
        obj = repair_json(text)
        if isinstance(obj, str):
            obj = json.loads(obj)
        return obj
    except Exception:
        pass
    return {"raw_output": text, "error": "无法解析 JSON"}


def load_literature(sources):
    """加载文献：PDF / TXT / 直接文本"""
    texts = []
    for src in sources:
        if os.path.isfile(src):
            if src.endswith('.pdf'):
                try:
                    import pymupdf4llm
                    text = pymupdf4llm.to_markdown(src)
                except:
                    import pymupdf
                    doc = pymupdf.open(src)
                    text = "\n".join(page.get_text() for page in doc)
                texts.append(text[:5000])  # 每篇限制 5000 字
            elif src.endswith('.txt') or src.endswith('.md'):
                with open(src, 'r', encoding='utf-8') as f:
                    texts.append(f.read()[:5000])
        elif os.path.isdir(src):
            for fname in os.listdir(src):
                if fname.endswith('.pdf') or fname.endswith('.txt'):
                    texts.extend(load_literature([os.path.join(src, fname)]))
        else:
            if src.lower().endswith((".pdf", ".txt", ".md")):
                raise FileNotFoundError(f"文献文件不存在: {src}")
            texts.append(src[:5000])  # 直接当作文本
    return "\n\n---\n\n".join(texts)


def assemble_report(all_results, figures=None):
    """组装最终报告 —— 严格对齐《生成结果规范》的 10 个标准化字段

    figures: 可选, [{"section": "方法论", "rel": "figures/x.png",
                      "abs": "绝对路径", "caption": "图 1:..."}]
    图片插入到对应小节末尾。
    """
    problems = all_results.get("problems", {})
    rationale = all_results.get("rationale", {})
    methods = all_results.get("methods", {})
    experiments = all_results.get("experiments", {})
    writing = all_results.get("writing", {})
    real_papers = all_results.get("real_papers", [])

    report = f"""# 科学假设与研究计划
*生成时间：{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}*

---

## 1. 待研究问题 (Problem Statement)
**核心问题**：{problems.get('primary_problem', 'N/A')}

当前领域存在的具体局限性：
"""
    for i, p in enumerate(problems.get('problems', []), 1):
        report += f"\n{i}. **{p.get('issue', 'N/A')}**（严重程度：{p.get('severity', 'N/A')}）\n   - 文献依据：{p.get('evidence', 'N/A')}\n"

    report += f"""

---

## 2. 解决思路 (Rationale)
{rationale.get('rationale', 'N/A')}
"""
    if rationale.get('innovation_angle'):
        report += f"\n### 创新点\n{rationale.get('innovation_angle')}\n"
    if rationale.get('feasibility'):
        report += f"\n### 可行性论证\n{rationale.get('feasibility')}\n"

    report += """
---

## 3. 必要的技术手段 (Technical Details)
"""
    tech = methods.get('technical_stack', {})
    for category, items in tech.items():
        report += f"\n### {category}\n"
        if isinstance(items, list):
            for item in items:
                report += f"- {item}\n"
        else:
            report += f"{items}\n"

    report += f"""

---

## 4. 数据集 (Datasets)
### Source（假设推演依据的历史数据）
"""
    ds = experiments.get('datasets', {})
    src_data = ds.get('source', {})
    report += f"- **名称**：{src_data.get('name', 'N/A')}\n"
    report += f"- **来源**：{src_data.get('url', 'N/A')}\n"
    report += f"- **说明**：{src_data.get('description', 'N/A')}\n"

    report += f"""
### Target（验证实验所需的拟采集数据特征）
"""
    tgt_data = ds.get('target', {})
    report += f"- **特征**：{', '.join(tgt_data.get('features', []))}\n"
    report += f"- **采集方式**：{tgt_data.get('collection_method', 'N/A')}\n"

    report += f"""

---

## 5. 标题 (Paper Title)
{writing.get('paper_title', 'N/A')}

---

## 6. 摘要 (Paper Abstract)
{writing.get('abstract', 'N/A')}

**关键词**：{', '.join(writing.get('keywords', []))}

---

## 7. 方法论 (Methods)
"""
    for step, desc in methods.get('methods', {}).items():
        report += f"\n**{step}**：{desc}\n"

    if methods.get('model_architecture'):
        report += f"""
### 模型架构
{methods.get('model_architecture')}
"""
    if methods.get('expected_challenges'):
        report += f"""
### 预期挑战
"""
        for c in methods.get('expected_challenges', []):
            report += f"- {c}\n"

    report += f"""

---

## 8. 实验设计 (Experiments)
### 基线对比 (Baselines)
"""
    for b in experiments.get('baselines', []):
        report += f"- **{b.get('name', 'N/A')}**：{b.get('description', 'N/A')}（选用理由：{b.get('why_chosen', 'N/A')}）\n"

    report += f"""
### 评估指标 (Metrics)
"""
    for m in experiments.get('metrics', []):
        report += f"- **{m.get('name', 'N/A')}**：{m.get('formula', 'N/A')}\n  - 解读：{m.get('interpretation', 'N/A')}\n"

    report += f"""

---

## 9. 实验结果 (Results)
"""
    er = experiments.get('expected_results', {})
    report += f"""
### 定量结果（含公式推导）
{er.get('quantitative', 'N/A')}

### 定性结果
{er.get('qualitative', 'N/A')}

### 实验可行性验证
{er.get('feasibility_analysis', 'N/A')}

---

## 10. 参考论文 (References)
"""
    if real_papers:
        report += "\n*以下文献均检索自 OpenAlex 开放学术库，真实可查，严禁虚构。*\n"
        for i, p in enumerate(real_papers[:15], 1):
            line = f"\n[{i}] {p.get('authors', 'N/A')} ({p.get('year', 'N/A')}). *{p.get('title', 'N/A')}*. {p.get('venue', 'N/A')}."
            if p.get('doi'):
                line += f" DOI: {p['doi']}"
            report += line
    else:
        report += "\n（本次运行未检索到真实文献。系统严禁虚构参考文献 —— 请检查网络后重新运行，确保参考文献均来自真实学术库。）\n"

    report += """

---

*本报告由 MultiAgent-Scientist 系统自动生成，基于 Qwen 千问系列大模型；参考文献经 OpenAlex 真实文献库核验。*
"""

    # 把真实结果图插入到对应小节末尾（如「方法论」技术路线图、「实验结果」真实数据图）
    if figures:
        for f in figures:
            sec = f.get("section", "")
            rel = f.get("rel", "")
            cap = f.get("caption", "")
            if not sec or not rel:
                continue
            m = re.search(r"\n## \d+\. [^\n]*" + re.escape(sec) + r"[^\n]*\n", report)
            if not m:
                continue
            nxt = report.find("\n---\n", m.end())
            if nxt == -1:
                nxt = len(report)
            img_md = f"\n![{cap}]({rel})\n\n*{cap}*\n"
            report = report[:nxt] + img_md + report[nxt:]
    return report


# ============================================================
# 主流水线
# ============================================================
def run_pipeline(literature_sources, domain, output_dir="outputs", mode="dashscope", model_override=None, output_paper=False, domain_en=None, figures=None):
    """运行完整的五智能体流水线"""

    print("=" * 60)
    print("MultiAgent-Scientist：科学假设生成系统")
    print(f"领域：{domain}")
    print(f"模式：{mode}")
    print(f"输出：{'研究计划 + 论文' if output_paper else '研究计划'}")
    print("=" * 60)

    # 1. 加载文献
    print("\n[1/8] 加载文献...")
    literature_text = load_literature(literature_sources)
    print(f"  加载了 {len(literature_text)} 字符")

    # 2. 初始化 Qwen 客户端
    print("\n[2/8] 初始化 Qwen 模型...")
    client, default_model = create_qwen_client(mode)
    model = model_override or default_model
    print(f"  模型：{model}")

    # 2.5 领域检索式英文化（OpenAlex 需要英文检索；未显式提供时由 Qwen 翻译）
    if not domain_en:
        try:
            domain_en = call_qwen(
                [{"role": "system",
                  "content": "Translate the research domain into a concise English search phrase "
                             "(5-8 words, no punctuation). Reply with ONLY the phrase."},
                 {"role": "user", "content": domain}],
                client, model, temperature=0.2, max_tokens=64, mode=mode
            ).strip().strip('"').strip("'")
        except Exception:
            domain_en = ""
        print(f"  领域检索式：{domain_en}")

    # 3-7. 五个 Agent 流水线
    all_results = {}
    all_results["_output_paper"] = output_paper

    # Agent 1: 问题分析
    print("\n[3/8] Agent 1: 问题分析...")
    problems = agent_problem_analysis(client, model, literature_text, domain, mode)
    all_results["problems"] = problems
    print(f"  识别了 {len(problems.get('problems', []))} 个问题")
    print(f"  核心问题：{problems.get('primary_problem', 'N/A')[:100]}...")

    # Agent 2: 知识整合
    print("\n[4/8] Agent 2: 知识整合 + 创新推导...")
    rationale = agent_knowledge_integration(client, model, literature_text, problems, domain, mode)
    all_results["rationale"] = rationale
    print(f"  创新角度：{rationale.get('innovation_angle', 'N/A')[:100]}...")

    # Agent 2.5: 搜索真实文献
    print("\n[5/8] 搜索真实文献 (OpenAlex)...")
    real_papers = []
    domain_papers = []
    # 检索式 = 英文领域描述（主检索，limit 更大）+ 文献高频关键词组合（补充）
    queries = [domain_en] if domain_en else []
    kws = extract_keywords(literature_text)
    queries += [" ".join(kws[i:i + 3]) for i in range(0, min(6, len(kws)), 3)]
    queries = [q for q in queries if len(q) > 8]
    if not queries:
        queries = [domain]
    for qi, q in enumerate(queries[:3]):
        try:
            limit = 10 if (qi == 0 and domain_en) else 5
            papers = search_real_papers(q, limit=limit)
            if qi == 0 and domain_en:
                domain_papers = list(papers)
            real_papers.extend(papers)
            print(f"  搜索 '{q[:60]}' → {len(papers)} 篇")
        except Exception as e:
            print(f"  搜索失败: {e}")
        time_mod.sleep(0.8)  # 降低 OpenAlex 429 概率
    # 去重
    seen = set()
    real_papers = [p for p in real_papers if not (p['title'] in seen or seen.add(p['title']))]
    # 相关性过滤：标题与检索词做 ≥5 字符前缀匹配计分（领域词权重 2）；
    # 若不足 3 篇，退回领域主检索结果（宁缺毋滥，严禁混入无关文献）
    vocab = set()
    for q in queries:
        vocab.update(w for w in re.findall(r"[a-z0-9-]{4,}", q.lower()))
    dom = set(re.findall(r"[a-z0-9-]{4,}", (domain_en or "").lower()))
    if vocab:
        def _tok_match(a, b):
            if len(a) >= 5 and len(b) >= 5:
                return a[:5] == b[:5]
            return a == b
        scored = []
        for p in real_papers:
            tks = re.findall(r"[a-z0-9-]{4,}", (p.get("title") or "").lower())
            score = sum((2 if t in dom else 1)
                        for t in tks
                        for v in vocab if _tok_match(t, v))
            if score >= 2:
                scored.append((score, p))
        scored.sort(key=lambda x: -x[0])
        if len(scored) >= 3:
            real_papers = [p for _, p in scored]
        elif domain_papers:
            real_papers = domain_papers
    all_results["real_papers"] = real_papers
    print(f"  共找到 {len(real_papers)} 篇真实论文（已做相关性过滤）")

    # Agent 3: 方法设计
    print("\n[6/8] Agent 3: 方法设计...")
    methods = agent_method_design(client, model, problems, rationale, domain, mode)
    all_results["methods"] = methods
    print(f"  技术栈类别：{list(methods.get('technical_stack', {}).keys())}")

    # Agent 4: 实验规划
    print("\n[7/8] Agent 4: 实验规划...")
    experiments = agent_experiment_planning(client, model, problems, rationale, methods, domain, mode)
    all_results["experiments"] = experiments
    n_baselines = len(experiments.get('baselines', []))
    n_metrics = len(experiments.get('metrics', []))
    print(f"  基线 {n_baselines} 个，指标 {n_metrics} 个")

    # Agent 5: 综合写作
    print("\n[8/8] Agent 5: 综合写作...")
    writing = agent_synthesis_writing(client, model, all_results, domain, mode)
    all_results["writing"] = writing
    print(f"  标题：{writing.get('paper_title', 'N/A')}")

    # Agent 6: 论文写作（可选）
    if all_results.get("_output_paper"):
        print("\n[9/9] Agent 6: 生成完整论文...")
        paper = agent_paper_writing(client, model, all_results, domain, mode, all_results.get("real_papers", []))
        all_results["paper"] = paper
        print(f"  论文章节数：{len([k for k in paper if k != 'references'])}")

    # 组装报告（figures=None 时读取 report_figures.json；显式传 [] 表示本次不带图）
    print("\n" + "=" * 60)
    print("组装最终报告...")
    from export_report import load_figures
    if figures is None:
        figures = load_figures(output_dir)
    report = assemble_report(all_results, figures=figures)

    # 保存
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = os.path.join(output_dir, f"hypothesis_report_{timestamp}.md")
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report)

    json_path = os.path.join(output_dir, f"raw_data_{timestamp}.json")
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

    print(f"\n报告已保存：{report_path}")
    print(f"原始数据：{json_path}")

    # 附加导出：PDF（浏览器无头打印）+ Word（两者互不依赖，任一失败不影响另一个）
    base = report_path.rsplit(".", 1)[0]
    try:
        from export_report import report_to_pdf
        pdf_path = report_to_pdf(report, base + ".pdf", base_dir=os.path.abspath(output_dir))
        print(f"PDF 已保存：{pdf_path}")
    except Exception as e:
        print(f"PDF 导出失败（不影响主报告）: {e}")
    try:
        from export_report import report_to_docx
        docx_path = report_to_docx(all_results, base + ".docx", figures=figures)
        print(f"Word 已保存：{docx_path}")
    except Exception as e:
        print(f"Word 导出失败（不影响主报告）: {e}")

    # 如果生成论文，保存 .tex 文件(带实验图片)
    if all_results.get("_output_paper") and all_results.get("paper"):
        paper_tex = assemble_paper(all_results, figures=figures)
        tex_path = os.path.join(output_dir, f"full_paper_{timestamp}.tex")
        with open(tex_path, 'w', encoding='utf-8') as f:
            f.write(paper_tex)
        print(f"论文 LaTeX：{tex_path}")
        print("  → 上传到 overleaf.com 编译出 PDF")

    print("=" * 60)

    return report


# ============================================================
# CLI
# ============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MultiAgent-Scientist")
    parser.add_argument("--sources", nargs="+", required=True,
                        help="文献来源：PDF文件路径 / TXT文件 / 目录 / 直接文本")
    parser.add_argument("--domain", type=str, required=True,
                        help="研究领域，如 '计算机视觉' '自然语言处理'")
    parser.add_argument("--domain-en", type=str, default=None,
                        help="英文领域描述，用于 OpenAlex 真实文献检索，如 'gut microbiome immune checkpoint blockade'")
    parser.add_argument("--mode", type=str, default="dashscope",
                        choices=["dashscope", "native", "local"],
                        help="Qwen 访问模式")
    parser.add_argument("--model", type=str, default=None,
                        help="模型名称，默认 qwen-plus")
    parser.add_argument("--output", type=str, default="outputs",
                        help="输出目录")
    parser.add_argument("--output-format", type=str, default="report",
                        choices=["report", "paper", "both"],
                        help="report=研究计划, paper=完整论文, both=两者都要")
    args = parser.parse_args()

    report = run_pipeline(
        literature_sources=args.sources,
        domain=args.domain,
        output_dir=args.output,
        mode=args.mode,
        model_override=args.model,
        output_paper=(args.output_format in ("paper", "both")),
        domain_en=args.domain_en,
    )
    print("\n" + report[:500])
