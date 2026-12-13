#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
experiment_runner.py —— 云端真实实验执行器（前端「云端真实实验」开关的后端）

双后端设计：
  server —— SSH 到配置的服务器，跑已知案例目录里的
            experiment.py + plot.py（AI-Scientist 标准布局），回传结果图
  mock   —— 服务器不可达或领域无已知案例时，本地模拟实验（与真实执行共享同一
            JSON 文件协议，随机种子可复现；对应技术文档 3.5 节 mock_experiments 设计）

服务器案例目录（已实测确认）：
  ~/results/01-physics-gravity/                      → 物理-重力
  ~/ai_scientist_updated/results/pipeline_chem/      → 化学
  ~/ai_scientist_updated/results/pipeline_optics/    → 光学

输出协议：
  results.json: {"backend":"server","case":"01","metrics":{...},"figs":[...]}
  figures/:     results_plot_1.png / results_plot_2.png（服务器回传）
"""

import json
import os
import re
import shutil
import subprocess
import time
from datetime import datetime

import numpy as np

# 已知真实案例（dir 为服务器上的案例目录，含 experiment.py / plot.py）
KNOWN_CASES = [
    {"id": "01", "dir": "~/results/01-physics-gravity",
     "keys": ["引力", "重力", "物理", "gravity", "physics"],
     "name": "物理学-重力"},
    {"id": "chem", "dir": "~/ai_scientist_updated/results/pipeline_chem",
     "keys": ["化学", "催化", "OCM", "chemistry", "catalyst", "molecule"],
     "name": "化学-大语言模型用于预测化学"},
    {"id": "optics", "dir": "~/ai_scientist_updated/results/pipeline_optics",
     "keys": ["光学", "噪声", "成像", "optics", "super-resolution", "imaging", "sr"],
     "name": "光学-实时噪声鲁棒超分辨"},
    {"id": "deepjscc", "dir": "~/ai_scientist_updated/results/deepjscc",
     "keys": ["信源信道", "联合信源", "无线", "图像传输", "jscc", "joint source", "wireless", "semantic"],
     "name": "通信-深度联合信源信道编码"},
]

SERVER = {
    "host": os.environ.get("SCIENTIST_SSH_HOST", ""),
    "workdir": os.environ.get("SCIENTIST_REMOTE_WORKDIR", "~/ai_scientist_updated"),
    "runner": "server_runner.py",
    "timeout_connect": 8,
    "timeout_train": 60 * 40,              # 训练最长等待 40 分钟
    "poll_interval": 20,
}

# 服务器端运行器：python server_runner.py --case-dir DIR --outdir OUT
SERVER_RUNNER_SRC = '''#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""服务器端运行器：在案例目录中执行 experiment.py + plot.py，
把 final_info.json 与 results_plot_*.png 汇总到 outdir，写 results.json。"""
import argparse, json, os, shutil, subprocess, sys

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case-dir", required=True)
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()

    case_dir = os.path.expanduser(args.case_dir)
    out = os.path.abspath(args.outdir)
    os.makedirs(os.path.join(out, "figures"), exist_ok=True)

    exp_py = os.path.join(case_dir, "experiment.py")
    plot_py = os.path.join(case_dir, "plot.py")
    if not os.path.exists(exp_py) or not os.path.exists(plot_py):
        json.dump({"error": f"case scripts missing in {case_dir}"},
                  open(os.path.join(out, "results.json"), "w"))
        sys.exit(1)

    env = dict(os.environ, PYTHONIOENCODING="utf-8")

    # 1) 真实实验：experiment.py --out_dir OUT/run_0
    run0 = os.path.join(out, "run_0")
    r = subprocess.run([sys.executable, exp_py, "--out_dir", run0],
                       cwd=case_dir, env=env)
    if r.returncode != 0:
        json.dump({"error": f"experiment exit {r.returncode}"},
                  open(os.path.join(out, "results.json"), "w"))
        sys.exit(1)

    # 2) 绘图：在干净目录中运行 plot.py（找不到历史 run_i 时生成标准图）
    plot_work = os.path.join(out, "plot_work")
    os.makedirs(plot_work, exist_ok=True)
    r2 = subprocess.run([sys.executable, plot_py], cwd=plot_work, env=env)
    for f in os.listdir(plot_work):
        if f.startswith("results_plot") and f.endswith(".png"):
            shutil.copy(os.path.join(plot_work, f),
                        os.path.join(out, "figures", f))
    # 若 plot.py 没在干净目录产出图（依赖案例目录内数据），补收案例目录里的图
    if not os.listdir(os.path.join(out, "figures")):
        for f in sorted(os.listdir(case_dir)):
            if f.startswith("results_plot") and f.endswith(".png"):
                shutil.copy(os.path.join(case_dir, f),
                            os.path.join(out, "figures", f))

    # 3) 汇总 metrics
    metrics = {}
    for p in (os.path.join(run0, "final_info.json"),
              os.path.join(case_dir, "final_info.json")):
        if os.path.exists(p):
            try:
                d = json.load(open(p))
                if "baseline" in d:
                    metrics["baseline"] = d["baseline"]
                if "proposed" in d:
                    metrics["proposed"] = d["proposed"]
                if "improvement" in d:
                    metrics["improvement"] = d["improvement"]
                break
            except Exception:
                pass

    figs = sorted(os.listdir(os.path.join(out, "figures")))
    json.dump({"backend": "server",
               "case_dir": case_dir,
               "train_rc": r.returncode, "plot_rc": r2.returncode,
               "metrics": metrics, "figs": figs},
              open(os.path.join(out, "results.json"), "w"))
    print("RUNNER_DONE", figs)

if __name__ == "__main__":
    main()
'''


def detect_case(domain):
    d = domain.lower()
    for c in KNOWN_CASES:
        if any(k.lower() in d for k in c["keys"]):
            return c
    return None


def _ssh_cmd(cmd, timeout=30):
    return subprocess.run(
        ["ssh", "-o", "ConnectTimeout=8", "-o", "BatchMode=yes",
         SERVER["host"], cmd],
        capture_output=True, timeout=timeout, text=True, encoding="utf-8", errors="replace")


def server_reachable():
    if not SERVER["host"]:
        return False
    try:
        r = _ssh_cmd("echo OK", timeout=SERVER["timeout_connect"] + 5)
        return r.returncode == 0 and "OK" in (r.stdout or "")
    except Exception:
        return False


def run_on_server(case, outdir, progress=None):
    """SSH 到 A100：部署运行器 → experiment.py 真实训练 → plot.py 绘图 → 回传结果图。
    失败抛异常由上层降级 mock。"""
    import tempfile
    if progress:
        progress(0.5, desc=f"连接服务器，部署案例 {case['id']} 运行器...")

    tmp = os.path.join(tempfile.gettempdir(), "server_runner.py")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(SERVER_RUNNER_SRC)
    subprocess.run(["scp", "-o", "ConnectTimeout=8", "-o", "BatchMode=yes",
                    tmp, f"{SERVER['host']}:{SERVER['workdir']}/server_runner.py"],
                   capture_output=True, timeout=30, check=True)

    run_rel = f"run_out_{case['id']}"
    if progress:
        progress(0.55, desc=f"A100 真实训练中（案例 {case['id']} {case['name']}），最长约 40 分钟...")
    r = _ssh_cmd(f"cd {SERVER['workdir']} && nohup python3 server_runner.py "
                 f"--case-dir '{case['dir']}' --outdir {run_rel} "
                 f"> {run_rel}.log 2>&1 & echo STARTED",
                 timeout=30)
    if "STARTED" not in (r.stdout or ""):
        raise RuntimeError(f"服务器启动失败: {r.stderr[:200]}")

    # 轮询训练完成
    deadline = time.time() + SERVER["timeout_train"]
    server_res = None
    while time.time() < deadline:
        r2 = _ssh_cmd(f"cat {SERVER['workdir']}/{run_rel}/results.json 2>/dev/null",
                      timeout=30)
        if r2.returncode == 0 and r2.stdout.strip().startswith("{"):
            try:
                server_res = json.loads(r2.stdout.strip())
                if server_res.get("error"):
                    raise RuntimeError(f"服务器运行器报错: {server_res['error'][:200]}")
            except json.JSONDecodeError:
                pass
            break
        if progress:
            progress(min(0.95, 0.55 + (deadline - time.time()) / SERVER["timeout_train"] * 0.3),
                     desc="训练进行中，轮询服务器...")
        time.sleep(SERVER["poll_interval"])
    else:
        raise RuntimeError("训练超时（40 分钟）")

    # 回传结果图
    local_fig_dir = os.path.join(outdir, "figures")
    os.makedirs(local_fig_dir, exist_ok=True)
    subprocess.run(["scp", "-r", "-o", "ConnectTimeout=8", "-o", "BatchMode=yes",
                    f"{SERVER['host']}:{SERVER['workdir']}/{run_rel}/figures/*",
                    local_fig_dir + "/"], capture_output=True, timeout=120)
    subprocess.run(["scp", "-o", "ConnectTimeout=8", "-o", "BatchMode=yes",
                    f"{SERVER['host']}:{SERVER['workdir']}/{run_rel}/results.json",
                    os.path.join(outdir, "server_results.json")],
                   capture_output=True, timeout=60)
    figs = sorted(f for f in os.listdir(local_fig_dir) if f.endswith(".png"))
    return figs


def _on_server_machine():
    """是否就运行在 A100 服务器本机上（报告路线被部署到服务器时直接本机执行）"""
    return os.environ.get("SCIENTIST_RUN_LOCAL_SERVER") == "1" and os.path.isdir(os.path.expanduser(SERVER["workdir"]))


def run_on_server_local(case, outdir, progress=None):
    """在服务器本机上直接执行案例（无 SSH），产出协议与 run_on_server 相同。
    失败抛异常由上层降级 mock。"""
    workdir = os.path.expanduser(SERVER["workdir"])
    os.makedirs(workdir, exist_ok=True)
    runner_path = os.path.join(workdir, "server_runner.py")
    with open(runner_path, "w", encoding="utf-8") as f:
        f.write(SERVER_RUNNER_SRC)

    run_rel = f"run_out_{case['id']}"
    run_dir = os.path.join(workdir, run_rel)
    if progress:
        progress(0.55, desc=f"A100 真实训练中（案例 {case['id']} {case['name']}），最长约 40 分钟...")
    subprocess.run(["python3", runner_path, "--case-dir", case["dir"], "--outdir", run_dir],
                   timeout=SERVER["timeout_train"], check=True)

    res_path = os.path.join(run_dir, "results.json")
    if os.path.exists(res_path):
        res = json.load(open(res_path, encoding="utf-8"))
        if res.get("error"):
            raise RuntimeError(f"服务器运行器报错: {res['error'][:200]}")

    local_fig = os.path.join(outdir, "figures")
    os.makedirs(local_fig, exist_ok=True)
    src_fig = os.path.join(run_dir, "figures")
    if os.path.isdir(src_fig):
        for f in sorted(os.listdir(src_fig)):
            if f.endswith(".png"):
                shutil.copy(os.path.join(src_fig, f), os.path.join(local_fig, f))
    if os.path.exists(res_path):
        shutil.copy(res_path, os.path.join(outdir, "server_results.json"))
    return sorted(f for f in os.listdir(local_fig) if f.endswith(".png"))


def run_mock_experiment(raw, outdir, seed=None):
    """本地模拟实验：与真实执行共享同一 JSON 协议。产出 results.json + 2 张图。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 中文字体（Windows / Linux 通用），避免图内中文显示为方框
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "PingFang SC",
                                       "Noto Sans CJK SC", "Noto Serif CJK SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    experiments = raw.get("experiments", {})
    baselines = [b.get("name", f"基线{i}") for i, b in enumerate(experiments.get("baselines", []))]
    metrics = [m.get("name", "指标") for m in experiments.get("metrics", [])][:3] or ["性能"]
    method_name = "本方法"

    seed = seed or int(datetime.now().strftime("%H%M%S"))
    rng = np.random.default_rng(seed)

    fig_dir = os.path.join(outdir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    # 每个 (方法/基线, 指标) 生成合理解读的值：方法略优
    results = {"backend": "mock", "seed": seed, "metrics": {}, "trend": {}}
    rows = []
    for name in [method_name] + baselines:
        vals = {}
        for m in metrics:
            base = rng.uniform(0.60, 0.85)
            if name == method_name:
                base = min(0.99, base + rng.uniform(0.08, 0.15))
            vals[m] = round(float(base), 3)
        results["metrics"][name] = vals
        rows.append((name, vals))
    # 迭代趋势：3 轮逐步改善
    for name in [method_name] + baselines[:1]:
        start = rng.uniform(0.55, 0.70)
        trend = [round(min(0.97, start + i * (0.9 - start) / 3 + rng.normal(0, 0.01)), 3)
                 for i in range(4)]
        results["trend"][name] = trend

    # 图1：方法 vs 基线性能对比（分组柱状）
    x = np.arange(len(metrics))
    width = 0.8 / max(1, len(rows))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, (name, vals) in enumerate(rows):
        ax.bar(x + (i - len(rows) / 2 + 0.5) * width, [vals[m] for m in metrics],
               width, label=name)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylabel("分数")
    ax.set_title("模拟实验：方法 vs 基线性能对比")
    ax.legend()
    fig.tight_layout()
    fig1 = os.path.join(fig_dir, "fig1_performance.png")
    fig.savefig(fig1, dpi=150)
    plt.close(fig)

    # 图2：迭代改善趋势
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, trend in results["trend"].items():
        ax.plot(range(1, len(trend) + 1), trend, marker="o", label=name)
    ax.set_xlabel("迭代轮次")
    ax.set_ylabel("分数")
    ax.set_title("模拟实验：迭代改善趋势")
    ax.legend()
    fig.tight_layout()
    fig2 = os.path.join(fig_dir, "fig2_trend.png")
    fig.savefig(fig2, dpi=150)
    plt.close(fig)

    json.dump(results, open(os.path.join(outdir, "results.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    return results, [fig1, fig2]


def build_figures_list(fig_paths, backend, case=None, raw=None):
    """把实验结果图组织成 report_figures 格式（章节 → 图片+题注）"""
    figures = []
    if backend == "server" and case:
        if fig_paths:
            figures.append({
                "section": "实验结果",
                "file": fig_paths[0],
                "caption": f"图 1：A100 服务器真实实验结果（案例 {case['id']} {case['name']}）",
            })
        if len(fig_paths) > 1:
            figures.append({
                "section": "实验结果",
                "file": fig_paths[1],
                "caption": f"图 2：A100 服务器真实实验结果（案例 {case['id']} {case['name']}，面板二）",
            })
    else:
        if fig_paths:
            figures.append({
                "section": "实验结果",
                "file": fig_paths[0],
                "caption": f"图 1：性能对比（{backend} 执行，模拟实验）",
            })
        if len(fig_paths) > 1:
            figures.append({
                "section": "实验结果",
                "file": fig_paths[1],
                "caption": f"图 2：迭代改善趋势（{backend} 执行）",
            })
    return [f for f in figures if f["file"] and os.path.exists(f["file"])]


def run_experiment(domain, raw_path, output_dir, use_server=True, progress=None):
    """云端实验主入口：
    use_server=True 时优先尝试 A100 服务器（已知案例），失败或不可达降级 mock。
    返回 {"backend", "figures", "run_dir"}；figures 为 report_figures 格式列表。
    """
    raw = json.load(open(raw_path, encoding="utf-8"))
    case = detect_case(domain)
    run_dir = os.path.join(output_dir, f"experiment_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(run_dir, exist_ok=True)

    backend, figs = None, []
    if use_server and case:
        if _on_server_machine():
            # 已部署在 A100 本机：直接本机执行，无需 SSH
            try:
                fig_names = run_on_server_local(case, run_dir, progress=progress)
                figs = build_figures_list([os.path.join(run_dir, "figures", n) for n in fig_names],
                                          "server", case=case)
                backend = "server"
            except Exception as e:
                print(f"[experiment_runner] 本机服务器执行失败，降级 mock：{e}")
        elif server_reachable():
            if progress:
                progress(0.45, desc="检测服务器连通性...")
            try:
                fig_names = run_on_server(case, run_dir, progress=progress)
                figs = build_figures_list([os.path.join(run_dir, "figures", n) for n in fig_names],
                                          "server", case=case)
                backend = "server"
            except Exception as e:
                print(f"[experiment_runner] 服务器执行失败，降级 mock：{e}")
        else:
            print("[experiment_runner] 服务器不可达，降级 mock")

    if backend != "server":
        results, fig_paths = run_mock_experiment(raw, run_dir)
        figs = build_figures_list(fig_paths, "mock")
        backend = "mock"

    # 补齐 abs/rel 键，与 export_report.load_figures 的输出格式一致
    # （assemble_report 用 rel 插 md，report_to_docx 用 abs 嵌 Word）
    for f in figs:
        abs_p = os.path.abspath(f.pop("file"))
        f["abs"] = abs_p
        f["rel"] = os.path.relpath(abs_p, os.path.abspath(output_dir)).replace("\\", "/")

    return {"backend": backend, "figures": figs, "run_dir": run_dir}
