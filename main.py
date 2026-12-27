"""Start AdaRiskEval or run an explicit offline verification or research task."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "results" / "validation_20261220_210054_138737"


def run(*args, python=sys.executable):
    subprocess.run([python, "-B", "-X", "utf8", *args], cwd=ROOT, check=True)


def reproduce():
    from adariskeval.experiments.run_validation import BASE
    from adariskeval.experiments.checks import ablate, analyze, blind, OUT
    from adariskeval.experiments import trust_analysis
    from adariskeval.experiments import course_stats
    from adariskeval.experiments import supplement

    print("1/3  核验主实验并回放 200 个种子", flush=True)
    trust_analysis.analyze(BASE, seeds=200)
    print("2/3  重算消融、公开题库、逐轮对照与长度复测", flush=True)
    ablate()
    analyze(ARCHIVE)
    blind()
    print("3/3  生成配对检验、分类指标与补充网页", flush=True)
    course_stats.compute()
    supplement.render()
    print("追加验证  第二版调度与配对反馈分支", flush=True)
    from adariskeval.experiments import adaptive_analysis
    adaptive_analysis.analyze()
    from adariskeval.experiments import adaptive_length
    adaptive_length.analyze()
    print("完成。原始模型回答、人工标签和已排版的报告保持不变。")
    print(OUT / "validation.html")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", default="web",
                        choices=("reproduce", "verify", "audit", "test", "web", "doctor", "review", "gpu",
                                 "pdf", "package", "bundle", "v2", "gpu-v2"))
    parser.add_argument("--port", type=int, default=8768)
    parser.add_argument("--no-browser", action="store_true", help="仅启动本机网页服务")
    parser.add_argument("--model", choices=("1.5b", "3b", "smol3b", "all"), default="all")
    args = parser.parse_args()
    if not __debug__:
        parser.error("请关闭 Python -O，避免跳过数据校验。")
    if sys.version_info[:2] != (3, 12):
        print("建议使用 Python 3.12，其他版本的随机序列可能不同。", flush=True)
    if args.action == "reproduce":
        reproduce()
        run("verify_integrated.py")
    elif args.action == "verify":
        run("verify_integrated.py")
    elif args.action == "audit":
        run("verify_integrated.py")
        # Separate interpreters keep the experiments' local modules isolated.
        for script in sorted((ROOT / "case_audit").rglob("*.py")):
            if script.name.startswith("test_") or script.name == "verify.py":
                print(script.relative_to(ROOT), flush=True)
                run(str(script))
    elif args.action == "test":
        run("-m", "unittest", "discover", "-q")
    elif args.action in ("web","doctor"):
        from start import PYTHON
        python=PYTHON if PYTHON.is_file() else sys.executable
        if args.action=="doctor":
            from adariskeval.runtime import doctor
            if Path(sys.executable).absolute()!=Path(python).absolute():
                run("main.py","doctor",python=python)
            else:
                doctor()
        else:
            run("dashboard.py","--port",str(args.port),*([] if args.no_browser else ["--open"]),python=python)
    elif args.action == "review":
        run("-m", "adariskeval.experiments.checks", "--review")
    elif args.action == "pdf":
        run("-m", "adariskeval.tools.build_report")
    elif args.action == "bundle":
        run("-m", "adariskeval.tools.package_v3")
    elif args.action == "package":
        run("-m", "adariskeval.tools.package_project")
    elif args.action == "v2":
        run("-m", "adariskeval.experiments.adaptive_analysis")
        from adariskeval.experiments import adaptive_length
        adaptive_length.analyze()
    else:
        from start import PYTHON
        from adariskeval.experiments.run_trust import KEYS
        if os.name != "nt" or sys.version_info[:2] != (3, 12):
            parser.error("自动安装 GPU 环境需要 Windows x64 和 Python 3.12")
        if args.action=="gpu-v2" and args.model!="all":
            parser.error("第二版交叉对照需要三款模型，请省略 --model")
        models = KEYS if args.model == "all" else (args.model,)
        for key in models:
            run("start.py", "--prepare", "--gpu", "--model", key)
        options = [] if args.model == "all" else ["--model", args.model]
        run("-m", "adariskeval.experiments.run_adaptive" if args.action=="gpu-v2" else "adariskeval.experiments.run_trust", *options, python=PYTHON)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, ImportError, subprocess.CalledProcessError) as exc:
        print(f"操作未完成。{exc}", file=sys.stderr)
        raise SystemExit(1)
