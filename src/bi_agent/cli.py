"""命令行与网页使用同一工作区和主管图。"""

import argparse
import json
from dataclasses import asdict
from uuid import uuid4

from bi_agent.agents.supervisor import run_assistant
from bi_agent.models import DeepSeekModel, load_config
from bi_agent.rag.embedding import prepare_embedder
from bi_agent.workspaces import list_workspaces


def main():
    parser = argparse.ArgumentParser(description="向工作区提问")
    parser.add_argument("question", nargs="?")
    parser.add_argument("--workspace", help="工作区编号")
    parser.add_argument("--list", action="store_true", help="列出可用工作区")
    args = parser.parse_args()
    config = load_config()
    spaces = list_workspaces(config.workspace_dir)
    if args.list:
        for space in spaces:
            print(f"{space.workspace_id}\t{space.name}\t{space.describe()}")
        return
    if not args.question:
        parser.error("请输入问题。")
    if args.workspace:
        spaces = [space for space in spaces if space.workspace_id == args.workspace]
    if len(spaces) != 1:
        parser.error("请用 --list 查看工作区，再用 --workspace 指定唯一编号。")
    result = run_assistant(
        args.question, workspace=spaces[0], workspace_dir=config.workspace_dir,
        model=DeepSeekModel(config) if config.api_key else None,
        embedder_factory=lambda: prepare_embedder(config),
        trace_path=config.trace_path, trace_id=uuid4().hex,
    )
    print(json.dumps(asdict(result), ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
