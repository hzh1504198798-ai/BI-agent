import argparse
import json
from dataclasses import asdict

from bi_agent.models import DeepSeekModel, ModelError, load_config
from bi_agent.workflow import run_agent


def main():
    parser = argparse.ArgumentParser(description="Ask the Olist BI analyst a question.")
    parser.add_argument("question")
    args = parser.parse_args()
    config = load_config()
    try:
        model = DeepSeekModel(config)
    except ModelError as error:
        parser.exit(1, f"{error}\n")
    result = run_agent(args.question, model=model, db_path=config.db_path, trace_path=config.trace_path)
    print(json.dumps(asdict(result), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
