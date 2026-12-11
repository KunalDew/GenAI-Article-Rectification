import argparse
import os
import sqlite3
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv
import requests

from usage_tracker import get_usage_summary

load_dotenv(Path(__file__).resolve().with_name(".env"))

LLM_API_KEY = os.getenv("LLM_API_KEY")
LLM_API_BASE = os.getenv("LLM_API_BASE")
MODEL_NAME = os.getenv("LLM_MODEL_NAME") or "openai/gpt-oss-120b"
LITELLM_PROXY_HOST = "recllm.brahmastra.tech"

def print_guide():
    """Print usage instructions for the configured LLM provider."""
    guide_text = """
    =====================================
    API Usage and Budget Checker
    =====================================
    
    Configure LLM_API_KEY, LLM_API_BASE, and LLM_MODEL_NAME in .env.
    For the assignment LiteLLM proxy, this displays account budget information.
    For other providers, it displays this project's local cost estimate.
    
    Commands:
    - Check usage: python budget_checker.py
    - Show guide:  python budget_checker.py --guide
    =====================================
    """
    print(guide_text)

def is_assignment_proxy(base_url):
    """Return whether the configured base is the assignment's LiteLLM proxy."""
    return urlparse(base_url or "").hostname == LITELLM_PROXY_HOST


def get_key_info(api_key, base_url):
    """Fetch key budget information from the assignment's LiteLLM proxy."""
    if not api_key:
        raise ValueError("LLM_API_KEY is required for proxy budget usage")
    if not base_url:
        raise ValueError("LLM_API_BASE is required to query proxy budget")

    endpoint = f"{base_url.rstrip('/')}/key/info"
    headers = {"Authorization": f"Bearer {api_key}"}
    try:
        response = requests.get(endpoint, headers=headers, timeout=10)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as error:
        raise RuntimeError(f"Could not query the LiteLLM proxy: {error}") from error


def display_budget(info):
    """Display spend and remaining budget returned by the LiteLLM proxy."""
    if not isinstance(info, dict):
        raise ValueError("LiteLLM returned an invalid budget response")
    info_data = info.get("info", info)
    if not isinstance(info_data, dict):
        raise ValueError("LiteLLM returned invalid key information")

    try:
        spend = float(info_data.get("spend", 0.0))
        max_budget_value = info_data.get("max_budget")
        max_budget = (
            float(max_budget_value) if max_budget_value is not None else None
        )
    except (TypeError, ValueError) as error:
        raise ValueError("LiteLLM returned invalid budget values") from error

    print("\nLiteLLM Proxy Budget")
    print("--------------------")
    print(f"Total spend: ${spend:.4f}")
    if max_budget is None:
        print("Maximum budget: unlimited")
    else:
        print(f"Maximum budget: ${max_budget:.4f}")
        print(f"Remaining: ${max_budget - spend:.4f}")
    print("--------------------\n")


def display_local_usage(model, api_key, summary):
    """Display this project's token usage and estimated cost."""
    print("\nLLM API Usage (local estimate)")
    print("------------------------------")
    print(f"Model:          {model}")
    print(f"API key:        {'configured' if api_key else 'missing'}")
    print(f"Tracked calls:  {summary['calls']}")
    print(f"Input tokens:   {summary['prompt_tokens']}")
    print(f"Output tokens:  {summary['completion_tokens']}")

    estimated_cost = summary["estimated_cost_usd"]
    if summary["calls"] == 0:
        print("Estimated cost: $0.000000 (no calls tracked yet)")
    elif estimated_cost is None:
        print("Estimated cost: unavailable (pricing or usage metadata missing)")
    else:
        print(f"Estimated cost: ${estimated_cost:.6f}")

    if summary["unpriced_calls"]:
        print(f"Unpriced calls: {summary['unpriced_calls']}")
    print("Scope: successful calls recorded by this project only.")
    print("This estimate is not an account balance or provider-wide usage.")
    print("------------------------------\n")


def main():
    parser = argparse.ArgumentParser(description="Check API usage and estimated costs")
    parser.add_argument("--guide", action="store_true", help="Show usage guide and exit")
    args = parser.parse_args()

    if args.guide:
        print_guide()
        return 0

    if not LLM_API_KEY:
        parser.exit(1, "ERROR: Set LLM_API_KEY in the .env file\n")

    try:
        if is_assignment_proxy(LLM_API_BASE):
            display_budget(get_key_info(LLM_API_KEY, LLM_API_BASE))
        else:
            display_local_usage(
                MODEL_NAME,
                LLM_API_KEY,
                get_usage_summary(MODEL_NAME),
            )
    except (
        RuntimeError,
        ValueError,
        TypeError,
        OSError,
        sqlite3.Error,
    ) as error:
        parser.exit(1, f"ERROR: {error}\n")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
