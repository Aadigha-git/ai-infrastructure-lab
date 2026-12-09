import csv
import json
import subprocess
import threading
import time
from pathlib import Path

import psutil
import requests
from ollama_baseline import MODEL, PROMPT

URL = "http://localhost:11434/api/generate"

CONTEXT_SIZES = [1024, 2048, 4096, 8192]
OUTPUT_TOKENS = 128

OUTPUT_DIR = Path("results")
OUTPUT_DIR.mkdir(exist_ok=True)

GB = 1024**3


def system_snapshot():
    memory = psutil.virtual_memory()
    swap = psutil.swap_memory()

    return {
        "available_gb": memory.available / GB,
        "swap_used_gb": swap.used / GB,
    }


def monitor_memory(stop_event, samples):

    while not stop_event.is_set():
        snapshot = system_snapshot()

        snapshot["timestamp"] = time.time()

        samples.append(snapshot)

        stop_event.wait(0.1)


def get_ollama_status():

    result = subprocess.run(
        ["ollama", "ps"],
        capture_output=True,
        text=True,
        check=False,
    )

    return result.stdout.strip()


def run_experiment(context_size):

    # Unload the previous model configuration.
    subprocess.run(
        ["ollama", "stop", MODEL],
        capture_output=True,
        text=True,
        check=False,
    )

    time.sleep(2)

    baseline = system_snapshot()

    samples = []
    stop_event = threading.Event()

    monitor = threading.Thread(
        target=monitor_memory,
        args=(stop_event, samples),
        daemon=True,
    )

    monitor.start()

    payload = {
        "model": MODEL,
        "prompt": PROMPT,
        "raw": True,
        "stream": False,
        "keep_alive": "10m",
        "options": {
            "temperature": 0,
            "seed": 42,
            "num_predict": OUTPUT_TOKENS,
            "num_ctx": context_size,
        },
    }

    try:
        response = requests.post(
            URL,
            json=payload,
            timeout=600,
        )

        response.raise_for_status()

        result = response.json()

    finally:
        stop_event.set()
        monitor.join()

    if not samples:
        raise RuntimeError("Memory monitoring returned no samples")

    min_available = min(s["available_gb"] for s in samples)

    max_swap = max(s["swap_used_gb"] for s in samples)

    memory_delta = max(
        0,
        baseline["available_gb"] - min_available,
    )

    swap_delta = max(
        0,
        max_swap - baseline["swap_used_gb"],
    )

    row = {
        "context": context_size,
        "load_seconds": result["load_duration"] / 1e9,
        "prompt_tokens": result["prompt_eval_count"],
        "generated_tokens": result["eval_count"],
        "generation_tps": (result["eval_count"] / (result["eval_duration"] / 1e9)),
        "system_available_drop_gb": memory_delta,
        "swap_increase_gb": swap_delta,
        "memory_samples": len(samples),
    }

    print("\n========== RESULT ==========")

    for key, value in row.items():
        print(f"{key}: {value}")

    print("\nOllama status:")
    print(get_ollama_status())

    return row


def main():

    results = []

    for context in CONTEXT_SIZES:
        print("\n" + "=" * 45)
        print(f"Testing context: {context}")
        print("=" * 45)

        result = run_experiment(context)

        results.append(result)

    csv_path = OUTPUT_DIR / "context_memory.csv"

    with open(csv_path, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys(),
        )

        writer.writeheader()
        writer.writerows(results)

    json_path = OUTPUT_DIR / "context_memory.json"

    with open(json_path, "w") as file:
        json.dump(results, file, indent=2)

    print("\nExperiment completed.")
    print(f"CSV: {csv_path}")
    print(f"JSON: {json_path}")


if __name__ == "__main__":
    main()
