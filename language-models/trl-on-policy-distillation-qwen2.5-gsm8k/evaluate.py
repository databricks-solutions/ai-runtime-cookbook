"""Greedy GSM8K test accuracy with vLLM, one model per call.

  python evaluate.py student_before | teacher | opd
"""

import json
import math
import sys
from pathlib import Path

from vllm import LLM, SamplingParams

from common import (
    MAX_COMPLETION_LENGTH,
    NUM_EVAL_QUESTIONS,
    STUDENT_MODEL,
    TEACHER_MODEL,
    WORK,
    gsm8k,
    is_correct,
    messages,
)


def main(tag):
    model = {
        "student_before": STUDENT_MODEL,
        "teacher": TEACHER_MODEL,
        "opd": f"{WORK}/opd-student",
    }[tag]
    ds = gsm8k("test").select(range(NUM_EVAL_QUESTIONS))
    llm = LLM(model=model, max_model_len=2048, gpu_memory_utilization=0.85)
    outs = llm.chat(
        [messages(q) for q in ds["question"]],
        SamplingParams(temperature=0.0, max_tokens=MAX_COMPLETION_LENGTH),
    )
    correct = [is_correct(o.outputs[0].text, a) for o, a in zip(outs, ds["answer"])]
    acc = sum(correct) / len(correct)
    result = {
        "tag": tag,
        "model": model,
        "n": len(correct),
        "accuracy": acc,
        "standard_error": math.sqrt(acc * (1 - acc) / len(correct)),
    }
    Path(WORK).mkdir(parents=True, exist_ok=True)
    Path(f"{WORK}/eval_{tag}.json").write_text(json.dumps(result))
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
