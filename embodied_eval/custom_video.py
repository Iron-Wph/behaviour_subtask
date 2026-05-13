import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from loguru import logger as eval_logger
from tqdm import tqdm

from embodied_eval.models import get_model
from embodied_eval.utils import get_datetime_str, simple_parse_args_string


DEFAULT_CUSTOM_VIDEO_PROMPT = (
    "Please provide a detailed annotation of this robot demonstration. "
    "Include the main objects, robot actions, temporal order, spatial relationships, "
    "and a concise summary of the overall task."
)


def _normalize_prompt_item(item: Any, index: int) -> Dict[str, str]:
    prompt_id = str(index)
    if isinstance(item, str):
        prompt = item.strip()
    elif isinstance(item, dict):
        prompt_id = str(item.get("id", index))
        prompt = str(
            item.get("prompt")
            or item.get("question")
            or item.get("instruction")
            or ""
        ).strip()
    else:
        prompt = str(item).strip()

    if not prompt:
        raise ValueError(f"Prompt at index {index} is empty.")

    return {"id": prompt_id, "prompt": prompt}


def _load_json_prompts(path: Path) -> Iterable[Any]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict):
        for key in ("prompts", "questions", "instructions"):
            if key in data:
                data = data[key]
                break
        else:
            data = [data]

    if not isinstance(data, list):
        data = [data]

    return data


def _load_jsonl_prompts(path: Path) -> Iterable[Any]:
    items = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                items.append(json.loads(line))
            except json.JSONDecodeError:
                items.append(line)
    return items


def _load_text_prompts(path: Path) -> Iterable[Any]:
    with path.open("r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def load_custom_prompts(
    custom_prompt: Optional[str] = None,
    custom_prompts_file: Optional[str] = None,
) -> List[Dict[str, str]]:
    raw_prompts: List[Any] = []

    if custom_prompts_file:
        prompt_path = Path(custom_prompts_file).expanduser().resolve()
        if not prompt_path.exists():
            raise FileNotFoundError(f"Custom prompts file does not exist: {prompt_path}")
        if prompt_path.suffix.lower() == ".json":
            raw_prompts.extend(_load_json_prompts(prompt_path))
        elif prompt_path.suffix.lower() == ".jsonl":
            raw_prompts.extend(_load_jsonl_prompts(prompt_path))
        else:
            raw_prompts.extend(_load_text_prompts(prompt_path))

    if custom_prompt:
        raw_prompts.append(custom_prompt)

    if not raw_prompts:
        raw_prompts.append(DEFAULT_CUSTOM_VIDEO_PROMPT)

    return [_normalize_prompt_item(item, idx) for idx, item in enumerate(raw_prompts)]


def validate_custom_video_path(video_path: str) -> str:
    if not video_path:
        raise ValueError("--custom_video_path requires a video path.")

    resolved_path = Path(video_path).expanduser().resolve()
    if not resolved_path.exists():
        raise FileNotFoundError(f"Custom video does not exist: {resolved_path}")
    if not resolved_path.is_file():
        raise ValueError(f"Custom video path is not a file: {resolved_path}")
    if resolved_path.suffix.lower() != ".mp4":
        raise ValueError(f"Only .mp4 custom videos are supported: {resolved_path}")

    return str(resolved_path)


def _save_custom_video_results(args, payload: Dict[str, Any]) -> Optional[str]:
    if not args.output_path:
        return None

    datetime_str = get_datetime_str(timezone=args.timezone)
    output_dir = os.path.join(args.output_path, datetime_str)
    os.makedirs(output_dir, exist_ok=True)

    output_file = os.path.join(output_dir, "custom_video_results.json")
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    return output_file


def run_custom_video_inference(args) -> Dict[str, Any]:
    if not args.model:
        raise ValueError("--model is required for custom video inference.")

    video_path = validate_custom_video_path(args.custom_video_path)
    prompts = load_custom_prompts(args.custom_prompt, args.custom_prompts_file)
    generation_kwargs = simple_parse_args_string(args.custom_generation_kwargs or "")

    model_args = "" if args.model_args is None else args.model_args
    model = get_model(model_name=args.model).create_from_arg_string(
        model_args,
        additional_config={},
    )

    eval_logger.info(f"Running custom video inference on: {video_path}")
    eval_logger.info(f"Number of prompts: {len(prompts)}")

    results = []
    for item in tqdm(prompts, desc="Custom Video Inference"):
        response = model.respond(item["prompt"], [video_path], **generation_kwargs)
        response = response.strip() if isinstance(response, str) else str(response)
        results.append(
            {
                "id": item["id"],
                "video": video_path,
                "prompt": item["prompt"],
                "response": response,
            }
        )
        eval_logger.info(f"Prompt {item['id']} response:\n{response}")

    payload = {
        "model": args.model,
        "model_args": model_args,
        "video": video_path,
        "generation_kwargs": generation_kwargs,
        "results": results,
    }

    output_file = _save_custom_video_results(args, payload)
    if output_file:
        eval_logger.info(f"Saved custom video results to: {output_file}")

    return payload
