MODEL_PATH=${MODEL_PATH:-/path/to/roboannotatorx}
VIDEO_PATH=${VIDEO_PATH:-/path/to/demo.mp4}
PROMPT=${PROMPT:-"Please describe the robot demonstration in temporal order."}

python -m embodied_eval \
    --model roboannotatorx \
    --model_args "model_name_or_path=${MODEL_PATH}" \
    --custom_video_path "${VIDEO_PATH}" \
    --custom_prompt "${PROMPT}" \
    --custom_generation_kwargs max_new_tokens=512,temperature=0 \
    --output_path ./logs/custom_video
