# embodied-eval

## Why `embodied-eval`

## 🚀 TODO
- [ ] Open-EQA
- - [ ] EM-EQA 
- - [ ] A-EQA 
- [ ] GOAT-Bench


## 🔨 Setup
1. Clone this repository & Install packages
```
git clone https://github.com/LongXinKou/embodied-eval.git
cd embodied-eval
conda create -n embodied-eval python==3.10
conda activate embodied-eval
pip install -r requirements.txt
```

Some model backends require additional model-specific packages that are not installed by the base requirements file. See `embodied_eval/models/README.md` before running adapters such as `roboannotatorx`, `vila`, `robopoint`, or `embodiedgpt`.

## 🎁 Benchmark
| Category               | Items     | Paper                                                                                                                                |
|------------------------|-----------|--------------------------------------------------------------------------------------------------------------------------------------|
| VQA                    | EgoToM    | [EgoToM: Benchmarking Theory of Mind Reasoning from Egocentric Videos](https://arxiv.org/pdf/2503.22152)                             |
| VQA                    | VSI-Bench | [Thinking in Space: How Multimodal Large Language Models See, Remember, and Recall Spaces](https://arxiv.org/abs/2412.14171)         |
| VQA (planning)         | EgoPlan-Bench2 | [EgoPlan-Bench2: A Benchmark for Multimodal Large Language Model Planning in Real-World Scenarios](https://arxiv.org/abs/2412.04447) |
| VQA (planning)         | EgoPlan-Bench | [EgoPlan-Bench: Benchmarking Multimodal Large Language Models for Human-Level Planning](https://arxiv.org/pdf/2312.06722)            |
| VQA                    | VidEgoThink   | [VidEgoThink: Assessing Egocentric Video Understanding Capabilities for Embodied AI](https://arxiv.org/pdf/2410.11623)                                                                                                                                 |
| VQA                    | EgoThink | [EgoThink: Evaluating First-Person Perspective Thinking Capability of Vision-Language Models](https://arxiv.org/pdf/2311.15596)                                                            |
| A-EQA                  | EXPRESS-Bench | [Beyond the Destination: A Novel Benchmark for Exploration-Aware Embodied Question Answering](https://arxiv.org/pdf/2503.11117)      |
| A-EQA + VQA            | OpenEQA   | [OpenEQA: Embodied Question Answering in the Era of Foundation Models](https://open-eqa.github.io/assets/pdfs/paper.pdf)             |
| A-EQA                  | Explore-EQA | [Explore until Confident: Efficient Exploration for Embodied Question Answering](https://arxiv.org/pdf/2403.15941)                   |
| EQA (plannig + action) | Embodied-Bench | [EMBODIEDBENCH: Comprehensive Benchmarking Multi-modal Large Language Models for Vision-Driven Embodied Agents](https://arxiv.org/pdf/2502.09560) |

## Custom MP4 video inference

Use `--custom_video_path` to run result generation on a local `.mp4` file that is not part of a benchmark dataset. This mode skips benchmark loading and metric evaluation because custom videos do not include ground-truth answers.

For `--model roboannotatorx`, install the extra RoboAnnotatorX backend first:

```bash
pip uninstall -y llava
pip install --no-deps "llava @ git+https://github.com/haotian-liu/LLaVA.git@1619889c712e347be1cb4f78ec66e7cf414ac1a6"
git clone https://github.com/LongXinKou/RoboannotatorX.git
cd RoboannotatorX
pip install -e . --no-deps
```

```bash
python -m embodied_eval \
    --model roboannotatorx \
    --model_args model_name_or_path=/path/to/roboannotatorx,model_base=/path/to/vicuna-13b-v1.5,image_processor=openai/clip-vit-large-patch14-336 \
    --custom_video_path /path/to/demo.mp4 \
    --custom_prompt "What actions does the robot perform in temporal order?" \
    --custom_generation_kwargs max_new_tokens=512,temperature=0 \
    --output_path ./logs/custom_video
```

If `--custom_prompt` is omitted, the runner uses a default robot-demonstration annotation prompt. For multiple prompts, pass a `.txt`, `.json`, or `.jsonl` file:

```bash
python -m embodied_eval \
    --model roboannotatorx \
    --model_args model_name_or_path=/path/to/roboannotatorx,model_base=/path/to/vicuna-13b-v1.5,image_processor=openai/clip-vit-large-patch14-336 \
    --custom_video_path /path/to/demo.mp4 \
    --custom_prompts_file ./prompts.txt \
    --output_path ./logs/custom_video
```

