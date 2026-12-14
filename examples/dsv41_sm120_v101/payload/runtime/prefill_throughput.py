import asyncio
import aiohttp
import json
import time
import random
import argparse
from datetime import datetime
import tqdm
import math
from tqdm.asyncio import tqdm_asyncio
import requests

TIMESTAMP_FORMAT = "%Y-%m-%d-%H-%M-%S"

time_stamp = datetime.now().strftime(TIMESTAMP_FORMAT)

tokenizer = None

global_prefix_ids: list[int] | None = None
request_audit = []

def create_prompts(input_len: int, num_req: int=1, prefix_len: int=0, prefix_ids: list[int] | None = None) -> list[list[int]]:
    if prefix_len > 0:
        assert input_len >= prefix_len
        if prefix_ids is None:
            prefix_ids = [random.randint(42, 10000) for _ in range(prefix_len)]
        else:
            assert len(prefix_ids) == prefix_len
    else:
        prefix_ids = []

    return [prefix_ids + [random.randint(42, 10000) for _ in range(input_len-prefix_len)] for _ in range(num_req)]


def detokenize_to_str(token_id_list: list[int]) -> str:
    from transformers import AutoTokenizer
    global tokenizer
    if tokenizer == None:
        assert args.tokenizer_path != ''
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path)
    return tokenizer.decode(token_id_list)


def completion_data(model: str, base_url: str, prompt, output_len: int=10):
    # NOTE: `prompt` should already be the final payload (token-id list or str).
    # Any token_ids -> str conversion must happen BEFORE we enter the timing
    # window — see prepare_payloads() / eval_concurrency() / eval_normal().
    data_template = {
        "model": model,
        "stream": True,
        "max_tokens": output_len,
        "temperature": 0.6,
        "prompt": prompt,
        "top_p": 0.95,
        "ignore_eos": True,
        "return_token_ids": True,
        "stream_options" : {
            "include_usage": True},
    }
    url = f"{base_url}/v1/completions"
    return data_template, url


def prepare_payloads(prompt_ids_list: list[list[int]]) -> list:
    """Convert token-id lists into the wire-format payload (str or list[int]).

    Called OUTSIDE the timing window so the tokenizer.decode() cost — which is
    synchronous, GIL-bound, and can be tens of ms per call on long prompts —
    does NOT pollute throughput measurements. This matches real-world usage:
    a real client already has the prompt string in hand and pays no decode
    cost during inference.
    """
    if args.str_input:
        return [detokenize_to_str(ids) for ids in prompt_ids_list]
    return prompt_ids_list
    
    
async def single_task(prompt, output_len: int = 10, if_print: bool = True, prompt_len: int | None = None):

    data_template, url = completion_data(args.model, args.base_url, prompt=prompt, output_len=output_len)

    t_start = time.time()
    timeout = aiohttp.ClientTimeout(total=6000)
    connector = aiohttp.TCPConnector(limit=0)  # 连接数
    first_token = True
    last_time = t_start
    ttft = 0
    tpot = []
    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
        async with session.post(url, json=data_template) as response:
            # 必须校验状态码：否则 404/500 的错误 JSON 会被当成正常流式输出，
            # 用极短的失败耗时算出虚假的超高吞吐（曾出现 197 万 tokens/s）。
            if response.status != 200:
                body = (await response.read()).decode("utf-8", errors="replace")
                raise RuntimeError(
                    f"request failed: HTTP {response.status}, url={url}, "
                    f"model={data_template.get('model')!r}, body={body[:500]}"
                )
            chunks = []
            async for chunk, _ in response.content.iter_chunks():
                if first_token:
                    last_time = time.time()
                    ttft = last_time - t_start
                    first_token = False
                else:
                    current_time = time.time()
                    tpot.append(current_time - last_time)
                    last_time = current_time
                chunks.append(chunk)
            output = b"".join(chunks).decode("utf-8")

    events = []
    for line in output.splitlines():
        if line.startswith("data:"):
            data = line[5:].strip()
            if data and data != "[DONE]":
                events.append(json.loads(data))
    errors = [event["error"] for event in events if event.get("error")]
    usages = [event["usage"] for event in events if event.get("usage")]
    choices = [choice for event in events for choice in event.get("choices", [])]
    generated_ids = [token for choice in choices for token in (choice.get("token_ids") or [])]
    done = any(line.strip() == "data: [DONE]" for line in output.splitlines())
    if (errors or not choices or not usages or not done
            or usages[-1].get("completion_tokens") != output_len
            or len(generated_ids) != output_len):
        raise RuntimeError(f"invalid completion stream: errors={errors}, usage={usages}, body={output[:500]}")
    if isinstance(prompt, list) and usages[-1].get("prompt_tokens") != len(prompt):
        raise RuntimeError(f"prompt token count mismatch: expected={len(prompt)}, usage={usages[-1]}")
    request_audit.append({"prompt_len": prompt_len, "output_len": output_len,
                          "ttft_first_chunk_s": ttft, "usage": usages[-1],
                          "generated_token_ids": generated_ids, "sse_done": done})

    if if_print:
        # `prompt_len` is the logical token count; for str payloads len(prompt)
        # would be character count and misleading.
        display_len = prompt_len if prompt_len is not None else (
            len(prompt) if isinstance(prompt, list) else "?"
        )
        print(f"prompt_len: {display_len}, ttft: {ttft*1000:.6f} ms", flush=True)

    return ttft, tpot


async def warmup_case(prompt_len: int, prefix_ratio: float) -> None:
    """Populate the exact shared prefix immediately before a timed case."""
    prefix_len = int(prompt_len * prefix_ratio)
    if prefix_len <= 0:
        return

    warmup_payload = prepare_payloads([global_prefix_ids[:prefix_len]])[0]
    print(
        f"case warmup start: prompt_len={prompt_len}, "
        f"prefix_ratio={prefix_ratio:.2f}, prefix_len={prefix_len}",
        flush=True,
    )
    for _ in range(5):
        tasks = [
            asyncio.create_task(
                single_task(
                    warmup_payload,
                    output_len=1,
                    if_print=False,
                    prompt_len=prefix_len,
                )
            )
            for _ in range(args.dp_size * 2)
        ]
        await asyncio.gather(*tasks)
    print("case warmup finished", flush=True)


async def prefill_benchmark():

    # Eagerly load the tokenizer so the first call's `from_pretrained` cost
    # does not show up later (still outside any timing window — this is just
    # to make the prepare phase fast/predictable).
    if args.str_input:
        detokenize_to_str([42])

    # bench
    # Explicit case lengths avoid the legacy range generator's ``max_len-100``
    # endpoint.  For example, ``--input-lengths-k 80`` is exactly 80 * 1024
    # logical input tokens.
    if args.input_lengths_k:
        prompt_len_list = [int(length_k * 1024) for length_k in args.input_lengths_k]
    else:
        prompt_len_list = []
        assert args.max_input_length_k != 0
        min_input_len = int(args.min_input_length_k*1024)
        max_input_len = args.max_input_length_k*1024
        max_step_len = args.max_input_length_step_k*1024

        prompt_len = min_input_len
        while prompt_len < max_input_len-100:
            prompt_len_list.append(prompt_len)
            if prompt_len <= max_step_len:
                prompt_len *= 2
            else:
                prompt_len += max_step_len
        prompt_len_list.append(max_input_len-100)

    global global_prefix_ids
    global_prefix_ids = create_prompts(max(prompt_len_list))[0]

    if args.prefix_cache:
        prefix_ratio_list = list(args.prefix_ratios)
    else:
        prefix_ratio_list = [0]

    chunk_size = args.chunk_size_k * 1024

    save_path = f"{args.save_path}/{time_stamp}_prefill_throughput_results.json"
    result_dict = {
        "metadata": {
            "model": args.model,
            "base_url": args.base_url,
            "input_lengths": prompt_len_list,
            "prefix_ratios": prefix_ratio_list,
            "chunk_size_k": args.chunk_size_k,
            "dp_size": args.dp_size,
            "num_repeats": args.num_repeats,
            "per_case_warmup": True,
            "seed": args.seed,
            "stream_success_validation": True,
            "ttft_definition": "first HTTP response chunk (legacy benchmark)",
        },
        "single_req": {},
        "concurrency": {},
    }
    

    # test single concurrency (only for dp_size == 1)
    for prefix_ratio in prefix_ratio_list:
        print(f"\nPrefix Ratio: {prefix_ratio:.2f}", flush=True)
        if args.measure_single_req:
            throughput_list = []
            for prompt_len in prompt_len_list:
                throughput = await eval_normal(prompt_len=prompt_len, prefix_ratio=prefix_ratio)
                throughput_list.append(throughput)

            result_dict["single_req"][prefix_ratio] = {
                "prompt_len_list": prompt_len_list, 
                "throughput_list": throughput_list
            }

            with open(save_path, "w") as f:
                json.dump(result_dict, f, indent=4)
            print(f"save result dict to {save_path}")

            if args.plot:
                plot_results(result_dict)

        if args.concurrency:
            # test concurrency (all dp_size)
            finished_prompt_len_list = []
            if len(prompt_len_list) > 0:
                throughput_list = []
                ttft_stats_list = []
                for prompt_len in prompt_len_list:
                    prefix_len = int(prompt_len * prefix_ratio)
                    compute_len = prompt_len - prefix_len
                    # Preserve the customer benchmark's original concurrency
                    # calculation exactly for apples-to-apples comparison.
                    concurrency = math.ceil(
                        chunk_size / (prompt_len * (1 - prefix_ratio))
                    )
                    workload = 5 if concurrency > 1 else 4
                    num_reqs = concurrency * workload * args.dp_size
                    print(
                        f"case config: prompt_len={prompt_len}, prefix_len={prefix_len}, "
                        f"compute_len={compute_len}, concurrency_per_dp={concurrency}, "
                        f"workload={workload}, total_requests={num_reqs}",
                        flush=True,
                    )

                    if args.prefix_cache:
                        await warmup_case(
                            prompt_len=prompt_len,
                            prefix_ratio=prefix_ratio,
                        )

                    # should_profile = (prefix_ratio == 0.9)
                    should_profile = False
                    if should_profile:
                        profile_dir = f"/data/cwlin/profiling/{time.time()}"
                        print(f"[Profile] start_profile for prefix_ratio={prefix_ratio}, prompt_len={prompt_len}, output_dir={profile_dir}")
                        requests.post(f"{args.base_url}/start_profile", json={"output_dir": profile_dir})

                    throughput, ttft_stats = await eval_concurrency(
                        prompt_len=prompt_len,
                        concurrency=concurrency,
                        workload=workload,
                        prefix_ratio=prefix_ratio,
                    )

                    if should_profile:
                        print(f"[Profile] stop_profile")
                        requests.post(f"{args.base_url}/stop_profile")

                    throughput_list.append(throughput)
                    ttft_stats_list.append(ttft_stats)
                    finished_prompt_len_list.append(prompt_len)
                
                    result_dict['concurrency'][prefix_ratio] = {
                        "prompt_len_list": finished_prompt_len_list, 
                        "throughput_list": throughput_list,
                        "ttft_stats_list": ttft_stats_list,
                    }

                    with open(save_path, "w") as f:
                        json.dump(result_dict, f, indent=4)
                    with open(f"{args.save_path}/{time_stamp}_request_audit.json", "w") as f:
                        json.dump(request_audit, f, indent=2)
                    print(f"save result dict to {save_path}")

                    if args.plot:
                        plot_results(result_dict)


async def eval_normal(prompt_len: int, prefix_ratio: float) -> float:
    print(f"prompt_len: {prompt_len} start eval single request throughput")
    prefix_len = int(prompt_len * prefix_ratio)
    num_repeats = args.num_repeats
    tmp_throughput_list = []

    prefix_prompt = global_prefix_ids[:prefix_len]

    prompt_ids_list = create_prompts(
        prompt_len,
        num_req=num_repeats+1,
        prefix_len=prefix_len,
        prefix_ids=prefix_prompt,
    )
    # Pre-detokenize all payloads BEFORE any timing starts. Even though
    # eval_normal's t_start is inside single_task (after completion_data),
    # keeping prep here makes the str/id paths symmetric and matches the
    # real-world client model where prompts are already prepared.
    payload_list = prepare_payloads(prompt_ids_list)

    #warmup
    ttft, _ = await single_task(payload_list[-1], if_print=False, prompt_len=prompt_len)
    for payload in payload_list[:-1]:
        ttft, _ = await single_task(payload, prompt_len=prompt_len)
        throughput = (prompt_len-prefix_len)/ttft
        tmp_throughput_list.append(throughput)
    avg_throughput = sum(tmp_throughput_list) / len(tmp_throughput_list)
    return avg_throughput


async def eval_concurrency(
    prompt_len: int,
    concurrency: int,
    workload: int=5,
    prefix_ratio: float=0,
) -> tuple[float, dict[str, float]]:
    print(f"prompt_len: {prompt_len} start eval concurrency throughput")
    dp_size = args.dp_size
    num_reqs = concurrency * workload * dp_size

    prefix_len = int(prompt_len * prefix_ratio)
    prefix_prompt = global_prefix_ids[:prefix_len]

    prompt_ids_list = create_prompts(
        prompt_len,
        num_req=num_reqs,
        prefix_len=prefix_len,
        prefix_ids=prefix_prompt,
    )
    # Pre-detokenize ALL payloads BEFORE t_start. This is the critical fix:
    # previously detokenize_to_str ran inside each concurrent task (a CPU/GIL
    # bound call on potentially 100k+ tokens), serializing the asyncio event
    # loop and inflating t_duration by seconds. Real users send strings that
    # are already prepared; we mirror that here.
    payload_list = prepare_payloads(prompt_ids_list)

    t_start = time.time()
    tasks = [
        asyncio.create_task(
            single_task(payload, output_len=1, if_print=False, prompt_len=prompt_len)
        ) for payload in payload_list
    ]
    results = await tqdm_asyncio.gather(*tasks, desc=f"eval concurrency throughput, prompt_len: {prompt_len}")
    t_end = time.time()
    t_duration = t_end - t_start

    throughput = (prompt_len-prefix_len) * num_reqs / t_duration

    ttft_list = sorted(ttft for ttft, _ in results)

    def percentile(values: list[float], quantile: float) -> float:
        if len(values) == 1:
            return values[0]
        position = (len(values) - 1) * quantile
        lower = math.floor(position)
        upper = math.ceil(position)
        if lower == upper:
            return values[lower]
        weight = position - lower
        return values[lower] * (1 - weight) + values[upper] * weight

    ttft_stats = {
        "num_requests": num_reqs,
        "wall_time_s": t_duration,
        "suffix_tokens_per_request": prompt_len-prefix_len,
        "mean_s": sum(ttft_list) / len(ttft_list),
        "p50_s": percentile(ttft_list, 0.50),
        "p90_s": percentile(ttft_list, 0.90),
        "p99_s": percentile(ttft_list, 0.99),
        "min_s": ttft_list[0],
        "max_s": ttft_list[-1],
    }

    print(
        f"prompt_len: {prompt_len}, throughput: {throughput:.2f} tokens / s, "
        f"TTFT mean/p50/p90/p99: {ttft_stats['mean_s']:.6f}/"
        f"{ttft_stats['p50_s']:.6f}/{ttft_stats['p90_s']:.6f}/"
        f"{ttft_stats['p99_s']:.6f} s",
        flush=True,
    )
    return throughput, ttft_stats


def plot_results(result_dict: dict, save_path: str | None = None):
    import matplotlib.pyplot as plt
    import numpy as np

    plt.figure(figsize=(10, 5))
    for prefix_ratio, results in result_dict["single_req"].items():
        prompt_len_list = results["prompt_len_list"]
        throughput_list = results["throughput_list"]
        compute_len_list = np.array(prompt_len_list) * (1-float(prefix_ratio))

        plt.plot(compute_len_list, throughput_list, marker='o', label=f"Single Request, Prefix={prefix_ratio}")

    for prefix_ratio, results in result_dict["concurrency"].items():
        prompt_len_list = results["prompt_len_list"]
        throughput_list = results["throughput_list"]
        compute_len_list = np.array(prompt_len_list) * (1-float(prefix_ratio))
        
        plt.plot(compute_len_list, throughput_list, marker='o', label=f"Concurrency, Prefix={prefix_ratio}")

    plt.ylim(bottom=0)
    if args.x_log_scale:
        plt.xscale('log')
    plt.xlabel('New Compute Length')
    plt.ylabel('Throughput (tokens/s)')
    plt.title('Prefill Throughput Benchmark')
    plt.legend(bbox_to_anchor=(0.5, 1.05), loc='lower center', ncol=4)

    plt.tight_layout(pad=0.1)
    plt.grid(True)
    if save_path == None:
        save_path = f"{args.save_path}/{time_stamp}_prefill_throughput.png"
    print(f"save result figure to {save_path}")
    plt.savefig(save_path)


def replot():
    assert args.result_path != ''
    with open(args.result_path, "r") as f:
        result_dict = json.load(f)

    suffix = '_prefill_throughput_results.json'
    if args.result_path.endswith(suffix):
        prefix = args.result_path.rstrip(suffix)
    else:
        prefix = f"{args.save_path}/{time_stamp}"
    new_save_path = f"{prefix}_prefill_throughput.png"
    plot_results(result_dict=result_dict, save_path=new_save_path)
    


if __name__ == '__main__':
    argparser = argparse.ArgumentParser(description='Prefill Throughput Benchmark')

    argparser.add_argument(
        '--base-url',
        type=str,
        default='http://127.0.0.1:8080',
    )

    argparser.add_argument(
        '--model',
        type=str,
        default='DeepSeek-V3-Pro',
    )

    argparser.add_argument(
        '--min-input-length-k',
        type=float,
        default=1,
        help='min input length test, '
        '--min-input-length-k 1 means 1024.'
    )

    argparser.add_argument(
        '--max-input-length-k',
        type=int,
        default=0,
        help='max input length test, '
        '--max-input-length-k 128 means 128k.'
    )

    argparser.add_argument(
        '--max-input-length-step-k',
        type=int,
        default=32,
    )

    argparser.add_argument(
        '--input-lengths-k',
        type=float,
        nargs='+',
        default=None,
        help='Explicit input lengths in Ki tokens. Overrides the min/max range.',
    )

    argparser.add_argument(
        '--prefix-ratios',
        type=float,
        nargs='+',
        default=[0.8, 0.9, 0.95],
        help='Prefix-cache ratios to benchmark.',
    )

    argparser.add_argument(
        '--chunk-size-k',
        type=int,
        default=8,
    )

    argparser.add_argument(
        '--num-repeats',
        type=int,
        default=3,
    )

    argparser.add_argument(
        '--prefix-cache',
        action=argparse.BooleanOptionalAction,
        default=True,
    )

    argparser.add_argument(
        '--concurrency',
        action=argparse.BooleanOptionalAction,
        default=True,
    )

    argparser.add_argument(
        '--dp-size',
        type=int,
        default=1,
    )

    argparser.add_argument(
        '--str-input',
        action=argparse.BooleanOptionalAction,
        default=False,
        help='Default we use token_ids_list as prompt. '
        'If inference engine does not support token_ids_list as input, '
        'we can set --str-input and we will detokenizer token_ids_list to str.'
    )

    argparser.add_argument(
        '--tokenizer-path',
        type=str,
        default='',
    )

    argparser.add_argument(
        '--plot',
        action=argparse.BooleanOptionalAction,
        default=True,
    )

    argparser.add_argument(
        '--x-log-scale',
        action=argparse.BooleanOptionalAction,
        default=False,
    )

    argparser.add_argument(
        '--save-path',
        type=str,
        default="./",
    )

    argparser.add_argument(
        '--replot',
        action=argparse.BooleanOptionalAction,
        default=False,
    )

    argparser.add_argument(
        '--result-path',
        type=str,
        default="",
    )

    argparser.add_argument('--seed', type=int, default=20260924)
    argparser.add_argument('--measure-single-req', action=argparse.BooleanOptionalAction, default=False)
    args = argparser.parse_args()
    random.seed(args.seed)

    if any(ratio < 0 or ratio >= 1 for ratio in args.prefix_ratios):
        argparser.error('--prefix-ratios values must be in [0, 1)')
    if args.input_lengths_k and any(length <= 0 for length in args.input_lengths_k):
        argparser.error('--input-lengths-k values must be positive')

    if args.replot:
        replot()
    else:
        try:
            asyncio.run(prefill_benchmark())
        finally:
            with open(f"{args.save_path}/{time_stamp}_request_audit.json", "w") as f:
                json.dump(request_audit, f, indent=2)


# python3 prefill_throughput.py --base-url http://127.0.0.1:8080 --model DeepSeek-V3 --max-input-length-k 128 
