#!/usr/bin/env python3
"""
生成随机token数据集用于大模型性能benchmark测试
"""

import argparse
import json
import random
import numpy as np
from typing import List, Dict
from transformers import AutoTokenizer


def parse_token_lengths(lengths_str: str) -> List[int]:
    """解析token长度参数，支持逗号分隔的多个值，支持k/K后缀"""
    lengths = []
    for item in lengths_str.split(','):
        item = item.strip()
        if item.lower().endswith('k'):
            lengths.append(int(item[:-1]) * 1024)
        else:
            lengths.append(int(item))
    return lengths


def generate_random_tokens(tokenizer, num_tokens: int, seed: int = None) -> List[int]:
    """生成随机token序列"""
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    # 获取tokenizer的词汇表大小
    vocab_size = len(tokenizer)

    # 生成随机token IDs
    # 避免使用特殊token（如PAD, EOS, BOS等）
    tokens = []
    special_tokens = set(tokenizer.all_special_ids)

    # 获取常规token范围（排除特殊token）
    valid_tokens = [i for i in range(vocab_size) if i not in special_tokens]

    while len(tokens) < num_tokens:
        remaining = num_tokens - len(tokens)
        batch = np.random.choice(valid_tokens, size=min(remaining, 10000))
        tokens.extend(batch.tolist())

    return tokens[:num_tokens]


def tokens_to_text(tokenizer, tokens: List[int]) -> str:
    """将token序列转换为文本"""
    return tokenizer.decode(tokens, skip_special_tokens=False)


def parse_token_lengths(lengths_str: str) -> List[int]:
    """解析token长度参数，支持逗号分隔的多个值，支持k/K后缀"""
    lengths = []
    for item in lengths_str.split(','):
        item = item.strip()
        if item.lower().endswith('k'):
            lengths.append(int(item[:-1]) * 1024)
        else:
            lengths.append(int(item))
    return lengths


def generate_dataset(
    tokenizer_name: str,
    token_lengths: List[int],
    num_query: int,
    enable_prefix: bool,
    enable_tool_use: bool,
    output_file: str,
    output_tokens: List[int] = None,
    user_input_tokens: int = None,
    seed: int = None
):
    """生成数据集"""
    print(f"Loading tokenizer: {tokenizer_name}")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=True)
    vocab_size = len(tokenizer)
    print(f"Tokenizer loaded. Vocabulary size: {vocab_size}")

    # 验证 output_tokens 和 token_lengths 长度一致
    if output_tokens and len(output_tokens) != len(token_lengths):
        raise ValueError(f"output_tokens 数量({len(output_tokens)}) 必须与 token_lengths 数量({len(token_lengths)})一致")

    dataset = []
    total_items = num_query * len(token_lengths)

    # 如果启用tool_use，生成一个固定的初始序列
    fixed_system_tokens = None
    if enable_tool_use:
        # 如果指定了 user_input_tokens，则生成固定的 system prompt 部分
        if user_input_tokens is not None and user_input_tokens > 0:
            first_length = token_lengths[0]
            if user_input_tokens >= first_length:
                raise ValueError(f"user_input_tokens ({user_input_tokens}) 必须小于第一个长度 ({first_length})")
            system_length = first_length - user_input_tokens
            fixed_system_tokens = generate_random_tokens(tokenizer, system_length, seed=42)
            print(f"Generated fixed system prompt for tool_use mode (length: {len(fixed_system_tokens)}, user_input: {user_input_tokens})")
        else:
            # 原有逻辑：生成完整的固定序列
            fixed_system_tokens = generate_random_tokens(tokenizer, max(token_lengths), seed=42)
            print(f"Generated fixed sequence for tool_use mode (length: {len(fixed_system_tokens)})")

    # 生成数据
    global_id = 0
    previous_sequence = None

    for query_idx in range(num_query):
        print(f"\nProcessing query {query_idx + 1}/{num_query}")

        for length_idx, target_length in enumerate(token_lengths):
            # 生成token序列
            if enable_tool_use and fixed_system_tokens is not None and length_idx == 0:
                # tool_use模式：仅第一个长度序列使用固定序列
                if user_input_tokens is not None and user_input_tokens > 0:
                    # 拆分模式：固定 system prompt + 随机 user input
                    user_tokens = generate_random_tokens(
                        tokenizer,
                        user_input_tokens,
                        seed=seed + global_id if seed is not None else None
                    )
                    current_tokens = fixed_system_tokens + user_tokens
                else:
                    # 原有模式：使用固定序列的前N个token
                    current_tokens = fixed_system_tokens[:target_length]
            elif enable_prefix and previous_sequence is not None:
                # prefix模式：复用前一个序列，并扩展到新长度
                if len(previous_sequence) >= target_length:
                    current_tokens = previous_sequence[:target_length]
                else:
                    # 扩展序列
                    additional_tokens = generate_random_tokens(
                        tokenizer,
                        target_length - len(previous_sequence),
                        seed=seed + global_id if seed is not None else None
                    )
                    current_tokens = previous_sequence + additional_tokens
            else:
                # 生成新的随机序列
                current_tokens = generate_random_tokens(
                    tokenizer,
                    target_length,
                    seed=seed + global_id if seed is not None else None
                )

            # 转换为文本
            text = tokens_to_text(tokenizer, current_tokens)

            # 构建数据项
            item = {
                "id": global_id,
                "input_tokens_len": target_length
            }

            # 如果有 output_tokens，添加 output_tokens_len
            if output_tokens:
                item["output_tokens_len"] = output_tokens[length_idx]

            # 所有序列都作为单个 user 消息
            item["messages"] = [
                {
                    "content": text,
                    "role": "user"
                }
            ]

            # 添加到数据集
            dataset.append(item)

            print(f"  Generated item {global_id}: "
                  f"input_tokens={target_length}, "
                  f"output_tokens={output_tokens[length_idx] if output_tokens else 'N/A'}")

            # 更新状态
            previous_sequence = current_tokens
            global_id += 1

        # 如果不启用prefix模式，重置previous_sequence
        if not enable_prefix:
            previous_sequence = None

    # 保存为JSON
    print(f"\nSaving dataset to {output_file}")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(dataset, f, ensure_ascii=False, indent=2)

    print(f"Dataset generation complete!")
    print(f"Total items: {len(dataset)}")
    print(f"File: {output_file}")


def main():
    parser = argparse.ArgumentParser(
        description='生成随机token数据集用于大模型性能benchmark测试',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
示例用法:
  # 基本用法
  python generate_token_dataset.py --tokenizer Qwen/Qwen2.5-7B --lengths 1k,2k,4k --num-query 10 --output dataset.json

  # 启用prefix模式（后序包含前序的内容）
  python generate_token_dataset.py --tokenizer Qwen/Qwen2.5-7B --lengths 1k,2k,4k --num-query 10 --prefix --output dataset.json

  # 启用tool_use模式（所有数据的第一序列相同）
  python generate_token_dataset.py --tokenizer Qwen/Qwen2.5-7B --lengths 1k,2k,4k --num-query 10 --tool-use --output dataset.json

  # 混合使用prefix和tool_use
  python generate_token_dataset.py --tokenizer Qwen/Qwen2.5-7B --lengths 512,1024,2048 --num-query 5 --prefix --tool-use --output dataset.json

  # 使用固定随机种子
  python generate_token_dataset.py --tokenizer Qwen/Qwen2.5-7B --lengths 1k,2k --num-query 10 --seed 123 --output dataset.json
        '''
    )

    parser.add_argument(
        '--tokenizer', '-t',
        default='/Volumes/data/讯方技术/hw glm4.7/qwen3_tokenizer',
        type=str,
        required=True,
        help='使用的tokenizer名称或路径（例如: Qwen/Qwen2.5-7B 或 /path/to/tokenizer）'
    )

    parser.add_argument(
        '--lengths', '-l',
        type=str,
        required=True,
        help='生成token的长度，多个长度用逗号分隔，支持k/K后缀（例如: 1k,2k,4k 或 1024,2048,4096）'
    )

    parser.add_argument(
        '--output-tokens',
        type=str,
        default=None,
        help='指定模型输出的token数量，多个值用逗号分隔，支持k/K后缀，必须与lengths数量一致（例如: 1k,2k,4k）'
    )

    parser.add_argument(
        '--num-query', '-n',
        type=int,
        required=True,
        help='创建多少条数据（每个长度会生成num_query条）'
    )

    parser.add_argument(
        '--output', '-o',
        type=str,
        default='dataset.json',
        help='输出JSON文件路径（默认: dataset.json）'
    )

    parser.add_argument(
        '--prefix',
        action='store_true',
        help='启用prefix模式：后一个长度序列的前面部分是前一个长度序列的内容'
    )

    parser.add_argument(
        '--tool-use',
        action='store_true',
        help='启用tool_use模式：每个query的第一个长度序列使用固定token，其他长度序列重新生成随机token'
    )

    parser.add_argument(
        '--user-input-tokens',
        type=int,
        default=None,
        help='在tool_use模式下，指定第一个长度序列中user input部分的token数量（剩余部分作为固定的system prompt）'
    )

    parser.add_argument(
        '--seed', '-s',
        type=int,
        default=42,
        help='随机种子（用于可复现的结果）'
    )

    args = parser.parse_args()

    # 解析长度参数
    token_lengths = parse_token_lengths(args.lengths)

    # 解析 output_tokens 参数
    output_tokens = None
    if args.output_tokens:
        output_tokens = parse_token_lengths(args.output_tokens)

    print(f"Token lengths: {token_lengths}")
    if output_tokens:
        print(f"Output tokens: {output_tokens}")
    print(f"Total queries: {args.num_query}")
    print(f"Total items to generate: {args.num_query * len(token_lengths)}")
    print(f"Prefix mode: {'enabled' if args.prefix else 'disabled'}")
    print(f"Tool_use mode: {'enabled' if args.tool_use else 'disabled'}")
    if args.tool_use and args.user_input_tokens:
        print(f"User input tokens: {args.user_input_tokens} (first sequence will be split into system prompt + user input)")
    if args.seed:
        print(f"Random seed: {args.seed}")

    # 生成数据集
    generate_dataset(
        tokenizer_name=args.tokenizer,
        token_lengths=token_lengths,
        num_query=args.num_query,
        enable_prefix=args.prefix,
        enable_tool_use=args.tool_use,
        output_file=args.output,
        output_tokens=output_tokens,
        user_input_tokens=args.user_input_tokens,
        seed=args.seed
    )


if __name__ == '__main__':
    main()
