#!/usr/bin/env python3
"""
工具调用数据集生成脚本
支持 vllm OpenAI 格式和老版本 ollama API 格式
"""

import json
import time
import argparse
import requests
import random
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import re


class TokenCounter:
    """简单的 token 计数器，使用字符数的近似估算"""

    @staticmethod
    def count_tokens(text: str) -> int:
        """
        近似计算 token 数量
        中文约 1.5-2 字符 = 1 token
        英文约 4 字符 = 1 token
        这里使用一个混合的估算方法
        """
        if not text:
            return 0

        # 统计中文字符
        chinese_chars = len(re.findall(r'[\u4e00-\u9fff]', text))
        # 统计英文字符
        english_chars = len(text) - chinese_chars

        # 近似计算：中文 1.5 字符/token，英文 4 字符/token
        tokens = int(chinese_chars / 1.5 + english_chars / 4)

        return max(1, tokens)


class APIClient:
    """统一的 API 客户端，支持 OpenAI 和 Ollama 格式"""

    def __init__(self, api_type: str, base_url: str, api_key: str, model: str):
        self.api_type = api_type.lower()
        self.base_url = base_url.rstrip('/')
        self.api_key = api_key
        self.model = model

        if self.api_type == "openai":
            self.chat_url = f"{self.base_url}/chat/completions"
        elif self.api_type == "ollama":
            self.chat_url = f"{self.base_url}/api/chat"
        else:
            raise ValueError(f"不支持的 API 类型: {api_type}")

    def call_api(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int,
        temperature: float = 0.8,
        top_p: float = 0.95,
        tools: Optional[List[Dict]] = None
    ) -> str:
        """调用 API 生成内容"""

        if self.api_type == "openai":
            return self._call_openai(messages, max_tokens, temperature, top_p, tools)
        else:
            return self._call_ollama(messages, max_tokens, temperature, top_p, tools)

    def _call_openai(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int,
        temperature: float,
        top_p: float,
        tools: Optional[List[Dict]]
    ) -> str:
        """调用 OpenAI 兼容的 API（如 vllm）"""

        headers = {
            "Content-Type": "application/json",
        }

        if self.api_key and self.api_key != "empty":
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
        }

        if tools:
            payload["tools"] = tools

        try:
            response = requests.post(self.chat_url, headers=headers, json=payload, timeout=300)
            response.raise_for_status()
            data = response.json()

            # OpenAI 格式返回
            if "choices" in data and len(data["choices"]) > 0:
                return data["choices"][0]["message"]["content"]
            else:
                raise ValueError("API 返回格式异常")

        except requests.exceptions.RequestException as e:
            raise Exception(f"API 请求失败: {e}")

    def _call_ollama(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int,
        temperature: float,
        top_p: float,
        tools: Optional[List[Dict]]
    ) -> str:
        """调用老版本 Ollama API"""

        payload = {
            "model": self.model,
            "messages": messages,
            "options": {
                "num_predict": max_tokens,
                "temperature": temperature,
                "top_p": top_p,
            }
        }

        if tools:
            payload["tools"] = tools

        try:
            response = requests.post(self.chat_url, json=payload, timeout=300)
            response.raise_for_status()
            data = response.json()

            # Ollama 格式返回
            if "message" in data and "content" in data["message"]:
                return data["message"]["content"]
            else:
                raise ValueError("Ollama API 返回格式异常")

        except requests.exceptions.RequestException as e:
            raise Exception(f"Ollama API 请求失败: {e}")


class DatasetGenerator:
    """数据集生成器"""

    def __init__(self, config_path: str):
        self.config = self._load_config(config_path)
        self.client = APIClient(
            self.config["api_type"],
            self.config["api_base"],
            self.config["api_key"],
            self.config["model"]
        )
        self.token_counter = TokenCounter()
        self.tools = self._load_tools()
        self.tool_use_prompt = self._load_tool_use_prompt()
        self.first_sequence_content = None  # 存储第一个序列的内容
        self.system_prompt = None  # 存储固定的 system prompt
        self.system_tokens = self.config.get("system_tokens", 7000)  # system prompt token 数
        self.user_tokens = self.config.get("user_tokens", 100)  # user input token 数

    def _load_config(self, config_path: str) -> Dict:
        """加载配置文件"""
        with open(config_path, 'r', encoding='utf-8') as f:
            return json.load(f)

    def _load_tools(self) -> List[Dict]:
        """加载工具定义"""
        tools_file = self.config.get("tools_file", "tools.json")
        with open(tools_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
            return data.get("tools", [])

    def _load_tool_use_prompt(self) -> str:
        """加载工具调用提示词模板"""
        prompt_file = self.config.get("tool_use_prompt_file", "prompts/tool_use_prompt.txt")
        with open(prompt_file, 'r', encoding='utf-8') as f:
            return f.read()

    def _format_tools(self) -> str:
        """格式化工具定义为字符串"""
        tools_desc = []
        for tool in self.tools:
            if "function" in tool:
                func = tool["function"]
                desc = f"- {func['name']}: {func['description']}"
                tools_desc.append(desc)
        return "\n".join(tools_desc)

    def _generate_with_retry(self, messages: List[Dict], max_tokens: int, tools: Optional[List] = None) -> str:
        """带重试的生成"""
        retry_attempts = self.config.get("retry_attempts", 3)
        retry_delay = self.config.get("retry_delay", 2)

        for attempt in range(retry_attempts):
            try:
                content = self.client.call_api(
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=self.config.get("temperature", 0.8),
                    top_p=self.config.get("top_p", 0.95),
                    tools=tools
                )
                return content
            except Exception as e:
                print(f"  生成失败 (尝试 {attempt + 1}/{retry_attempts}): {e}")
                if attempt < retry_attempts - 1:
                    time.sleep(retry_delay)
                else:
                    raise

    def _generate_random_user_input(self, target_tokens: int) -> str:
        """生成随机的用户输入"""
        # 随机选择任务类型
        task_types = [
            "帮我分析最新的科技新闻",
            "请搜索相关的行业报告",
            "我需要制定一个旅游计划",
            "帮我查询并分析一些数据",
            "请为我总结最近的财经资讯",
            "搜索并分析市场趋势",
            "帮我规划一次商务出行",
            "查询并分析竞品信息",
            "搜索最新的研究成果",
            "帮我分析用户反馈数据"
        ]

        # 随机组合生成多样化的用户输入
        num_tasks = random.randint(1, 3)
        selected_tasks = random.sample(task_types, num_tasks)

        # 添加一些随机的上下文信息
        contexts = [
            "请尽可能详细地",
            "我需要比较全面的信息",
            "请重点关注关键点",
            "请提供详细的数据支持",
            "我需要深入的分析",
            "请帮我整理成结构化的报告",
            "请关注最新的发展趋势"
        ]

        user_input = random.choice(contexts) + "，" + "，".join(selected_tasks)

        # 如果生成的太短，补充一些额外的要求
        current_tokens = self.token_counter.count_tokens(user_input)
        if current_tokens < target_tokens:
            additional_requirements = [
                "\n\n具体要求：\n1. 数据来源要可靠\n2. 分析要深入\n3. 结论要有依据",
                "\n\n请按照以下格式输出：\n- 摘要\n- 详细分析\n- 结论建议",
                "\n\n需要包含：\n1. 背景介绍\n2. 主要内容\n3. 关键发现\n4. 建议",
            ]
            user_input += random.choice(additional_requirements)

        return user_input

    def _split_content_by_tokens(self, content: str, split_token_ratio: float) -> Tuple[str, str]:
        """按照 token 比例拆分内容为 system 和 user 两部分"""
        total_tokens = self.token_counter.count_tokens(content)
        target_system_tokens = int(total_tokens * split_token_ratio)

        # 按字符数近似拆分（中文约 1.5 字符/token，英文约 4 字符/token）
        # 保守估计使用 2 字符/token
        target_chars = target_system_tokens * 2

        if target_chars >= len(content):
            # 如果需要的内容比生成的还长，全部作为 system
            return content, ""

        # 按字符数拆分
        system_content = content[:target_chars]
        user_content = content[target_chars:]

        return system_content, user_content

    def _generate_tool_use_content(self, target_tokens: int, is_first_sequence: bool = True) -> Tuple[str, str]:
        """
        生成工具调用内容
        返回: (system_prompt, user_input)
        """
        # 如果启用了 tool_use 且已经生成过第一个序列，使用已有的 system prompt
        if self.config.get("enable_tool_use", False) and self.system_prompt:
            # system prompt 是固定的，user input 随机生成
            user_input = self._generate_random_user_input(self.user_tokens)
            return self.system_prompt, user_input

        # 第一个序列：生成 system + user 的完整内容
        total_tokens = self.system_tokens + self.user_tokens

        # 准备提示词
        tools_desc = self._format_tools()
        target_chars = total_tokens * 2  # 近似转换

        prompt = self.tool_use_prompt.format(
            target_tokens=total_tokens,
            target_chars=target_chars,
            tools=tools_desc
        )

        messages = [
            {"role": "user", "content": prompt}
        ]

        # 生成内容
        content = self._generate_with_retry(messages, total_tokens, tools=self.tools)

        # 拆分为 system 和 user
        split_ratio = self.system_tokens / total_tokens
        system_content, user_content = self._split_content_by_tokens(content, split_ratio)

        # 如果启用了 tool_use，保存 system prompt
        if self.config.get("enable_tool_use", False):
            self.system_prompt = system_content
        else:
            self.system_prompt = None

        # 如果 user_content 太短或为空，生成一个随机 user input
        if not user_content or self.token_counter.count_tokens(user_content) < self.user_tokens // 2:
            user_content = self._generate_random_user_input(self.user_tokens)

        return system_content, user_content

    def _generate_continuation(self, previous_content: str, target_tokens: int, length_index: int) -> str:
        """生成后续内容（基于前序内容继续生成）"""
        # 准备提示词，让模型继续之前的对话
        prompt = f"""请基于以下对话内容，继续生成后续的工具调用和回复。
继续生成的内容要自然流畅，保持与前面内容的连贯性。
后续内容需要包含 {target_tokens} tokens 左右。

前面的对话内容：
{previous_content}

请继续生成后续的对话内容。"""

        messages = [
            {"role": "user", "content": prompt}
        ]

        content = self._generate_with_retry(messages, target_tokens, tools=self.tools)
        return content

    def _apply_prefix(self, sequences: List[str], target_lengths: List[int]) -> List[str]:
        """应用 prefix 机制：后续序列的前面部分是前一个序列的数据"""
        if not self.config.get("enable_prefix", False):
            return sequences

        result = []
        for i, (seq, target_len) in enumerate(zip(sequences, target_lengths)):
            if i == 0:
                # 第一个序列保持不变
                result.append(seq)
            else:
                # 后续序列：前一个序列的内容 + 新生成的内容
                previous_seq = result[i - 1]
                # 计算需要补充的 token 数
                previous_tokens = self.token_counter.count_tokens(previous_seq)
                additional_tokens = target_len - previous_tokens

                if additional_tokens > 0:
                    # 生成补充内容
                    continuation = self._generate_continuation(previous_seq, additional_tokens, i)
                    # 拼接
                    new_seq = previous_seq + "\n\n" + continuation
                    result.append(new_seq)
                else:
                    # 如果前一个序列已经超过目标长度，直接使用
                    result.append(previous_seq)

        return result

    def _count_message_tokens(self, messages: List[Dict[str, str]]) -> int:
        """计算 messages 的 token 数"""
        total = 0
        for msg in messages:
            total += self.token_counter.count_tokens(msg.get("content", ""))
        return total

    def generate(self) -> List[Dict[str, Any]]:
        """生成数据集"""
        print(f"开始生成数据集...")
        print(f"API 类型: {self.config['api_type']}")
        print(f"模型: {self.config['model']}")
        print(f"生成数量: {self.config['num_query']}")
        print(f"输出 token 长度序列: {self.config['output_token_lengths']}")
        print(f"启用 prefix: {self.config.get('enable_prefix', False)}")
        print(f"启用 tool_use: {self.config.get('enable_tool_use', False)}")
        print(f"System prompt tokens: {self.system_tokens}")
        print(f"User input tokens: {self.user_tokens}")
        print("-" * 50)

        dataset = []
        output_lengths = self.config["output_token_lengths"]
        num_query = self.config["num_query"]

        for query_id in range(num_query):
            print(f"\n生成数据 {query_id + 1}/{num_query}...")

            # 如果不启用 tool_use，每次重置 system prompt
            if not self.config.get("enable_tool_use", False):
                self.system_prompt = None

            # 为每个输出长度生成数据
            for length_idx, target_len in enumerate(output_lengths):
                print(f"  生成输出长度 {target_len} tokens (序列 {length_idx + 1}/{len(output_lengths)})...")

                # 生成 system 和 user 内容
                is_first_sequence = (length_idx == 0)
                system_prompt, user_input = self._generate_tool_use_content(target_len, is_first_sequence)

                # 构建 messages，包含 system 和 user 角色
                messages = [
                    {
                        "role": "system",
                        "content": system_prompt
                    },
                    {
                        "role": "user",
                        "content": user_input
                    }
                ]

                # 计算 token 数
                input_tokens = self._count_message_tokens(messages)
                output_tokens = target_len

                # 构建数据条目
                entry = {
                    "id": query_id * len(output_lengths) + length_idx,
                    "messages": messages,
                    "output_tokens_len": output_tokens,
                    "input_tokens_len": input_tokens
                }

                dataset.append(entry)
                system_tokens_count = self.token_counter.count_tokens(system_prompt)
                user_tokens_count = self.token_counter.count_tokens(user_input)
                print(f"    System tokens: {system_tokens_count}, User tokens: {user_tokens_count}, 总计: {input_tokens}")

        print("\n" + "=" * 50)
        print(f"数据集生成完成！共生成 {len(dataset)} 条数据")
        print(f"保存到: {self.config['output_file']}")

        return dataset

    def save_dataset(self, dataset: List[Dict[str, Any]]):
        """保存数据集到文件"""
        output_file = self.config["output_file"]
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(dataset, f, ensure_ascii=False, indent=2)

        print(f"数据集已保存到 {output_path}")


def main():
    parser = argparse.ArgumentParser(description="工具调用数据集生成器")
    parser.add_argument(
        "--config",
        type=str,
        default="config.json",
        help="配置文件路径 (默认: config.json)"
    )

    args = parser.parse_args()

    # 创建生成器
    generator = DatasetGenerator(args.config)

    # 生成数据集
    dataset = generator.generate()

    # 保存数据集
    generator.save_dataset(dataset)


if __name__ == "__main__":
    main()
