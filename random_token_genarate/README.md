# 随机Token数据集生成器

用于大模型性能benchmark测试的随机token数据集生成工具。

## 功能特性

- 支持指定任意tokenizer（HuggingFace模型路径或本地路径）
- 支持指定多个token长度（支持k/K后缀，如1k, 2k, 4k）
- 控制生成数据的数量（num_query参数）
- **Prefix模式**：后一个长度序列的前面部分是前一个长度序列的内容
- **Tool_use模式**：所有生成的数据中第一个序列的token数据完全相同
- 支持固定随机种子，保证结果可复现
- 输出标准JSON格式

## 安装依赖

```bash
pip install -r requirements.txt
```

## 使用方法

### 基本用法

```bash
python generate_token_dataset.py \
  --tokenizer Qwen/Qwen2.5-7B \
  --lengths 1k,2k,4k \
  --num-query 10 \
  --output dataset.json
```

### 启用Prefix模式

在prefix模式下，后一个长度序列会包含前一个序列的内容：

```bash
python generate_token_dataset.py \
  --tokenizer Qwen/Qwen2.5-7B \
  --lengths 1k,2k,4k \
  --num-query 10 \
  --prefix \
  --output dataset.json
```

**示例**：如果长度设置为1k, 2k, 3k
- 第1条：1k tokens（随机生成）
- 第2条：2k tokens（前1k是第1条的内容）
- 第3条：3k tokens（前2k是第2条的内容）

### 启用Tool_use模式

在tool_use模式下，所有数据的第一序列token完全相同：

```bash
python generate_token_dataset.py \
  --tokenizer Qwen/Qwen2.5-7B \
  --lengths 1k,2k,4k \
  --num-query 10 \
  --tool-use \
  --output dataset.json
```

### 拆分 System Prompt 和 User Input

在tool_use模式下，可以指定第一个序列中 user input 部分的 token 数量，剩余部分作为固定的 system prompt（所有样本共享），user input 部分随机生成：

```bash
python generate_token_dataset.py \
  --tokenizer Qwen/Qwen2.5-7B \
  --lengths 7100,2k,4k \
  --output-tokens 1k,2k,3k \
  --num-query 10 \
  --tool-use \
  --user-input-tokens 100 \
  --output dataset.json
```

**示例**：第一个长度为 7100，user-input-tokens 为 100
- System prompt（7000 token）：固定，所有样本共享
- User input（100 token）：每个样本随机生成
- 完整 input（7100 token）：保存为单条 user 消息，包含 system prompt + user input

### 指定输出 Token 数量

使用 `--output-tokens` 参数指定模型输出的 token 数量，必须与 `--lengths` 数量一致：

```bash
python generate_token_dataset.py \
  --tokenizer Qwen/Qwen2.5-7B \
  --lengths 7100,2048,4096 \
  --output-tokens 1024,2048,3072 \
  --num-query 10 \
  --tool-use \
  --user-input-tokens 100 \
  --output dataset.json
```

### 混合使用Prefix和Tool_use

```bash
python generate_token_dataset.py \
  --tokenizer Qwen/Qwen2.5-7B \
  --lengths 512,1024,2048 \
  --num-query 5 \
  --prefix \
  --tool-use \
  --output dataset.json
```

### 使用固定随机种子

保证每次运行生成相同的数据：

```bash
python generate_token_dataset.py \
  --tokenizer Qwen/Qwen2.5-7B \
  --lengths 1k,2k \
  --num-query 10 \
  --seed 123 \
  --output dataset.json
```

## 参数说明

| 参数 | 简写 | 必填 | 说明 |
|------|------|------|------|
| `--tokenizer` | `-t` | 是 | Tokenizer名称或路径 |
| `--lengths` | `-l` | 是 | Token长度，逗号分隔，支持k/K后缀 |
| `--output-tokens` | - | 否 | 模型输出的token数量，逗号分隔，支持k/K后缀，必须与lengths数量一致 |
| `--num-query` | `-n` | 是 | 生成多少条数据 |
| `--output` | `-o` | 否 | 输出文件路径（默认: dataset.json） |
| `--prefix` | - | 否 | 启用prefix模式 |
| `--tool-use` | - | 否 | 启用tool_use模式 |
| `--user-input-tokens` | - | 否 | tool_use模式下，第一个序列中user input的token数量 |
| `--seed` | `-s` | 否 | 随机种子 |

## 输出格式

生成的JSON文件格式：

```json
[
  {
    "id": 0,
    "messages": [
      {
        "content": "完整的输入内容（包含固定的 system prompt 部分 + 随机的 user input 部分）...",
        "role": "user"
      }
    ],
    "output_tokens_len": 1024,
    "input_tokens_len": 7100
  },
  {
    "id": 1,
    "messages": [
      {
        "content": "随机的输入内容...",
        "role": "user"
      }
    ],
    "output_tokens_len": 2048,
    "input_tokens_len": 2048
  }
]
```

**字段说明：**
- `id`: 数据序号（从0开始）
- `messages`: 消息数组
  - `role`: 消息角色（仅 user）
  - `content`: 消息内容
- `input_tokens_len`: 输入序列的 token 总数
- `output_tokens_len`: 指定模型输出的 token 数（需要使用 --output-tokens 参数）

**注意：**
- 所有序列都保存为单条 `user` 消息
- 当启用 `--tool-use` 和 `--user-input-tokens` 时，第一个序列内部由固定的 system prompt + 随机的 user input 组成，但保存为单条消息

## 使用示例数据量

| 长度配置 | num_query | 总数据条数 |
|---------|-----------|-----------|
| 1k,2k,4k | 10 | 30 |
| 512,1024,2048,4096 | 5 | 20 |
| 1k | 100 | 100 |

## 注意事项

1. 生成大量长token数据可能需要较长时间和较多内存
2. 建议首次使用时先用较小的参数测试
3. Tool_use模式会使用固定的随机种子（42）生成固定序列
4. 生成的token会避免使用特殊token（PAD, EOS, BOS等）
