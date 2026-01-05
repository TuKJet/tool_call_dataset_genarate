# 工具调用数据集生成器

这是一个用于生成工具调用数据集的脚本，支持使用大模型 API 生成用于性能 benchmark 测试的数据集。

## 功能特性

- **多 API 兼容**：同时支持 vllm 的 OpenAI 格式和老版本 ollama 的 `api/chat` 格式
- **灵活的生成长度控制**：可以指定多个输出 token 长度，按顺序生成
- **System/User 拆分**：第一个序列自动拆分为 system prompt 和 user input，system prompt 所有数据共用，user input 每次随机生成
- **Prefix 机制**：可选启用，后续长度的序列会包含前面序列的内容
- **Tool Use 机制**：可选启用，system prompt 固定（所有 query 共享），模拟真实的工具调用场景
- **重试机制**：自动重试失败的 API 请求
- **Token 计数**：自动估算输入和输出的 token 数量

## 目录结构

```
.
├── config.json                  # 配置文件
├── tools.json                   # 工具定义文件
├── generate_dataset.py          # 主脚本
├── prompts/
│   └── tool_use_prompt.txt      # 工具调用提示词模板
├── output/                      # 输出目录
└── README.md                    # 本文件
```

## 安装依赖

```bash
pip install requests
```

## 配置说明

编辑 `config.json` 文件：

```json
{
  "api_type": "openai",          // API 类型: "openai" 或 "ollama"
  "api_base": "http://localhost:8000/v1",  // API 基础 URL
  "api_key": "empty",            // API 密钥 (OpenAI 格式需要，ollama 可以为 "empty")
  "model": "your-model-name",    // 模型名称
  "num_query": 10,               // 总共生成多少条数据（每个长度）
  "output_token_lengths": [1000, 2000, 3000],  // 输出 token 长度序列
  "max_tokens": 8000,            // 最大生成 token 数
  "temperature": 0.8,            // 生成温度
  "top_p": 0.95,                 // top_p 采样参数
  "enable_prefix": true,         // 是否启用 prefix 机制
  "enable_tool_use": true,       // 是否启用 tool_use 机制
  "system_tokens": 7000,         // system prompt 的 token 数（所有数据共用）
  "user_tokens": 100,            // user input 的 token 数（每次随机生成）
  "output_file": "output/tool_call_dataset.json",  // 输出文件路径
  "tool_use_prompt_file": "prompts/tool_use_prompt.txt",  // 提示词模板文件
  "tools_file": "tools.json",    // 工具定义文件
  "target_input_tokens": 7100,   // 目标输入 token 数（用于提示词模板）
  "retry_attempts": 3,           // 重试次数
  "retry_delay": 2               // 重试延迟（秒）
}
```

### 配置参数详解

#### API 配置

- **api_type**: API 类型
  - `openai`: vllm 等兼容 OpenAI 格式的 API
  - `ollama`: 老版本 ollama 的 `api/chat` 格式

- **api_base**: API 基础 URL
  - vllm: `http://localhost:8000/v1`
  - ollama: `http://localhost:11434`

- **api_key**: API 密钥
  - OpenAI 格式通常需要密钥
  - ollama 可以设置为 `"empty"`

- **model**: 模型名称
  - vllm: 部署的模型名称
  - ollama: 拉取的模型名称，如 `llama3`, `qwen2` 等

#### 生成配置

- **num_query**: 生成的数据条数
  - 实际生成的数据总数 = `num_query * len(output_token_lengths)`
  - 例如：num_query=10, output_token_lengths=[1000,2000,3000]，则生成 30 条数据

- **output_token_lengths**: 输出 token 长度序列
  - 指定多个长度，脚本会为每个长度生成数据
  - 例如：[1000, 2000, 3000] 表示生成 1k、2k、3k 三个长度的数据

- **max_tokens**: 单次生成的最大 token 数
  - 应该大于等于 output_token_lengths 中的最大值

- **temperature**: 生成温度
  - 范围 0.0-2.0，越高越随机

- **top_p**: top_p 采样参数
  - 范围 0.0-1.0

#### 高级特性

- **system_tokens**: system prompt 的 token 数
  - 第一个序列生成的内容会自动拆分为 system prompt 和 user input
  - 例如：system_tokens=7000, user_tokens=100，则第一个序列生成 7100 tokens
  - 其中前 7000 tokens 作为 system prompt，所有数据共用
  - 后 100 tokens 作为 user input，每次随机生成

- **user_tokens**: user input 的 token 数
  - 每个 query 的 user input 都会随机生成
  - 包含不同的任务类型和要求，增加数据多样性

- **enable_prefix**: 是否启用 prefix 机制
  - `true`: 后续长度的序列会包含前面序列的内容
    - 例如：1k, 2k, 3k，则 2k 的前 1k 是第一个 1k 的内容，3k 的前 2k 是 2k 的内容
  - `false`: 每个长度独立生成

- **enable_tool_use**: 是否启用 tool_use 机制
  - `true`: system prompt 固定（所有 query 共享同一个 system prompt）
    - user input 每次随机生成，后续序列基于前序内容继续生成
  - `false`: 每个 query 都独立生成 system prompt

- **target_input_tokens**: 目标输入 token 数
  - 用于提示词模板，指导模型生成合适长度的工具调用返回数据
  - 通常设置为 system_tokens + user_tokens

## 使用方法

### 基本使用

```bash
python generate_dataset.py
```

使用默认配置文件 `config.json`。

### 指定配置文件

```bash
python generate_dataset.py --config my_config.json
```

## 输出格式

生成的数据集为 JSON 格式，每条数据包含以下字段：

```json
[
  {
    "id": 0,
    "messages": [
      {
        "content": "系统提示词内容，包含工具定义和场景说明...",
        "role": "system"
      },
      {
        "content": "用户的具体问题和要求...",
        "role": "user"
      }
    ],
    "output_tokens_len": 1000,
    "input_tokens_len": 7100
  },
  {
    "id": 1,
    "messages": [
      {
        "content": "系统提示词内容，包含工具定义和场景说明...",
        "role": "system"
      },
      {
        "content": "用户的另一个具体问题和要求...",
        "role": "user"
      }
    ],
    "output_tokens_len": 2000,
    "input_tokens_len": 7100
  }
]
```

### 字段说明

- **id**: 数据序号（从 0 开始）
- **messages**: 消息列表，符合 OpenAI chat format
  - **system**: 系统提示词（所有数据共用或按配置生成）
    - content: 包含工具定义、使用场景等固定内容
    - role: "system"
  - **user**: 用户输入（每次随机生成）
    - content: 具体的任务请求和问题
    - role: "user"
- **output_tokens_len**: 期望的输出 token 长度
- **input_tokens_len**: 实际的输入 token 长度（system + user）

## 工作流程

### System/User 拆分机制（默认启用）

所有生成的数据都会自动拆分为 system 和 user 两部分：

```
每个 Query:
  - 生成 7100 tokens 内容 (system_tokens + user_tokens)
  - 拆分为:
    * System: 7000 tokens (固定内容，所有数据共用)
    * User: 100 tokens (随机生成，每次不同)
```

### 无 prefix、无 tool_use（最简单）

每个 query 都独立生成 system prompt：

```
Query 1:
  - System: [生成的 system prompt 1]
  - User: [随机 user input 1]

Query 2:
  - System: [生成的 system prompt 2]  (与 Query 1 不同)
  - User: [随机 user input 2]
```

### 启用 tool_use（推荐）

system prompt 固定，user input 随机生成：

```
所有 Query:
  - System: [固定的 system prompt]  (所有 query 共享)
  - User: [随机 user input]  (每次不同)
```

### 启用 prefix

后续输出长度基于前面的内容：

```
单个 Query 的多个输出长度:
  - output_tokens_len=1000: [相同的 system + user]
  - output_tokens_len=2000: [system + user] + [新增内容]
  - output_tokens_len=3000: [前面 2k 内容] + [继续新增]
```

### 同时启用 prefix 和 tool_use（默认配置）

组合两种机制，模拟真实场景：

```
所有 Query:
  - System: [固定的工具定义和场景说明]  (7000 tokens, 共享)
  - User: [随机的具体任务]  (100 tokens, 每次不同)

  对于不同的输出长度:
  - 1k 输出: system + user (7100 tokens 输入)
  - 2k 输出: 基于 system + user 继续生成
  - 3k 输出: 继续基于前序内容生成
```

## 自定义工具和提示词

### 修改工具定义

编辑 `tools.json` 文件，添加或修改工具定义：

```json
{
  "tools": [
    {
      "type": "function",
      "function": {
        "name": "your_tool_name",
        "description": "工具描述",
        "parameters": {
          "type": "object",
          "properties": {
            "param1": {
              "type": "string",
              "description": "参数描述"
            }
          },
          "required": ["param1"]
        }
      }
    }
  ]
}
```

### 修改提示词模板

编辑 `prompts/tool_use_prompt.txt` 文件，自定义生成提示词。

模板中的占位符：
- `{target_tokens}`: 目标 token 数
- `{target_chars}`: 目标字符数（近似）
- `{tools}`: 格式化的工具定义

## 示例场景

### 场景 1：vllm + 固定 system prompt（推荐）

模拟真实的工具调用场景，所有数据共用相同的 system prompt：

```json
{
  "api_type": "openai",
  "api_base": "http://localhost:8000/v1",
  "api_key": "empty",
  "model": "Qwen/Qwen2.5-7B-Instruct",
  "num_query": 5,
  "output_token_lengths": [1000, 2000, 5000, 7000],
  "enable_prefix": true,
  "enable_tool_use": true,
  "system_tokens": 7000,
  "user_tokens": 100
}
```

**生成结果**：
- 5 个 query × 4 个长度 = 20 条数据
- 所有数据共用 7000 tokens 的 system prompt
- 每条数据的 user input 随机生成（100 tokens）

### 场景 2：ollama + 独立生成

每个 query 独立生成 system prompt：

```json
{
  "api_type": "ollama",
  "api_base": "http://localhost:11434",
  "api_key": "empty",
  "model": "llama3",
  "num_query": 10,
  "output_token_lengths": [500, 1000, 2000],
  "enable_prefix": false,
  "enable_tool_use": false,
  "system_tokens": 5000,
  "user_tokens": 200
}
```

**生成结果**：
- 10 个 query × 3 个长度 = 30 条数据
- 每个 query 都有独立的 system prompt
- 每条数据的 user input 随机生成（200 tokens）

## 注意事项

1. **Token 计数**: 使用字符数近似估算，可能与实际模型的 token 数有一定偏差（约 ±10%）
2. **System/User 拆分**: system_tokens 和 user_tokens 的总和应该与第一个输出长度相近
3. **API 限流**: 如果生成大量数据，注意 API 的限流策略
4. **内存使用**: 生成大量长文本时注意内存使用
5. **网络稳定性**: 脚本内置了重试机制，但不稳定的网络可能影响生成速度
6. **模型能力**: 生成工具调用数据需要模型具备工具调用能力
7. **User Input 随机性**: user input 是随机生成的，每次运行都会产生不同的数据

## 故障排除

### API 连接失败

检查：
- API 基础 URL 是否正确
- API 服务是否正常运行
- 防火墙设置

### Token 数不准确

- Token 计数使用近似估算，实际偏差约 ±10%
- 如果需要精确计数，可以集成 tiktoken 或其他 tokenizer

### 生成内容不符合预期

- 调整 temperature 参数
- 修改提示词模板
- 检查工具定义是否清晰

## 许可证

MIT License
