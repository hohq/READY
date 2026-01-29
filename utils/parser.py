import re
import ast
import json  # 新增


def parse_thought(response: str) -> str:
    """
    从LLM的完整响应中解析出思想部分。
    期望的格式是 ```thought ... ```

    Args:
        response (str): LLM返回的完整文本。

    Returns:
        str: 提取出的思想文本，如果未找到则返回错误信息。
    """
    # 使用正则表达式非贪婪地匹配thought块内的所有内容
    # re.DOTALL 标志让 . 可以匹配换行符
    match = re.search(r"```thought(.*?)```", response, re.DOTALL)
    if match:
        # group(1) 获取第一个捕获组的内容，并用strip()去除首尾空白
        return match.group(1).strip()
    else:
        return "Parsing failed: No thought block found in the response."


def parse_code(response: str) -> str:
    """
    从LLM的完整响应中解析出代码部分。
    期望的格式是 ```code ... ```

    Args:
        response (str): LLM返回的完整文本。

    Returns:
        str: 提取出的代码文本，如果未找到则返回错误信息。
    """
    # 同样地，匹配code块
    match = re.search(r"```code(.*?)```", response, re.DOTALL)
    if not match:
        match= re.search(r"```python(.*?)```", response, re.DOTALL)
    if match:
        # 提取并清理
        return match.group(1).strip()
    else:
        return "Parsing failed: No code block found in the response."


def parse_hyperparameters(response: str) -> dict:
    match = re.search(r"HyperParameters\s*=\s*({.*?})", response, re.DOTALL)
    if match:
        dict_str = match.group(1)
        try:
            # 推荐用 ast.literal_eval 更安全
            hyperparams = ast.literal_eval(dict_str)
            return hyperparams
        except Exception as e:
            print("Failed to parse HyperParameters:", e)
            return {}
    else:
        print("No HyperParameters found in response.")
        return {}


def parse_knowledge_transfer(response: str, n_direction: int):
    """
    从 LLM 响应中提取知识迁移 JSON 数组。
    ```

    返回: list[dict]，长度不超过 n_direction
    """
    text = response.strip()

    # 1. 先尝试从 ```json ... ``` 代码块中提取
    match = re.search(r"```json(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if match:
        json_str = match.group(1).strip()
    else:
        print("[parse_knowledge_transfer] 未找到类似 JSON 数组的片段")
        return []

    # 3. 尝试解析 JSON
    try:
        data = json.loads(json_str)
    except Exception as e:
        print("[parse_knowledge_transfer] JSON 解析失败:", e)
        print("原始片段：", json_str[:500], "...")
        return []

    # 4. 规范化为 list[dict]
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list):
        print("[parse_knowledge_transfer] 解析结果不是列表:", type(data))
        return []

    # 5. 截断到 n_direction 条
    if n_direction is not None and n_direction > 0 and len(data) > n_direction:
        data = data[:n_direction]

    return data
