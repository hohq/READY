import openai
import time
import os
import json
import pandas as pd  # [新增] 引入 pandas
from datetime import datetime
from loguru import logger
from utils.log_utils import remote_log_info, remote_log_debug, remote_log_error, remote_record_usage # 增加导入
# from log_utils import remote_log_info, remote_log_debug, remote_log_error, remote_record_usage
import ray # 增加导入
import random
import traceback   # <<< 新增这一行
import concurrent.futures # 增加导入

random.seed(124825)
# [新增] 全局记录列表，用于存储每次调用的详细信息
LLM_USAGE_HISTORY = []
API_KEY_USER="PLEASE ENTER YOUR API KEY"
# [修改] 模型价格表 (CNY per 1M tokens)
MODEL_PRICING = {
    "deepseek-chat": {"input": 1.0, "output": 2.0, "cache": 0.1}, 
    "deepseek-reasoner": {"input": 4.0, "output": 16.0, "cache": 1.0}, 
    "gpt-4o": {"input": 18.0, "output": 72.0}, 
    "default": {"input": 1.0, "output": 2.0, "cache": 0.0}
}

def estimate_cost(model, prompt_tokens, completion_tokens, cache_hit_tokens=0):
    """计算预估成本 (CNY)"""
    if "qwen" in model.lower():
        total_len = prompt_tokens + completion_tokens
        if total_len <= 32 * 1024:
            input_price = 3.2
            output_price = 12.8
        elif total_len <= 128 * 1024:
            input_price = 6.4
            output_price = 25.6
        else:
            input_price = 9.6
            output_price = 38.4
            
        input_miss_tokens = max(0, prompt_tokens - cache_hit_tokens)
        input_cost = input_miss_tokens * input_price / 1_000_000
        output_cost = completion_tokens * output_price / 1_000_000
        return input_cost + output_cost

    pricing = MODEL_PRICING.get(model, MODEL_PRICING["default"])
    
    input_miss_tokens = max(0, prompt_tokens - cache_hit_tokens)
    input_cost = input_miss_tokens * pricing["input"] / 1_000_000
    cache_cost = cache_hit_tokens * pricing.get("cache", 0) / 1_000_000
    output_cost = completion_tokens * pricing["output"] / 1_000_000
    
    return input_cost + cache_cost + output_cost

def get_llm_client_config(config):
    llm= config["llm"]
    if llm=="deepseek-chat":
        API_KEY=API_KEY_USER
        BASE_URL="https://api.deepseek.com/v1"
        client = openai.OpenAI(api_key=API_KEY, base_url=BASE_URL, timeout=600.0)
        llm_config={
                "API_KEY": API_KEY,
                "BASE_URL": BASE_URL,
                "model": "deepseek-chat",
                "client": client
        }
    elif llm=="deepseek-reasoner":
        API_KEY=API_KEY_USER
        BASE_URL="https://api.deepseek.com/v1"
        client = openai.Client(api_key=API_KEY, base_url=BASE_URL, timeout=600.0)
        llm_config={
                "API_KEY": API_KEY,
                "BASE_URL": BASE_URL,
                "model": "deepseek-reasoner",
                "client": client
        }
    elif llm=="gpt-5":
        API_KEY=API_KEY_USER
        client = openai.OpenAI(api_key=API_KEY,timeout=600.0)
        llm_config={
                "API_KEY": API_KEY,
                "model": "gpt-5",
                "client": client
        }
    elif llm=="qwen":
        API_KEY=API_KEY_USER
        BASE_URL="https://dashscope.aliyuncs.com/compatible-mode/v1"
        client = openai.OpenAI(api_key=API_KEY, base_url=BASE_URL, timeout=600.0)
        llm_config={
                "API_KEY": API_KEY,
                "BASE_URL": BASE_URL,
                "model": "qwen3-max",
                "client": client
        }
    elif llm=="gemini":
        API_KEY=API_KEY_USER
        BASE_URL="https://generativelanguage.googleapis.com/v1beta/openai/"
        client = openai.OpenAI(api_key=API_KEY, base_url=BASE_URL, timeout=600.0)
        llm_config={
                "API_KEY": API_KEY,
                "BASE_URL": BASE_URL,
                "model": "gemini-2.5-pro",
                "client": client
        }
    elif llm=="gemini-flash":
        API_KEY=API_KEY_USER
        BASE_URL="https://generativelanguage.googleapis.com/v1beta/openai/"
        client = openai.OpenAI(api_key=API_KEY, base_url=BASE_URL, timeout=600.0)
        llm_config={
                "API_KEY": API_KEY,
                "BASE_URL": BASE_URL,
                "model": "gemini-3-flash-preview",
                "client": client
        }
    else:
        raise ValueError(f"Unsupported LLM specified: {llm}")
    logger.info(f"LLM client configured for model: {llm_config['model']}")
    return llm_config

def call_gemini_client(
    client,
    messages,
    model,
    temperature=1.0,
    max_tokens=8192,
    n=5,
    log_actor=None,
    log_context=None
):
    start_time = time.time()
    
    for attempt in range(n):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=True,
                # stream_options={"include_usage": True}
            )
            
            content_buf = []
            reasoning_buf = []
            usage_info = None
            print(response)
            for chunk in response:
                # if hasattr(chunk, 'usage') and chunk.usage:
                #     usage_info = chunk.usage
                #     continue

                # if not chunk.choices:
                #     continue
                # print(1)
                # print(chunk)
                delta = chunk.choices[0].delta
                # print(delta)
                # Gemini 的普通内容
                piece = getattr(delta, "content", None)
                if piece:
                    content_buf.append(piece)
                
                # Gemini 的思考内容 (如果存在)
                r_piece = getattr(delta, "reasoning_content", None)
                if r_piece:
                    reasoning_buf.append(r_piece)

            text = "".join(content_buf)
            reasoning_text = "".join(reasoning_buf)
            
            # 解决 Response=0 的核心：如果 content 为空，则取 reasoning 字段
            final_text = text if text.strip() else reasoning_text
            
            end_time = time.time()
            duration = end_time - start_time

            if usage_info:
                p_tokens = usage_info.prompt_tokens
                c_tokens = usage_info.completion_tokens
                t_tokens = usage_info.total_tokens
                cache_tokens = getattr(usage_info, 'prompt_cache_hit_tokens', 0)
                
                cost = estimate_cost(model, p_tokens, c_tokens, cache_tokens)
                
                record = {
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "context": log_context if log_context else "unknown",
                    "model": model,
                    "prompt_tokens": p_tokens,
                    "completion_tokens": c_tokens,
                    "cache_hit_tokens": cache_tokens,
                    "total_tokens": t_tokens,
                    "cost_cny": round(cost, 6),
                    "latency_seconds": round(duration, 4),
                    "prompt_len_msg": len(messages),
                    "response_len_char": len(final_text)
                }
                LLM_USAGE_HISTORY.append(record)

                context_str = f"[{log_context}]" if log_context else "[Gemini]"
                log_msg = (f"{context_str} Time={duration:.2f}s. Len: Prompt={len(messages)}, Response={len(final_text)}. "
                           f"Token Usage: In={p_tokens} (Cache={cache_tokens}), "
                           f"Out={c_tokens}, Total={t_tokens}. Cost=¥{cost:.6f}")
                
                if log_actor:
                    remote_log_info(log_actor, log_msg)
                else:
                    logger.info(log_msg)
            print("final_text", final_text)
            print("reasoning_text", reasoning_text)
            return final_text

        except Exception as e:
            err_type = type(e).__name__
            if attempt < n - 1:
                time.sleep(random.uniform(1, 5))
                continue
            
            logger.error(f"Gemini Call Failed: {err_type}: {e}")
            raise

def call_client(
    client,
    messages,
    model,
    temperature=1.0,
    max_tokens=8192,
    n=5,
    log_actor=None,
    log_context=None
):
    start_time = time.time() # 开始计时
    
    for attempt in range(n):
        try:
            if model=="gemini-3-flash-preview":
                stream_options_= None
                stream_= True
                max_tokens=1000000
                reasoning_effort= "low"
            else:
                stream_options_={"include_usage": True}
                stream_= True
                
            if stream_ is False:
                if reasoning_effort :
                    response = client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    stream=stream_,
                    stream_options=stream_options_,
                    reasoning_effort=reasoning_effort,
                    )
                else:     
                    response = client.chat.completions.create(
                        model=model,
                        messages=messages,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        stream=stream_,
                        stream_options=stream_options_,
                        
                    )
                choice = response.choices[0]
                text = choice.message.content
                finish_reason = getattr(choice, 'finish_reason', 'unknown') # 获取停止原因
                usage_info = getattr(response, 'usage', None)
                
                # 增加详细日志排查
                remote_log_debug(log_actor, f"[{log_context}] API Finish Reason: {finish_reason}, Text Len: {len(text)}")
                
                reasoning_text = ""
                end_time = time.time()
                duration = end_time - start_time
            
            else:
                response = client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    stream=stream_,
                    stream_options=stream_options_
                )

                content_buf = []
                reasoning_buf = []
                usage_info = None

                for chunk in response:
                    if hasattr(chunk, 'usage') and chunk.usage:
                        usage_info = chunk.usage
                        continue

                    if not chunk.choices:
                        continue

                    delta = chunk.choices[0].delta
                    piece = getattr(delta, "content", None)
                    if piece:
                        content_buf.append(piece)

                    r_piece = getattr(delta, "reasoning_content", None)
                    if r_piece:
                        reasoning_buf.append(r_piece)

                text = "".join(content_buf)
                reasoning_text = "".join(reasoning_buf)

                end_time = time.time()
                duration = end_time - start_time

            if usage_info:
                len_prompt=len(messages)
                len_response=len(text)

                p_tokens = usage_info.prompt_tokens
                c_tokens = usage_info.completion_tokens
                t_tokens = usage_info.total_tokens
                cache_tokens = getattr(usage_info, 'prompt_cache_hit_tokens', 0)

                cost = estimate_cost(model, p_tokens, c_tokens, cache_tokens)

                # [新增] 记录到全局列表
                record = {
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "context": log_context if log_context else "unknown",
                    "model": model,
                    "prompt_tokens": p_tokens,
                    "completion_tokens": c_tokens,
                    "cache_hit_tokens": cache_tokens,
                    "total_tokens": t_tokens,
                    "cost_cny": round(cost, 6),
                    "latency_seconds": round(duration, 4),
                    "prompt_len_msg": len_prompt,
                    "response_len_char": len_response
                }
                LLM_USAGE_HISTORY.append(record)

                usage_record = {
                    "timestamp": datetime.now().isoformat(),
                    "model": model,
                    "context": log_context,
                    "prompt_tokens": p_tokens,
                    "completion_tokens": c_tokens,
                    "total_tokens": t_tokens,
                    "cost_cny": cost
                }
                if log_actor:
                    remote_record_usage(log_actor, usage_record)
                else:
                    LLM_USAGE_HISTORY.append(usage_record)

                context_str = f"[{log_context}]" if log_context else "[LLM]"
                log_msg = (f"{context_str} Time={duration:.2f}s. Len: Prompt={len_prompt}, Response={len_response}. "
                           f"Token Usage: In={p_tokens} (Cache={cache_tokens}), "
                           f"Out={c_tokens}, Total={t_tokens}. Cost=¥{cost:.6f}")

                if log_actor:
                    remote_log_info(log_actor, log_msg)
                    if reasoning_text:
                        remote_log_debug(log_actor, f"{context_str} Reasoning len: {len(reasoning_text)} chars")
                else:
                    logger.info(log_msg)

            return text

        except Exception as e:
            # 记录异常类型 + 简要描述
            err_type = type(e).__name__
            warning_msg = (
                f"LLM Call Error (Attempt {attempt+1}/{n}) "
                f"context={log_context}: {err_type}: {e}"
            )
            if log_actor:
                remote_log_info(log_actor, warning_msg)
            else:
                logger.warning(warning_msg)

            # 如果还有重试机会：随机 sleep 然后继续
            if attempt < n - 1:
                sleep_time = random.uniform(0, 30)
                if log_actor:
                    remote_log_info(
                        log_actor,
                        f"Waiting {sleep_time:.2f}s before retry..."
                    )
                else:
                    logger.info(f"Waiting {sleep_time:.2f}s before retry...")
                time.sleep(sleep_time)
                continue

            # === 最后一次也失败：打完整 traceback，方便你看“具体的报错” ===
            tb = traceback.format_exc()
            err_msg = (
                f"LLM Call Failed after {n} attempts ({log_context}): "
                f"{err_type}: {e}\n"
                f"Traceback:\n{tb}"
            )
            if log_actor:
                remote_log_error(log_actor, err_msg)
            else:
                logger.error(err_msg)
            raise  # 让异常冒到 Ray 那一层，Ray 会把完整错误栈打印出来

# [新增] 保存统计数据到 JSON 的函数
def save_llm_stats(output_dir, log_actor=None): # 增加 log_actor 参数
    """
    将 LLM 使用记录保存为 JSON 文件
    """
    history = LLM_USAGE_HISTORY
    if log_actor:
        try:
            # 从 Actor 获取所有 Worker 汇总的数据
            history = ray.get(log_actor.get_usage_history.remote())
        except Exception as e:
            print(f"Failed to fetch history from LogActor: {e}")

    if not history:
        print("No LLM usage history to save.")
        return

    try:
        os.makedirs(output_dir, exist_ok=True)
        
        # 1. 转换为 DataFrame
        df = pd.DataFrame(history)
        
        # 2. 保存详细记录
        records_path = os.path.join(output_dir, "llm_usage_records.json")
        df.to_json(records_path, orient="records", indent=4, force_ascii=False)
        
        # 3. 计算并保存汇总信息
        summary = {
            "total_calls": len(df),
            "total_cost_cny": round(df["cost_cny"].sum(), 4),
            "total_input_tokens": int(df["prompt_tokens"].sum()),
            "total_output_tokens": int(df["completion_tokens"].sum()),
            "total_cache_tokens": int(df["cache_hit_tokens"].sum()),
            "avg_latency_seconds": round(df["latency_seconds"].mean(), 4),
            "total_latency_seconds": round(df["latency_seconds"].sum(), 4),
            "models_used": df["model"].unique().tolist()
        }
        
        summary_path = os.path.join(output_dir, "llm_usage_summary.json")
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=4, ensure_ascii=False)
            
        logger.info(f"LLM usage stats saved to {output_dir}")
        return summary

    except Exception as e:
        logger.error(f"Failed to save LLM stats: {e}")

def call_client_stream(
    client,
    messages,
    model="deepseek-reasoner",
    temperature=0.6,
    max_tokens=2048,
):
    """
    使用流式传输调用 API，并返回完整的响应字符串。
    """
    response_stream = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        stream=True,  # 关键：开启流式传输
        stream_options={""}
    )

    content_buf, reasoning_buf = [], []
    for chunk in response_stream:
        delta = chunk.choices[0].delta
        # 兼容不同字段
        piece = getattr(delta, "content", None)
        r_piece = getattr(delta, "reasoning_content", None) or getattr(delta, "reasoning", None)

        if piece:
            content_buf.append(piece)
            # if print_stream:
                # print(piece, end="", flush=True)
        if r_piece:
            reasoning_buf.append(r_piece)
            # if print_stream:
            #     print(r_piece, end="", flush=True)
    text =  "".join(content_buf)

    # print(response) # 换行
    return text


def get_client_input(user_prompt, system_prompt=None):
    # if system_prompt is None:
    # sys_prompt =
    if not system_prompt:
        messages = [
            # {
            #     "role": "system",
            #     "content": sys_prompt,
            # },
            {
                "role": "user",
                "content": user_prompt,
            },
        ]
    else:
        messages = [
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": user_prompt,
            },
        ]
    return messages


def test_client(llm):
    # Explicitly set the base_url to connect to the DeepSeek API
    
    if llm=="deepseek-chat":
        llm_config={
                "API_KEY": API_KEY_USER,
                "BASE_URL": "https://api.deepseek.com/v1",
                "model": "deepseek-chat"
        }
        API_KEY= llm_config['API_KEY'] 
        BASE_URL= llm_config['BASE_URL']
        model=llm_config['model']
        client = openai.OpenAI(api_key=API_KEY, base_url=BASE_URL, timeout=60.0)
    elif llm=="deepseek-reasoner":
        llm_config={
                "API_KEY": API_KEY_USER,
                "BASE_URL":"https://api.deepseek.com/v1",
                "model": "deepseek-reasoner"
        }
        API_KEY= llm_config['API_KEY'] 
        BASE_URL= llm_config['BASE_URL']
        model=llm_config['model']
        client = openai.OpenAI(api_key=API_KEY, base_url=BASE_URL, timeout=60.0)
    elif llm=="gpt-5":
        llm_config={
                "API_KEY": API_KEY_USER,
                "BASE_URL": "https://api.openai.com/v1",
                "model": "gpt-5"
        }
        API_KEY= llm_config['API_KEY'] 
        BASE_URL= llm_config['BASE_URL']
        model=llm_config['model']
        client = openai.OpenAI(api_key=API_KEY,timeout=60.0)
    elif llm=="qwen":
        llm_config={
                "API_KEY": API_KEY_USER,
                "BASE_URL": "https://dashscope.aliyuncs.com/compatible-mode/v1",
                "model": "qwen3-max"
        }
        API_KEY= llm_config['API_KEY'] 
        BASE_URL= llm_config['BASE_URL']
        model=llm_config['model']
        client = openai.OpenAI(api_key=API_KEY, base_url=BASE_URL, timeout=60.0)
    elif llm=="gemini":
        llm_config={
                "API_KEY": API_KEY_USER,
                "BASE_URL": "https://generativelanguage.googleapis.com/v1beta/openai/",
                "model": "gemini-2.5-pro"
        }
        API_KEY= llm_config['API_KEY'] 
        BASE_URL= llm_config['BASE_URL']
        model=llm_config['model']
        client = openai.OpenAI(api_key=API_KEY, base_url=BASE_URL, timeout=60.0)
    elif llm=="gemini-flash":
        llm_config={
                "API_KEY": API_KEY_USER,
                "BASE_URL": "https://generativelanguage.googleapis.com/v1beta/openai/",
                "model": "gemini-3-flash-preview"
        }
        API_KEY= llm_config['API_KEY'] 
        BASE_URL= llm_config['BASE_URL']
        model=llm_config['model']
        client = openai.OpenAI(api_key=API_KEY, base_url=BASE_URL, timeout=60.0)
    elif llm=="gpt":
        llm_config={
                "API_KEY":API_KEY_USER,
                "BASE_URL": "https://api.openai.com/v1",
                "model": "gpt-4o"
        }
        API_KEY= llm_config['API_KEY']
        BASE_URL= llm_config['BASE_URL']
        model=llm_config['model']
        client = openai.OpenAI(api_key=API_KEY, base_url=BASE_URL, timeout=60.0)
    else:
        raise ValueError(f"Unsupported LLM specified: {llm}")
    
    # start_time= time.time()
    messages = get_client_input(
        "给我讲一个关于程序员和一只神奇的橡皮鸭的故事"
    )
    try:
        # if llm=="gemini-flash":
            # response = call_gemini_client(client, messages,model)
        # else:
            
        response = call_client(client, messages,model)
            # response = call_client(client, messages,model)
        print(response)
    except openai.APIConnectionError as e:
        print("Failed to connect to the API.")
        print(f"Please check your network connection and ensure the host is reachable.")
    except Exception as e:
        print(f"An error occurred: {e}")



# def test_stream_client(API_KEY, BASE_URL):
#     """测试流式传输的客户端"""
    
#     client = openai.Client(api_key=API_KEY, base_url=BASE_URL, timeout=60.0)
#     messages = get_client_input(
#         "给我讲一个关于程序员和一只神奇的橡皮鸭的故事，故事要长一点。"
#     )
#     try:
#         print("--- Streaming Response Start ---")
#         full_response = call_client_stream(client, messages)
#         print("\n--- Streaming Response End ---")
#         print("\n--- Full Assembled Response ---")
#         print(full_response)
#     except Exception as e:
#         print(f"An error occurred during streaming: {e}")


# def test_concurrency(llm, num_requests=10):
#     """
#     测试并发请求
#     """
#     print(f"\n开始并发测试: {llm}, 并发数: {num_requests}")
    
#     # 获取配置（为了拿到 client, model 等）
#     config = {"llm": llm}
#     llm_conf = get_llm_client_config(config)
#     client = llm_conf["client"]
#     model = llm_conf["model"]
    
#     messages = get_client_input("请用一句话描述什么是人工智能。")
    
#     start_time = time.time()
#     results = []
    
#     with concurrent.futures.ThreadPoolExecutor(max_workers=num_requests) as executor:
#         # 提交所有任务
#         futures = [
#             executor.submit(call_client, client, messages, model, log_context=f"Thread-{i}") 
#             for i in range(num_requests)
#         ]
        
#         # 等待结果完成
#         for future in concurrent.futures.as_completed(futures):
#             try:
#                 res = future.result()
#                 results.append(True)
#             except Exception as e:
#                 print(f"请求失败: {e}")
#                 results.append(False)
                
#     end_time = time.time()
#     success_count = sum(results)
#     print(f"\n{'='*20}")
#     print(f"并发测试完成!")
#     print(f"总耗时: {end_time - start_time:.2f}s")
#     print(f"成功率: {success_count}/{num_requests}")
#     print(f"平均每请求耗时: {(end_time - start_time)/num_requests:.2f}s")
#     print(f"{'='*20}\n")

# if __name__ == "__main__":
#     print("Testing original function:")
#     print("\n" + "="*20 + "\n")
    
#     for llm in ["gemini-flash"]:
#         print(f"Testing LLM: {llm}")
#         start_time = time.time() # 放在函数调用前
#         test_client(llm)
#         end_time = time.time()
#         print(f"{llm} Total wall time taken: {end_time - start_time:.4f} seconds")
    
    # 启用并发测试，可以逐渐增加 num_requests 的值（如 5, 10, 20...）来寻找报错点
    # test_concurrency("gemini-flash", num_requests=75)