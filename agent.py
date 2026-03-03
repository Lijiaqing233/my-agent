# ReAct (Reasoning and Acting)： 一种将“思考”和“行动”紧密结合的范式，让智能体边想边做，动态调整。
# Plan-and-Solve： 一种“三思而后行”的范式，智能体首先生成一个完整的行动计划，然后严格执行。
# Reflection： 一种赋予智能体“反思”能力的范式，通过自我批判和修正来优化结果。

import os
from openai import OpenAI
from dotenv import load_dotenv
from typing import List, Dict

# load .env file config param
load_dotenv()

class MyAgentsLLM:
    """
    我的定制的LLM客户端
    它用于调用任何兼容openai接口的服务， 并且默认使用流式响应
    """
    def __init__(self, model: str = None, apiKey: str = None, baseUrl: str = None, timeout: int = None):
        """
        初始化客户端。优先使用传入参数，如果未提供，则从环境变量加载。
        """
        self.model: str = model or os.getenv("LLM_MODEL_ID")
        if self.model is None:
            raise ValueError("model null")

        apiKey = apiKey or os.getenv("LLM_API_KEY")
        if not apiKey:
            raise ValueError(".env null apikey")

        baseUrl = baseUrl or os.getenv("LLM_BASE_URL")
        if not baseUrl:
            raise ValueError(".env null baseurl")

        timeout = timeout or os.getenv("TIMEOUT")
        if not timeout:
            print(".env null timeout")

        if not all([self.model, apiKey, baseUrl]):
            raise ValueError("模型ID， API密钥和服务地址必须被提供在.env文件中定义")

        self.client = OpenAI(api_key=apiKey, base_url=baseUrl, timeout=timeout)

    def think(self, messages: List[Dict[str, str]], temperature: float = 0) -> str:
        """
        调用大语言模型进行思考， 并返回其响应
        """
        print(f"🧠正在调用{self.model} 模型...")
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                stream=True,
            )

            # 处理流式响应
            print("✔大语言模型响应成功：")
            collected_content = []
            for chunk in response:
                content = chunk.choices[0].delta.content or ""
                print(content, end="", flush=True)
                collected_content.append(content)
            print() # 在流式输出结束后换行
            return "".join(collected_content)

        except Exception as e:
            print(f"❌调用LLM API时发生错误：{e}")
            return None

# --- 客户端使用示例 ---
if __name__ == "__main__":
    try:
        llmClient = MyAgentsLLM()

        exampleMessages = [
            {"role": "system", "content": "You are a helpful assistant that writes Python code."},
            {"role": "user", "content": "写一个快速排序算法"}
        ]

        print("--- 调用LLM ---")
        responseText = llmClient.think(exampleMessages)
        if responseText:
            print("\n\n--- 完整模型响应 ---")
            print(responseText)

    except Exception as e:
        print(e)


