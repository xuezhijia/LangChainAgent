# weather_agent.py - 纯手工实现，无 LangChain/LangGraph 依赖
import os
import json
import requests
import gradio as gr
from typing import List, Dict
from dashscope import Generation

# ========== 配置 ==========
AMAP_API_KEY = "ewkkrej3443o3p45ok645454k323o"
DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY") # 请替换为你的 API Key


# ========== 1. 定义天气工具 ==========
def get_weather(location: str) -> str:
    """根据城市名称查询当前天气信息。"""
    geocode_url = "https://restapi.amap.com/v3/geocode/geo"
    geocode_params = {"address": location, "output": "json", "key": AMAP_API_KEY}

    try:
        resp = requests.get(geocode_url, params=geocode_params).json()
        if resp.get("status") != "1" or not resp.get("geocodes"):
            return f"未找到城市 '{location}' 的地理位置信息。"

        adcode = resp["geocodes"][0]["adcode"]

        weather_url = "https://restapi.amap.com/v3/weather/weatherInfo"
        weather_params = {"city": adcode, "key": AMAP_API_KEY, "extensions": "base"}
        data = requests.get(weather_url, params=weather_params).json()

        if data.get("status") == "1" and data.get("lives"):
            w = data["lives"][0]
            return (
                f"城市：{w['city']}\n"
                f"天气：{w['weather']}\n"
                f"温度：{w['temperature']}℃\n"
                f"风向：{w['winddirection']}\n"
                f"风力：{w['windpower']}级\n"
                f"湿度：{w['humidity']}%"
            )
        return f"查询失败：{data.get('info', '未知错误')}"
    except Exception as e:
        return f"发生错误：{str(e)}"


# ========== 2. 工具注册表 ==========
TOOLS = {
    "get_weather": {
        "function": get_weather,
        "description": "根据城市名称查询当前天气信息",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {
                    "type": "string",
                    "description": "城市名称，例如：北京、上海、广州"
                }
            },
            "required": ["location"]
        }
    }
}

# ========== 3. 构建系统提示词 ==========
SYSTEM_PROMPT = """你是一个智能天气助手，可以查询全国任意城市的实时天气信息。

你可以使用以下工具：
- get_weather: 查询指定城市的天气信息

当用户询问天气时，请使用 get_weather 工具获取数据，然后基于返回结果回答用户。
如果用户的问题与天气无关，直接友好地回答即可。

请用中文回答用户问题。"""


# ========== 4. 简单的 Agent 实现 ==========
class SimpleAgent:
    def __init__(self):
        self.conversation_history = []

    def call_llm(self, messages: List[Dict]) -> str:
        """调用通义千问 API"""
        response = Generation.call(
            model="qwen-plus",
            messages=messages,
            result_format='message',
            api_key=DASHSCOPE_API_KEY
        )

        if response.status_code == 200:
            return response.output.choices[0].message.content
        else:
            return f"API 调用失败: {response.message}"

    def parse_tool_call(self, response: str) -> dict:
        """解析工具调用（简单实现）"""
        # 检查是否包含工具调用标记
        if "get_weather" in response.lower():
            # 尝试提取城市名
            import re
            patterns = [
                r'["\']([^"\']+?)["\']',
                r'城市[：:]\s*([^\s,，]+)',
                r'查询[：:]\s*([^\s,，]+)'
            ]

            for pattern in patterns:
                match = re.search(pattern, response)
                if match:
                    return {
                        "tool": "get_weather",
                        "params": {"location": match.group(1)}
                    }

        return None

    def run(self, user_input: str) -> str:
        """执行一次对话"""
        # 构建消息历史
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages.extend(self.conversation_history)
        messages.append({"role": "user", "content": user_input})

        # 第一次调用 LLM
        response = self.call_llm(messages)

        # 检查是否需要调用工具
        tool_call = self.parse_tool_call(response)

        if tool_call:
            tool_name = tool_call["tool"]
            params = tool_call["params"]

            if tool_name in TOOLS:
                # 执行工具
                tool_result = TOOLS[tool_name]["function"](**params)

                # 将工具结果添加到对话历史
                messages.append({"role": "assistant", "content": response})
                messages.append({"role": "system", "content": f"工具返回结果：{tool_result}"})

                # 第二次调用 LLM，生成最终回答
                final_response = self.call_llm(messages)

                # 保存对话历史
                self.conversation_history.append({"role": "user", "content": user_input})
                self.conversation_history.append({"role": "assistant", "content": final_response})

                return final_response

        # 不需要工具，直接返回
        self.conversation_history.append({"role": "user", "content": user_input})
        self.conversation_history.append({"role": "assistant", "content": response})
        return response

    def reset(self):
        """重置对话历史"""
        self.conversation_history = []


# ========== 5. 创建 Agent 实例 ==========
agent = SimpleAgent()


# ... existing code ...


# ========== 6. Gradio 前端 ==========
def respond(message, history):
    """Gradio 回调函数"""
    if not message.strip():
        error_response = {"role": "assistant", "content": "请输入有效的问题"}
        return history + [error_response]

    try:
        response_text = agent.run(message)
        assistant_msg = {"role": "assistant", "content": response_text}
        return history + [assistant_msg]
    except Exception as e:
        error_msg = {"role": "assistant", "content": f"发生错误：{str(e)}"}
        return history + [error_msg]


def clear_history():
    """清空对话历史"""
    agent.reset()
    return []


with gr.Blocks() as demo:
    gr.Markdown("# 🌤️ 天气查询智能助手")
    gr.Markdown("我可以帮你查询全国任意城市的实时天气信息！试试问「北京今天天气怎么样？」")

    chatbot = gr.Chatbot(
        label="对话",
        height=400
    )

    with gr.Row():
        msg = gr.Textbox(
            placeholder="输入你的问题...",
            show_label=False,
            scale=4
        )
        submit_btn = gr.Button("发送", scale=1)
        clear_btn = gr.Button("清空", scale=1)


    # 事件绑定
    def user_interaction(message, history):
        # 添加用户消息到历史
        user_msg = {"role": "user", "content": message}
        history = history + [user_msg]

        # 获取助手回复
        result = respond(message, history)
        return "", result


    msg.submit(user_interaction, [msg, chatbot], [msg, chatbot])
    submit_btn.click(user_interaction, [msg, chatbot], [msg, chatbot])
    clear_btn.click(clear_history, None, chatbot)

    gr.Examples(
        examples=["北京天气怎么样？", "上海今天天气如何？", "广州的天气"],
        inputs=msg
    )

if __name__ == "__main__":
    demo.launch(share=True, theme=gr.themes.Soft())

