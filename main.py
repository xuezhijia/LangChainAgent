# weather_agent.py
import os
import json
import requests
import gradio as gr
from langchain_core.tools import tool
from langchain_community.chat_models import ChatTongyi
from langgraph.prebuilt import create_react_agent
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

# ========== 配置 ==========
AMAP_API_KEY = "ewkkrej3443o3p45ok645454k323o"


# ========== 1. 定义天气工具 ==========
@tool
def get_weather(location: str) -> str:
    """根据城市名称查询当前天气信息。"""
    # 高德地理编码：城市 -> adcode
    geocode_url = "https://restapi.amap.com/v3/geocode/geo"
    geocode_params = {"address": location, "output": "json", "key": AMAP_API_KEY}

    try:
        resp = requests.get(geocode_url, params=geocode_params).json()
        if resp.get("status") != "1" or not resp.get("geocodes"):
            return f"未找到城市 '{location}' 的地理位置信息。"

        adcode = resp["geocodes"][0]["adcode"]

        # 查询天气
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


# ========== 2. 构建 Agent ==========
model = ChatTongyi(model="qwen-plus", temperature=0)
tools = [get_weather]
agent = create_react_agent(model, tools)

# ========== 3. 添加长期记忆 ==========
store = {}


def get_session_history(session_id: str):
    if session_id not in store:
        store[session_id] = ChatMessageHistory()
    return store[session_id]


agent_with_memory = RunnableWithMessageHistory(
    agent,
    get_session_history,
    input_messages_key="messages",
    history_messages_key="history",
)


# ========== 4. Gradio 前端 ==========
def respond(message, history):
    response = agent_with_memory.invoke(
        {"messages": [("user", message)]},
        config={"configurable": {"session_id": "user_001"}}
    )
    return response["messages"][-1].content


demo = gr.ChatInterface(
    fn=respond,
    title="🌤️ 天气查询智能助手",
    description="我可以帮你查询全国任意城市的实时天气信息！试试问「北京今天天气怎么样？」",
)

if __name__ == "__main__":
    demo.launch(share=True)