import os
import json
import requests
from openai import OpenAI

# ########## 工具的定义和使用 ##########

AMAP_API_KEY = "ewkkrej3443o3p45ok645454k323o"

os.environ['OPENAI_BASE_URL'] = 'https://dashscope.aliyuncs.com/compatible-mode/v1'
os.environ['OPENAI_API_KEY'] = os.getenv("DASHSCOPE_API_KEY")

client = OpenAI()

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

# 大模型调用参数，这里指定工具（方法及参数）
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "根据指定的坐标提供当地摄氏度",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "城市名称，例如：北京、上海、广州"
                    }
                },
                "required": ["location"],
                "additionalProperties": False
            },
            "strict": True
        }
    }
]

# 对话历史记忆保存容器
message_history = []

# 调用大模型，注意这里用的千问，deepseek不支持工具（学习的时候）
def get_completion(message):
    # 加入对话历史
    message_history.append(message)
    response = client.chat.completions.create(
        model='qwen-plus',
        messages = message_history,
        tools= tools
    )

    response_dict = dict(response.choices[0].message)
    # 回答也保存对话历史
    message_history.append(response_dict)
    return response_dict

# 测试一下（运行看是否成功）
if __name__ == "__main__":
    message = get_completion({"role": "user", "content": "今天杭州温度如何"})
    print(message) # LLM返回工具调用信息

    func_call_id = message['tool_calls'][0].id
    func_kwargs = json.loads(message['tool_calls'][0].function.arguments)

    func_result = get_weather(**func_kwargs)  # 调用函数

    message = get_completion({"role": "tool", "tool_call_id": func_call_id, "content": str(func_result)})
    print(message) # LLM返回工具调用信息

    print(f'得到的结果是', message['content'])