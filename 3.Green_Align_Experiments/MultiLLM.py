# -*- coding: utf-8 -*-
from openai import OpenAI
import warnings
warnings.filterwarnings('ignore')
def get_response(prompt, mode='qwen-turbo'):
    if mode == 'qwen-turbo':
        client = OpenAI(
            api_key="xxx",
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        )
    elif mode == 'GLM-3-Turbo':
        client = OpenAI(
            api_key="xxx",
            base_url="https://open.bigmodel.cn/api/paas/v4/",
        )
    elif mode == 'doubao-1-5-lite-32k-250115':
        client = OpenAI(
            api_key="xxx",
            base_url="https://ark.cn-beijing.volces.com/api/v3",
        )
    elif mode in ['gpt-5-mini','gpt-5','gemini-3-flash-preview','moonshot-v1-8k','gpt-3.5-turbo', 'gemini-2.5-flash-lite', 'grok-4-fast', 'claude-3-haiku-20240307']:
        client = OpenAI(
            api_key="xxx",
            base_url="https://www.dmxapi.cn/v1",
        )
    else:
        print("error....")
    messages = [
        {'role': 'user', 'content': prompt}
    ]
    completion = client.chat.completions.create(
        model=mode,
        messages=messages,
        temperature=0,
    )
    response_content = completion.choices[0].message.content
    return response_content