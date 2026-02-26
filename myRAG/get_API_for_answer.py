"""
此代码直接通过对话接口（Chat Completions）调用智谱 GLM-4.6 模型生成文本回答
而非使用嵌入接口（Embeddings） 生成向量
"""

from openai import OpenAI
"""通过 OpenAI Python 客户端库对接智谱 AI（智谱清言）的开放平台接口的配置"""
client = OpenAI(
    api_key="8f8606535456466aab58e213eae22d24.S6wZulft8yg52p3D",
    base_url="https://open.bigmodel.cn/api/paas/v4/"
)
def generate_answer(query):
    #Answer:后面可以加入你需要的回答规则
    prompt = f"Question: {query}\nAnswer:只需要生成2句话"
    # 调用聊天接口（以 GLM-4.6 为例）
    response = client.chat.completions.create(
        model="glm-4.6",
        messages=[
            {"role": "system", "content": "You are a helpful assistant. 严格回答问题，不知道就回答不知道"},
            {"role": "user", "content": prompt}
        ],
        temperature=0.9,
        top_p=0.7,
    )
    return response.choices[0].message.content

query = "字节跳动的老板是谁？"
answer = generate_answer(query)
print(answer)
