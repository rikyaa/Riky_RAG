""""此代码写的是最基础的RAG
没有使用专业的商用 / 开源向量数据库（如 Milvus、Pinecone、Chroma、Weaviate 等），
而是通过FAISS（Facebook AI Similarity Search）这个向量检索库结合本地文件实现了轻量级的向量存储与检索
"""
import time
import numpy as np
from openai import OpenAI
from sentence_transformers import SentenceTransformer
import os
import faiss
# print(f"FAISS版本：{faiss.__version__}")
# print(f"可用GPU数量：{faiss.get_num_gpus() if hasattr(faiss, 'get_num_gpus') else 'GPU不可用'}")
"""
先检索相关知识，再让模型基于检索结果生成回答（即RAG（检索增强生成））
"""

"""数据集"""
documents = [
    "界面新闻是中国具有影响力的原创财经新媒体，由上海报业集团出品，2014年9月创立。界面新闻客户端曾被中央网信办评为 App影响力十佳。2017—2022年位居艾瑞商业资讯类移动App指数第一名",
    "企业价值观：真实准确、客观公正、有担当 ，Slogan：界面新闻，只服务于独立思考的人群",
    "创始人： 何力，毕业于首都师范大学，2014年参与创立界面新闻并担任CEO，界面新闻是中国具有影响力的原创财经新媒体，由上海报业集团出品"
]
"""加载向量模型(embedding 模型:m3e免费的向量模型)"""
# 加载 M3E 模型（先检查本地是否存在）
local_model_path = '../local_m3e_model'
if os.path.exists(local_model_path):
    print(f"从本地加载模型: {local_model_path}")
    model = SentenceTransformer(local_model_path)
else:
    print(f"本地模型不存在，从网络加载: moka-ai/m3e-base")
    model = SentenceTransformer('moka-ai/m3e-base')
    # 保存到本地，以便下次使用
    print(f"保存模型到本地: {local_model_path}")
    model.save(local_model_path)
print("模型加载成功")


"""④将文档转换为向量"""
def get_embeddings(texts):
    embeddings = model.encode(texts, normalize_embeddings=True)
    return np.array(embeddings)
"""faiss.IndexFlatL2(dim)定义了检索时要计算的查询向量和索引向量距离” 的规则"""
# 索引文件路径
index_file_path = "m3e_faiss_index.bin"
gpu_id = 0
# 创建GPU资源配置对象
res = faiss.StandardGpuResources()  # 管理GPU的内存和计算资源
# 判断是否已存在索引文件
if os.path.exists(index_file_path):
    print(f"从本地加载索引: {index_file_path}")
    index = faiss.read_index(index_file_path)
    # gpu_index = faiss.index_cpu_to_gpu(res, gpu_id, index)
else:
    print("本地索引不存在，创建新索引")
    # 文档向量化
    doc_embeddings = get_embeddings(documents)
    # 初始化 FAISS 索引
    dimension = doc_embeddings.shape[1]  # 768 for m3e-base
    index = faiss.IndexFlatL2(dimension)
    # gpu_index = faiss.index_cpu_to_gpu(res, gpu_id, index)
    # gpu_index.add(doc_embeddings)
    index.add(doc_embeddings)

    # 将内存中的向量索引持久化到本地文件，FAISS 中实现索引复用的关键操作。
    faiss.write_index(index, index_file_path)
    print(f"索引创建并保存成功: {index_file_path}\n")

"""从向量数据库中获取相关文档context"""
def retrieve_docs(query, gpu_index, k=3):
    query_embedding = get_embeddings([query])
    distances, indices = gpu_index.search(query_embedding, k)
    return [documents[i] for i in indices[0]]
"""调用大模型"""
client = OpenAI(
    api_key="8f8606535456466aab58e213eae22d24.S6wZulft8yg52p3D",
    base_url="https://open.bigmodel.cn/api/paas/v4/"
)
"""根据prompt生成答案"""
def generate_answer(query):
    prompt = f"Question: {query}\nAnswer:"
    response = client.chat.completions.create(
        model="glm-4.6",
        messages=[
            {"role": "system", "content": "You are a helpful assistant. 严格回答问题，不知道就回答不知道"},
            {"role": "user", "content": prompt}
        ],
        top_p=0.7,
        temperature=0.9
    )
    return response.choices[0].message.content
query="何力是谁？"
#检索向量数据库中与用户提问相关的文本
begin_time = time.time()
context=retrieve_docs(query, index)
end_time=time.time()
"""prompt=context+query"""
prompt=f"context:{context} query:{query}  Answer:"
answer=generate_answer(prompt)
print(answer)
print(f"索引开始耗费时间：{end_time-begin_time}")