
"""此代码理解embbeding的原理"""

from sentence_transformers import SentenceTransformer
import faiss
import os
# 数据
documents = [
    "界面新闻是中国具有影响力的原创财经新媒体，由上海报业集团出品，2014年9月创立。界面新闻客户端曾被中央网信办评为 App影响力十佳。2017—2022年位居艾瑞商业资讯类移动App指数第一名",
    "企业价值观：真实准确、客观公正、有担当 ，Slogan：界面新闻，只服务于独立思考的人群",
    "创始人： 何力，毕业于首都师范大学，2014年参与创立界面新闻并担任CEO，界面新闻是中国具有影响力的原创财经新媒体，由上海报业集团出品"
]

# 加载 M3E 模型（先检查本地是否存在）
"""此时加载的是embedding模型"""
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
"""#将文档转换为向量"""
embeddings=model.encode(documents, convert_to_tensor=True)
embeddings=embeddings.cpu().numpy().astype('float32')
"""使用faissc创建向量索引"""
#欧式距离的类型创建索引
index=faiss.IndexFlatL2(embeddings.shape[1])
#把向量加入index，构造查询，向量数据库中存向量
index.add(embeddings)

#查询相似的向量
query = "我们公司老板是谁？"
#用户提问也转化为向量
query_embedding = model.encode(query,convert_to_tensor=True)
query_embedding = query_embedding.cpu().numpy().astype('float32')
query_embedding = query_embedding.reshape(1, -1)
"""返回和问题距离相似的2个向量的距离D和索引I"""
D, I = index.search(query_embedding, k=3)
print(D, I)