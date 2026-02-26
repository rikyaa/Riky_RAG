"""在基础的RAG上加入了文本分割的技术
"""
import time
import numpy as np
from openai import OpenAI
from sentence_transformers import SentenceTransformer
import os
import faiss
from get_text_to_chunk import chunk_document
from get_text_todata import load_documents_from_directory
os.environ["TOKENIZERS_PARALLELISM"] = "false"

"""
先检索相关知识，再让模型基于检索结果生成回答（即RAG（检索增强生成））
"""

"""数据集"""
# documents = [
#    目前主流的开源LLM（语言模型）模型体系包括以下几个：
#1. GPT（Generative Pre-trained Transformer）系列：由OpenAI发布的一系列基于Transformer架构的语言模型，包括GPT、GPT-2、GPT-3等。GPT模型通过在大规模无标签文本上进行预训练，然后在特定任务上进行微调，具有很强的生成能力和语言理解能力。
#2. BERT（Bidirectional Encoder Representations from Transformers）：由Google发布的一种基于Transformer架构的双向预训练语言模型。BERT模型通过在大规模无标签文本上进行预训练，然后在下游任务上进行微调，具有强大的语言理解能力和表征能力。 ]
#]
# determine data directory relative to this script
base_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(base_dir, "data")
documents, sources, errors = load_documents_from_directory(data_dir)
# 显示结果
print(f"成功加载 {len(documents)} 个文档:")
for i, (doc, source) in enumerate(zip(documents, sources)):
    print(f"\n文档 {i+1} 来源: {source}")
    # 只显示文档的开头部分
    preview = doc[:200] + "..." if len(doc) > 200 else doc
    print(f"内容预览: {preview}")
# 如果有错误，显示错误信息
if errors:
    print("\n加载过程中出现以下错误:")
    for error in errors:
        print(f"- {error}")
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
# 索引文件路径（保存在脚本所在目录）
index_file_path = os.path.join(base_dir, "m3e_faiss_index.bin")
# 切片后的映射
chunk_map_path= os.path.join(base_dir, 'chunks_mapping.npy')
#初始化为字典和列表
document_to_chunks = {}
chunks_to_document = {}
all_chunks = []
# 判断是否已存在索引文件
if os.path.exists(index_file_path) and os.path.exists(chunk_map_path):
    print(f"从本地加载索引和切片映射: {index_file_path}，{chunk_map_path}")
    index = faiss.read_index(index_file_path)
    #加载映射关系(提取字典)
    mapping_data=np.load(chunk_map_path,allow_pickle=True).item()
    document_to_chunks = mapping_data["doc_to_chunks"]
    chunks_to_document = mapping_data["chunks_to_doc"]
    all_chunks = mapping_data["all_chunks"]
else:
    print("本地索引不存在，创建新索引")
    #处理文档切块
    for doc_id, doc in enumerate(documents):
        chunks = chunk_document(doc)
        #存储映射
        document_to_chunks[doc_id]=[]
        for chunk in chunks:
            chunk_id=len(all_chunks)
            all_chunks.append(chunk)
            document_to_chunks[doc_id].append(chunk_id)
            chunks_to_document[chunk_id] = doc_id
    #生成文档块向量embedding
    chunk_embeddings = get_embeddings(all_chunks)
    # 初始化 FAISS 索引
    dimension = chunk_embeddings.shape[1]  # 768 for m3e-base
    index = faiss.IndexFlatL2(dimension)
    index.add(chunk_embeddings)

    # 将内存中的向量索引持久化到本地文件，FAISS 中实现索引复用的关键操作。
    faiss.write_index(index, index_file_path)
    print(f"索引创建并保存成功: {index_file_path}\n")
    #保存索引
    mapping_data={
        'doc_to_chunks': document_to_chunks,
        'chunks_to_doc': chunks_to_document,
        'all_chunks': all_chunks
    }
    np.save(chunk_map_path, mapping_data)
"""从向量数据库中获取相关文档context(检索)"""
def retrieve_docs(query, index, k=3):
    """
    检索最相关的文档

    参数:
        query: 查询文本
        index: FAISS索引
        k: 返回的相关chunk数量

    返回:
        按相关性排序的原始文档列表
    """
    query_embedding = get_embeddings([query])
    #返回距离数组和索引数组
    distances, chunk_indices = index.search(query_embedding, k)
    # 获取包含这些chunks的原始文档ID
    retrieved_doc_ids = set()
    retrieved_chunks = []
    for chunk_id in chunk_indices[0]:
        if chunk_id>=0 and chunk_id<len(all_chunks):
            doc_id=chunks_to_document[chunk_id]
            if doc_id is not None:
                retrieved_doc_ids.add(doc_id)
                retrieved_chunks.append((doc_id,all_chunks[chunk_id]))
    #获取原始文档
    retrieved_docs = [documents[doc_id] for doc_id in retrieved_doc_ids]
    return retrieved_docs,retrieved_chunks
"""调用大模型"""
client = OpenAI(
    api_key="8f8606535456466aab58e213eae22d24.S6wZulft8yg52p3D",
    base_url="https://open.bigmodel.cn/api/paas/v4/"
)
"""根据prompt生成答案"""
def generate_answer(query,retrieved_docs, retrieved_chunks):
    """
     基于检索到的文档生成回答

     参数:
         query: 用户查询
         retrieved_docs: 检索到的完整文档
         retrieved_chunks: 检索到的文档块

     返回:
         生成的回答
     """
    # 构建上下文，包含原始文档和相关块
    context = "原始文档:\n" + "\n".join(retrieved_docs)
    # 添加相关块信息
    context += "\n\n相关文本块:\n"
    for doc_id, chunk in retrieved_chunks:
        context += f"[文档{doc_id}] {chunk}\n"

    prompt = f"上下文信息:\n{context}\n\n问题: {query}\n请基于上下文信息回答问题:"
    response = client.chat.completions.create(
        model="glm-4.6",
        messages=[
            {"role": "system", "content": "你是一个专业的问答助手。请仅基于提供的上下文信息回答问题，不要添加任何未在上下文中提及的信息。"},
            {"role": "user", "content": prompt}
        ],
        top_p=0.7,
        temperature=0.9
    )
    return response.choices[0].message.content
def main():
    query="预训练和SFT有什么不一样？"
    retrieved_docs, retrieved_chunks = retrieve_docs(query, index)
    print("检索到的文档：")
    for doc in retrieved_docs:
        print(doc)
    print("\n检索到的相关文本块：")
    for doc_id, chunk in retrieved_chunks:
        print(f"[文档{doc_id}] {chunk}")
    answer = generate_answer(query, retrieved_docs, retrieved_chunks)
    print("\nAnswer:", answer)
if __name__ == "__main__":
    main()