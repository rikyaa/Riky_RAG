import os
import glob
import re
import pandas as pd
from bs4 import BeautifulSoup
import markdown

# 尝试导入可能不存在的包
try:
    import docx
    DOCX_AVAILABLE = True
except ImportError:
    DOCX_AVAILABLE = False
    print("警告: python-docx 未安装，无法处理 .docx 文件")

try:
    import PyPDF2
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False
    print("警告: PyPDF2 未安装，无法处理 .pdf 文件")


def clean_text(text):
    """
    清理文本，去除多余的空格和换行
    """
    # 替换多个空格为单个空格
    text = re.sub(r'\s+', ' ', text)
    # 替换多个换行为单个换行
    text = re.sub(r'\n+', '\n', text)
    # 去除首尾空白
    return text.strip()


def load_text_file(file_path):
    """加载文本文件"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        return clean_text(content), None
    except UnicodeDecodeError:
        # 如果UTF-8解码失败，尝试其他编码
        try:
            with open(file_path, 'r', encoding='gbk') as f:
                content = f.read()
            return clean_text(content), None
        except Exception as e:
            return None, f"无法读取文本文件 {file_path}: {str(e)}"
    except Exception as e:
        return None, f"读取文本文件 {file_path} 时出错: {str(e)}"


def load_docx_file(file_path):
    """加载Word文档"""
    if not DOCX_AVAILABLE:
        return None, "python-docx 包未安装，无法处理 .docx 文件"

    try:
        doc = docx.Document(file_path)
        paragraphs = [para.text for para in doc.paragraphs if para.text.strip()]
        content = '\n'.join(paragraphs)
        return clean_text(content), None
    except Exception as e:
        return None, f"读取Word文档 {file_path} 时出错: {str(e)}"


def load_pdf_file(file_path):
    """加载PDF文件"""
    if not PDF_AVAILABLE:
        return None, "PyPDF2 包未安装，无法处理 .pdf 文件"

    try:
        content = ''
        with open(file_path, 'rb') as f:
            pdf_reader = PyPDF2.PdfReader(f)
            for page_num in range(len(pdf_reader.pages)):
                page_content = pdf_reader.pages[page_num].extract_text()
                if page_content:  # 有些PDF页面可能提取不出文本
                    content += page_content + '\n'

        if not content.strip():
            return None, f"PDF文件 {file_path} 未能提取到文本内容"

        return clean_text(content), None
    except Exception as e:
        return None, f"读取PDF文件 {file_path} 时出错: {str(e)}"


def load_markdown_file(file_path):
    """加载Markdown文件"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            md_content = f.read()

        # 将markdown转换为HTML，然后提取纯文本
        html = markdown.markdown(md_content)
        soup = BeautifulSoup(html, 'html.parser')
        content = soup.get_text()

        return clean_text(content), None
    except Exception as e:
        return None, f"读取Markdown文件 {file_path} 时出错: {str(e)}"


def load_excel_file(file_path):
    """加载Excel文件"""
    try:
        # 读取所有sheet并合并
        df_list = pd.read_excel(file_path, sheet_name=None)
        content = ''

        for sheet_name, df in df_list.items():
            content += f"表格: {sheet_name}\n"
            # 将DataFrame转换为字符串，限制每个单元格的内容长度
            for _, row in df.iterrows():
                for col_name, value in row.items():
                    # 转换为字符串并限制长度
                    str_value = str(value)
                    if len(str_value) > 100:  # 如果单元格内容过长，截断
                        str_value = str_value[:100] + "..."
                    content += f"{col_name}: {str_value}\n"
                content += "---\n"  # 行分隔符

        return clean_text(content), None
    except Exception as e:
        return None, f"读取Excel文件 {file_path} 时出错: {str(e)}"
def load_documents_from_directory(directory_path, file_types=None):
    """
    从指定目录加载多种类型的文档

    参数:
        directory_path: 文档所在目录路径
        file_types: 文件类型列表，如 ['.txt', '.docx', '.pdf', '.md', '.xlsx']
                   如果为None，则加载所有支持的类型

    返回:
        documents: 文档内容列表
        doc_sources: 文档来源信息列表
        errors: 加载过程中的错误信息
    """
    if file_types is None:
        file_types = ['.txt', '.docx', '.pdf', '.md', '.xlsx', '.xls']

    documents = []
    doc_sources = []
    errors = []

    # 确保目录存在
    if not os.path.exists(directory_path):
        errors.append(f"目录 {directory_path} 不存在")
        return documents, doc_sources, errors

    # 遍历所有指定类型的文件
    for file_type in file_types:
        file_paths = glob.glob(os.path.join(directory_path, f'*{file_type}'))
        for file_path in file_paths:
            content = None
            error = None

            # 根据文件类型调用不同的加载函数
            if file_path.endswith('.txt'):
                content, error = load_text_file(file_path)

            elif file_path.endswith('.docx'):
                content, error = load_docx_file(file_path)

            elif file_path.endswith('.pdf'):
                content, error = load_pdf_file(file_path)

            elif file_path.endswith('.md'):
                content, error = load_markdown_file(file_path)

            elif file_path.endswith(('.xlsx', '.xls')):
                content, error = load_excel_file(file_path)

            # 处理加载结果
            if content:
                documents.append(content)
                doc_sources.append(file_path)
                print(f"成功加载文件: {file_path}")

            if error:
                errors.append(error)
                print(f"警告: {error}")

    # 如果没有成功加载任何文档
    if not documents:
        errors.append(f"在目录 {directory_path} 中未找到任何可处理的文档")

    return documents, doc_sources, errors
