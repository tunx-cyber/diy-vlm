from langchain_text_splitters import RecursiveCharacterTextSplitter

def chunck_to_n(text, n):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=n,
        chunk_overlap=n/10,
        # 中文场景可以加上中文标点
        separators=["\n\n", "\n", "。", "！", "？", " ", ""],
    )
    return splitter.split_text(text)
