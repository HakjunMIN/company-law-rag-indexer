# Company Law RAG Pipeline

마크다운 문서를 읽어서 시맨틱 청킹하고 Azure AI Search에 인덱싱하는 파이프라인입니다.

## 기능

- 📄 **마크다운 파일 읽기**: 지정된 디렉토리에서 모든 마크다운 파일을 재귀적으로 읽습니다
- ✂️ **시맨틱 청킹**: LangChain을 사용하여 문서를 의미있는 청크로 분할합니다
- 🔍 **Azure AI Search 인덱싱**: 청크된 문서를 Azure AI Search에 업로드하여 검색 가능하게 만듭니다
- 🧮 **벡터 임베딩** (선택사항): OpenAI API를 사용하여 임베딩을 생성하고 하이브리드 검색을 지원합니다

## 프로젝트 구조

```
company_law_rag/
├── src/
│   └── company_law_rag/
│       ├── __init__.py
│       ├── __main__.py
│       ├── main.py                    # 메인 파이프라인 스크립트
│       ├── markdown_reader/           # 마크다운 파일 읽기 모듈
│       │   ├── __init__.py
│       │   └── reader.py
│       ├── chunker/                   # 시맨틱 청킹 모듈
│       │   ├── __init__.py
│       │   └── chunker.py
│       └── indexer/                   # Azure AI Search 인덱싱 모듈
│           ├── __init__.py
│           └── indexer.py
├── data/
│   ├── markdown/                      # 입력 마크다운 파일 디렉토리
│   └── output/                        # 출력 파일 디렉토리
├── .env                               # 환경 변수 설정 (gitignore)
├── .env.example                       # 환경 변수 예제
├── pyproject.toml                     # 프로젝트 설정
└── README.md
```

## 설치

### 사전 요구사항

- Python 3.11+
- [uv](https://github.com/astral-sh/uv) (Python 패키지 관리자)
- Azure AI Search 서비스
- OpenAI API 키 (임베딩 생성 시 필요, 선택사항)

### 설치 단계

1. 프로젝트 클론 또는 다운로드

2. 가상환경 생성 및 패키지 설치:
```bash
uv sync
```

3. 환경 변수 설정:
```bash
cp .env.example .env
```

`.env` 파일을 열어 다음 값들을 설정하세요:
- `AZURE_SEARCH_ENDPOINT`: Azure AI Search 엔드포인트
- `AZURE_SEARCH_KEY`: Azure AI Search API 키
- `AZURE_SEARCH_INDEX`: 인덱스 이름 (기본값: company-law-index)
- `OPENAI_API_KEY`: OpenAI API 키 (임베딩 생성 시, 선택사항)
- `MARKDOWN_DIR`: 마크다운 파일이 있는 디렉토리 (기본값: data/markdown)

## 사용법

### 1. 마크다운 파일 준비

`data/markdown` 디렉토리에 인덱싱할 마크다운 파일들을 넣습니다:

```bash
mkdir -p data/markdown
cp your_documents/*.md data/markdown/
```

### 2. 파이프라인 실행

```bash
uv run python -m company_law_rag
```

또는:

```bash
uv run python src/company_law_rag/main.py
```

### 3. 파이프라인 동작

파이프라인은 다음 단계를 순차적으로 실행합니다:

1. **마크다운 읽기**: `data/markdown` 디렉토리에서 모든 `.md` 파일을 읽습니다
2. **청킹**: 각 문서를 설정된 크기의 청크로 분할합니다 (기본값: 1000자, 오버랩 200자)
3. **임베딩 생성** (선택사항): OpenAI API가 설정되어 있으면 각 청크의 임베딩을 생성합니다
4. **인덱싱**: Azure AI Search에 청크들을 업로드합니다

## 설정 옵션

`.env` 파일에서 다음 옵션들을 조정할 수 있습니다:

| 변수 | 설명 | 기본값 |
|------|------|--------|
| `AZURE_SEARCH_ENDPOINT` | Azure Search 서비스 엔드포인트 | (필수) |
| `AZURE_SEARCH_KEY` | Azure Search API 키 | (필수) |
| `AZURE_SEARCH_INDEX` | 인덱스 이름 | company-law-index |
| `OPENAI_API_KEY` | OpenAI API 키 (임베딩용) | (선택) |
| `MARKDOWN_DIR` | 마크다운 파일 디렉토리 | data/markdown |
| `CHUNK_SIZE` | 청크 크기 (문자 수) | 1000 |
| `CHUNK_OVERLAP` | 청크 간 오버랩 (문자 수) | 200 |

## Azure AI Search 설정

### Azure AI Search 서비스 생성

1. Azure Portal에서 "AI Search" 서비스를 생성합니다
2. 엔드포인트와 API 키를 확인합니다:
   - 엔드포인트: `https://your-service-name.search.windows.net`
   - API 키: "Keys" 섹션에서 확인

### 인덱스 스키마

파이프라인이 자동으로 다음 필드를 가진 인덱스를 생성합니다:

- `id` (String, Key): 청크의 고유 ID
- `content` (String, Searchable): 청크의 텍스트 내용
- `source` (String, Filterable): 원본 파일 이름
- `file_path` (String, Filterable): 원본 파일 경로
- `chunk_index` (Int32, Filterable, Sortable): 청크 인덱스
- `chunk_size` (Int32, Filterable, Sortable): 청크 크기
- `embedding` (Collection(Single), Vector): 임베딩 벡터 (OpenAI API 설정 시)

## 개발

### 모듈 구조

- **markdown_reader**: 마크다운 파일을 읽고 메타데이터를 추출
- **chunker**: LangChain의 RecursiveCharacterTextSplitter를 사용한 시맨틱 청킹
- **indexer**: Azure AI Search SDK를 사용한 인덱스 생성 및 문서 업로드

### 의존성 추가

```bash
uv add package-name
```

### 코드 실행

```bash
# 파이프라인 실행
uv run python -m company_law_rag

# 개별 모듈 테스트
uv run python -c "from company_law_rag.markdown_reader import MarkdownReader; print(MarkdownReader('data/markdown').read_all_files())"
```

## 문제 해결

### 일반적인 오류

1. **"AZURE_SEARCH_ENDPOINT environment variable is required"**
   - `.env` 파일이 있는지 확인하고 올바른 값이 설정되어 있는지 확인하세요

2. **"Directory not found"**
   - `data/markdown` 디렉토리가 존재하는지 확인하세요
   - 또는 `.env` 파일에서 `MARKDOWN_DIR` 경로를 올바르게 설정하세요

3. **OpenAI API 오류**
   - OpenAI API 키가 유효한지 확인하세요
   - 임베딩을 사용하지 않으려면 `.env`에서 `OPENAI_API_KEY`를 제거하세요

4. **Azure Search 연결 오류**
   - 엔드포인트 URL이 올바른 형식인지 확인하세요 (`https://`로 시작)
   - API 키가 유효한지 확인하세요
   - 네트워크 방화벽 설정을 확인하세요

## 라이선스

MIT License

## 기여

이슈나 풀 리퀘스트를 환영합니다!
