"""yomitoku を HTTP 経由で提供する FastAPI アプリ。

このモジュールは画像/PDF を受け取り OCR/レイアウト解析を行う `/analyze`エンドポイントを提供します。
出力形式は `json` / `markdown` / `vertical` / `horizontal` に対応しています。
"""

from __future__ import annotations

import logging
import os
import tempfile
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from yomitoku import DocumentAnalyzer
from yomitoku.data.functions import load_pdf
from yomitoku.document_analyzer import DocumentAnalyzerSchema

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

# OpenAPI/Swagger UI に表示される API メタデータ
tags_metadata = [
    {
        "name": "情報",
        "description": "サービスの基本情報や動作確認に利用するエンドポイント群です。",
    },
    {
        "name": "解析",
        "description": "画像や PDF を対象に OCR・レイアウト解析を行うエンドポイント群です。",
    },
]


def select_device() -> str:
    """推論に使うデバイスを決定します。

    環境変数 `YOMITOKU_DEVICE` (`cuda` / `mps` / `cpu`) が指定されていればそれを優先し、
    未指定の場合は CUDA → MPS (Apple Silicon) → CPU の順で利用可能なものを選びます。

    Returns:
        str: yomitoku に渡すデバイス名
    """
    env_device = os.environ.get("YOMITOKU_DEVICE")
    if env_device:
        return env_device
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# モジュール読み込み時にDocumentAnalyzerを1度だけ初期化
DEVICE = select_device()
logger.info("推論デバイス: %s", DEVICE)

# device 引数は text_detector / text_recognizer / layout_parser / table_structure_recognizer すべてに伝播する
analyzer = DocumentAnalyzer(device=DEVICE, visualize=False)
logger.info("DocumentAnalyzer の初期化が完了しました。")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:  # noqa: RUF029
    """アプリのライフサイクル管理。起動時にログを出力します。"""
    logger.info("FastAPI サーバーの準備ができました。リクエストを受け付けます。")
    yield


app = FastAPI(
    title="Yomitoku FastAPI Server",
    description=(
        "Yomitoku を HTTP API として提供するサーバー実装です。\n\n"
        "主に以下の機能を提供します:\n"
        "- 画像/PDF のアップロードと OCR・レイアウト解析 (`POST /analyze`)\n"
        "- 稼働確認用のヘルスチェック (`GET /health`)\n\n"
        "Swagger UI では各エンドポイントの入力/出力例やエラー応答を確認できます。\n\n"
        "推論デバイスは CUDA → MPS (Apple Silicon) → CPU の順で自動選択されます（環境変数 `YOMITOKU_DEVICE` で上書き可能）。"
    ),
    version="0.1.0",
    license_info={
        "name": "MIT License",
        "url": "https://opensource.org/licenses/MIT",
    },
    openapi_tags=tags_metadata,
    lifespan=lifespan,
)

# CORS の設定（開発用に緩め。本番では適切に制限してください）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class RootResponse(BaseModel):
    """ルートエンドポイントのレスポンス。"""

    message: str = Field(description="簡単な案内メッセージ")

    model_config = {"json_schema_extra": {"examples": [{"message": "ようこそ Yomitoku API へ"}]}}


class HealthResponse(BaseModel):
    """ヘルスチェックのレスポンス。"""

    status: Literal["ok", "ng"] = Field(description="サーバーの状態。`ok` で正常、`ng` で異常を示します。")

    model_config = {"json_schema_extra": {"examples": [{"status": "ok"}]}}


class ErrorResponse(BaseModel):
    """エラーレスポンスの共通形式。"""

    detail: str = Field(description="エラーの詳細メッセージ（日本語）")

    model_config = {"json_schema_extra": {"examples": [{"detail": "画像の読み込みに失敗しました。対応形式のファイルを指定してください。"}]}}


@app.get(
    "/",
    summary="ルート",
    description="API の案内を返します。動作確認用に利用できます。\n\nSwagger UI: `/docs` / ReDoc: `/redoc`",
    tags=["情報"],
    response_model=RootResponse,
    response_description="案内メッセージ",
)
async def root() -> RootResponse:
    """API のルートエンドポイント。"""
    return RootResponse(message="ようこそ Yomitoku API へ")


@app.get(
    "/ui",
    summary="動作確認UI",
    description="画像をアップロードして解析結果のJSONをその場で確認できるシンプルなHTMLページです。",
    tags=["情報"],
    response_class=HTMLResponse,
    include_in_schema=False,
)
async def ui() -> HTMLResponse:
    """画像アップロード→JSON確認用のシンプルなUIページを返します。"""
    html = """<!DOCTYPE html>
<html lang="ja">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Yomitoku 動作確認</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body { font-family: sans-serif; background: #f5f5f5; padding: 24px; color: #333; }
    h1 { font-size: 1.4rem; margin-bottom: 20px; }
    .card { background: #fff; border-radius: 8px; padding: 20px; box-shadow: 0 1px 4px rgba(0,0,0,.1); margin-bottom: 20px; }
    label { display: block; font-weight: bold; margin-bottom: 6px; font-size: .9rem; }
    select, input[type=file] { width: 100%; padding: 8px; border: 1px solid #ccc; border-radius: 4px; font-size: .9rem; margin-bottom: 12px; }
    #preview { max-width: 100%; max-height: 300px; display: none; border-radius: 4px; margin-bottom: 12px; border: 1px solid #ddd; }
    button { background: #3b82f6; color: #fff; border: none; padding: 10px 24px; border-radius: 4px; font-size: .95rem; cursor: pointer; }
    button:disabled { background: #93c5fd; cursor: not-allowed; }
    #status { font-size: .85rem; color: #666; margin-top: 10px; }
    #result { display: none; }
    #result h2 { font-size: 1rem; margin-bottom: 8px; }
    pre { background: #1e1e1e; color: #d4d4d4; padding: 16px; border-radius: 6px; overflow: auto; font-size: .8rem; max-height: 60vh; white-space: pre-wrap; word-break: break-all; }
  </style>
</head>
<body>
  <h1>Yomitoku 動作確認ページ</h1>
  <div class="card">
    <label>画像ファイルを選択</label>
    <input type="file" id="fileInput" accept="image/*,.pdf">
    <img id="preview" alt="プレビュー">

    <label>出力フォーマット</label>
    <select id="format">
      <option value="json">json（構造化 JSON）</option>
      <option value="markdown">markdown</option>
      <option value="vertical">vertical（縦書き）</option>
      <option value="horizontal">horizontal（横書き）</option>
    </select>

    <button id="analyzeBtn" disabled>解析する</button>
    <div id="status"></div>
  </div>

  <div class="card" id="result">
    <h2>解析結果</h2>
    <pre id="output"></pre>
  </div>

  <script>
    const fileInput = document.getElementById('fileInput');
    const preview = document.getElementById('preview');
    const analyzeBtn = document.getElementById('analyzeBtn');
    const status = document.getElementById('status');
    const resultDiv = document.getElementById('result');
    const output = document.getElementById('output');

    fileInput.addEventListener('change', () => {
      const file = fileInput.files[0];
      if (!file) { analyzeBtn.disabled = true; return; }
      analyzeBtn.disabled = false;
      if (file.type.startsWith('image/')) {
        preview.src = URL.createObjectURL(file);
        preview.style.display = 'block';
      } else {
        preview.style.display = 'none';
      }
    });

    analyzeBtn.addEventListener('click', async () => {
      const file = fileInput.files[0];
      if (!file) return;
      const fmt = document.getElementById('format').value;

      analyzeBtn.disabled = true;
      status.textContent = '解析中... しばらくお待ちください';
      resultDiv.style.display = 'none';

      const form = new FormData();
      form.append('file', file);

      try {
        const res = await fetch(`/analyze?format=${fmt}`, { method: 'POST', body: form });
        const data = await res.json();
        output.textContent = JSON.stringify(data, null, 2);
        resultDiv.style.display = 'block';
        status.textContent = res.ok ? '解析完了' : `エラー (HTTP ${res.status})`;
      } catch (e) {
        status.textContent = 'リクエストに失敗しました: ' + e.message;
      } finally {
        analyzeBtn.disabled = false;
      }
    });
  </script>
</body>
</html>"""
    return HTMLResponse(content=html)


@app.get(
    "/health",
    summary="ヘルスチェック",
    description=("実ファイル `test.png` を用いて OCR が期待どおり動作するかを確認します。\n\n`results.figures[0].paragraphs[0].contents` に `'こんにちは'` が含まれていれば `ok`、そうでなければ `ng` を返します。"),
    tags=["情報"],
    response_model=HealthResponse,
    response_description="サーバーの状態",
)
async def health() -> HealthResponse:
    """OCR の実動作を伴うヘルスチェックを行います。

    手順:
    - リポジトリ直下の `test.png` を読み込む
    - `yomitoku.DocumentAnalyzer` で OCR/解析を実行
    - 構造化結果の `results.figures[0].paragraphs[0].contents` が `"こんにちは"` か判定

    Returns:
        HealthResponse: ステータスのみを含む JSON (`ok` or `ng`)
    """
    try:
        # `app/` の1つ上がリポジトリルート
        test_image_path = Path(__file__).resolve().parents[1] / "test.png"
        if not test_image_path.exists():
            logger.error("ヘルスチェック用の test.png が見つかりません: %s", test_image_path)
            return HealthResponse(status="ng")

        img = cv2.imread(str(test_image_path), cv2.IMREAD_COLOR)
        if img is None:
            logger.error("test.png の読み込みに失敗しました: %s", test_image_path)
            return HealthResponse(status="ng")

        analyzer.img = img
        results, _, _ = await analyzer.run(img)

        # results.figures[0].paragraphs[0].contents の文字列を抽出
        text: str | None = None
        if results.figures and results.figures[0].paragraphs:
            text = results.figures[0].paragraphs[0].contents

        if text == "こんにちは":
            return HealthResponse(status="ok")

        logger.info("OCR の結果に期待文字が含まれませんでした: %s", text)
        return HealthResponse(status="ng")
    except Exception as exc:
        logger.exception("/health の OCR 実行で例外が発生しました: %s", exc)
        return HealthResponse(status="ng")


class AnalyzeJsonResponse(BaseModel):
    """`format=json` のときのレスポンス。`content` はページごとの解析結果の配列です。"""

    format: Literal["json"] = Field(description="返却するフォーマット種別（常に `json`）")
    content: list[DocumentAnalyzerSchema] = Field(
        description="ページごとの OCR・レイアウト解析結果。配列の各要素が 1 ページ分に対応します。",
    )


class AnalyzeMarkdownResponse(BaseModel):
    """`format=markdown` のときのレスポンス。解析結果を Markdown 形式の文字列で返します。"""

    format: Literal["markdown"] = Field(description="返却するフォーマット種別（常に `markdown`）")
    content: str = Field(description="OCR 結果を Markdown 形式に変換した文字列。複数ページの場合は `## Page N` で区切られます。")

    model_config = {"json_schema_extra": {"examples": [{"format": "markdown", "content": "# タイトル\n\n本文のテキストがここに入ります。\n\n## Page 2\n\n2ページ目の内容。"}]}}


class AnalyzeVerticalResponse(BaseModel):
    """`format=vertical` のときのレスポンス。縦書きテキストのみを抽出して返します。"""

    format: Literal["vertical"] = Field(description="返却するフォーマット種別（常に `vertical`）")
    content: str = Field(description="縦書きと判定された段落のテキストを改行で連結した文字列。複数ページはさらに空行で区切られます。")

    model_config = {"json_schema_extra": {"examples": [{"format": "vertical", "content": "縦書きテキスト行1\n縦書きテキスト行2"}]}}


class AnalyzeHorizontalResponse(BaseModel):
    """`format=horizontal` のときのレスポンス。横書きテキストのみを抽出して返します。"""

    format: Literal["horizontal"] = Field(description="返却するフォーマット種別（常に `horizontal`）")
    content: str = Field(description="横書きと判定された段落のテキストを改行で連結した文字列。複数ページはさらに空行で区切られます。")

    model_config = {"json_schema_extra": {"examples": [{"format": "horizontal", "content": "横書きテキスト行1\n横書きテキスト行2"}]}}


# 判別ユニオン: `format` を判別子としてレスポンス型を切り替える
AnalyzeResponse = Annotated[
    AnalyzeJsonResponse | AnalyzeMarkdownResponse | AnalyzeVerticalResponse | AnalyzeHorizontalResponse,
    Field(discriminator="format"),
]


@app.post(
    "/analyze",
    summary="ドキュメント解析",
    description=(
        "画像 (JPG/PNG など) または PDF を受け取り、OCR とレイアウト解析を実施します。\n\n"
        "## 出力フォーマット\n"
        "| フォーマット | 説明 |\n"
        "|---|---|\n"
        "| `json` | Yomitoku の構造化 JSON をページ単位の配列で返します（デフォルト） |\n"
        "| `markdown` | 各ページの解析結果を Markdown 文字列に変換して返します |\n"
        "| `vertical` | 縦書き判定された段落テキストのみを抽出して返します |\n"
        "| `horizontal` | 横書き判定された段落テキストのみを抽出して返します |\n\n"
        "## 注意事項\n"
        "- リクエストの `Content-Type` は `multipart/form-data` を使用してください。\n"
        "- GPU (CUDA / MPS) が無い環境では CPU で動作するため処理が遅くなります。\n"
        "- 処理時間はファイルサイズやページ数に比例して増加します。"
    ),
    tags=["解析"],
    status_code=200,
    response_model=AnalyzeResponse,
    response_description="解析結果（`format` の値に応じたレスポンス形式）",
    responses={
        400: {
            "model": ErrorResponse,
            "description": "無効なファイル形式や読み込み失敗などの入力エラー",
            "content": {"application/json": {"example": {"detail": "画像の読み込みに失敗しました。対応形式のファイルを指定してください。"}}},
        },
        415: {
            "model": ErrorResponse,
            "description": "未対応のメディアタイプ",
            "content": {"application/json": {"example": {"detail": "未対応のメディアタイプです。"}}},
        },
        500: {
            "model": ErrorResponse,
            "description": "サーバー内部エラー（OCR 処理の失敗など）",
            "content": {"application/json": {"example": {"detail": "ドキュメントの解析中にサーバー内部エラーが発生しました。"}}},
        },
    },
)
async def analyze_document(
    file: UploadFile = File(
        ...,
        description="入力ファイル。画像 (JPG/PNG など) または PDF に対応しています。",
    ),
    format: Literal["json", "markdown", "vertical", "horizontal"] = Query(
        "json",
        description="出力フォーマット。`json` / `markdown` / `vertical` / `horizontal` から選択します。",
        examples={
            "json": {"summary": "構造化 JSON（デフォルト）", "value": "json"},
            "markdown": {"summary": "Markdown 形式", "value": "markdown"},
            "vertical": {"summary": "縦書きテキストのみ", "value": "vertical"},
            "horizontal": {"summary": "横書きテキストのみ", "value": "horizontal"},
        },
    ),
) -> AnalyzeResponse:
    """画像/PDF からテキスト・レイアウトを抽出して返します。"""
    contents = await file.read()
    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(file.filename).suffix) as tf:
        tf.write(contents)
        temp_path = Path(tf.name)

    try:
        # 入力を 1 枚以上の画像として読み込み
        if file.filename.lower().endswith(".pdf"):
            imgs = load_pdf(str(temp_path))
        else:
            nparr = np.frombuffer(contents, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if img is None:
                raise HTTPException(
                    status_code=400,
                    detail="画像の読み込みに失敗しました。対応形式のファイル (JPG/PNG など) を指定してください。",
                )
            imgs = [img]

        # 画像/ページごとに解析を実行
        all_results: list[DocumentAnalyzerSchema] = []
        for img in imgs:
            # analyzer.__call__ は内部で asyncio.run() を呼ぶため、
            # 非同期ルートでは run() を直接 await する。
            # ライブラリ内部の aggregate() は self.img を参照するため、
            # 非同期実行時も事前に設定しておく。
            analyzer.img = img
            results, _, _ = await analyzer.run(img)
            all_results.append(results)

        fmt = format.lower()
        if fmt == "markdown":
            md_pages: list[str] = []
            for i, results in enumerate(all_results):
                with tempfile.NamedTemporaryFile(suffix=".md", delete=False) as md_file:
                    results.to_markdown(md_file.name, img=imgs[i])
                    page_md = Path(md_file.name).read_text(encoding="utf-8")
                Path(md_file.name).unlink(missing_ok=True)
                md_pages.append(page_md)

            final_markdown = "".join((f"\n\n## Page {i + 1}\n\n" if i > 0 else "") + md for i, md in enumerate(md_pages))
            return AnalyzeMarkdownResponse(format="markdown", content=final_markdown)

        if fmt in {"vertical", "horizontal"}:
            all_text: list[str] = []
            for results in all_results:
                texts = [p.contents for p in results.paragraphs if p.direction == fmt and p.contents is not None]
                all_text.append("\n".join(texts))

            if fmt == "vertical":
                return AnalyzeVerticalResponse(format="vertical", content="\n\n".join(all_text))
            return AnalyzeHorizontalResponse(format="horizontal", content="\n\n".join(all_text))

        return AnalyzeJsonResponse(format="json", content=all_results)

    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("/analyze の処理中に例外が発生しました: %s", exc)
        raise HTTPException(
            status_code=500,
            detail="ドキュメントの解析中にサーバー内部エラーが発生しました。",
        ) from exc
    finally:
        temp_path.unlink(missing_ok=True)
