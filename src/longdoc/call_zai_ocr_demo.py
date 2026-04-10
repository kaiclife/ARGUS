import os
import re
from pathlib import Path

from zai import ZaiClient


def clean_glm_markdown_text(markdown_text: str) -> str:
    text = markdown_text or ""
    text = re.sub(r"(?m)^\s*!\[\]\(page=\d+,bbox=\[[^\]]+\]\)\s*$\n?", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_text_from_layout_details(response) -> str:
    blocks = []
    for page in response.layout_details or []:
        for item in page:
            if item.content and item.label != "image":
                blocks.append(item.content.strip())
    return "\n\n".join(blocks).strip()


client = ZaiClient(
    api_key=os.getenv(
        "ZAI_API_KEY"
    )
)

image_url = "https://cdn.bigmodel.cn/static/logo/introduction.png"

response = client.layout_parsing.create(
    model="glm-ocr",
    file=image_url,
)

markdown_text = clean_glm_markdown_text(response.md_results or "")
if not markdown_text:
    markdown_text = extract_text_from_layout_details(response)

output_path = Path("ocr_results") / "zai_demo.md"
output_path.parent.mkdir(parents=True, exist_ok=True)
output_path.write_text(markdown_text, encoding="utf-8")

print(markdown_text)
print(f"\nSaved markdown to: {output_path}")
