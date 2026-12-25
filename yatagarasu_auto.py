import json
import requests
from PIL import Image

WEBHOOK_URL = "ここにDiscordのウェブフックURLを貼る".strip()
sample_text = "【J1 第21節 勝率&スコア予想】\n🏆テスト通知です（長押しでそのままコピーできます）\n#Jリーグ #J1 #ヤタガラスAI"

Image.new("RGB", (600, 340), "#B80000").save("test_win.png", "PNG")
Image.new("RGB", (600, 340), "#333333").save("test_score.png", "PNG")

try:
    with open("test_win.png", "rb") as f1, open("test_score.png", "rb") as f2:
        res = requests.post(
            WEBHOOK_URL,
            data={"payload_json": json.dumps({"content": sample_text}, ensure_ascii=False)},
            files={
                "files[0]": ("test_win.png", f1, "image/png"),
                "files[1]": ("test_score.png", f2, "image/png"),
            },
            timeout=30,
        )
    print("送信ステータス:", res.status_code, "（200 または 204 なら成功！）")
    if res.status_code not in (200, 204):
        print("エラー内容:", res.text[:300])
except Exception as e:
    print("送信エラー:", type(e).__name__)
