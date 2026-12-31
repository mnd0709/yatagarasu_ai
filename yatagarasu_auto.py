# =========================================================
# ヤタガラスAI 完全自律型パイプライン (GitHub Actions対応)
# Version: v6.1 Full-Auto
#   - 予測パラメータ一元管理 (model_params.json 対応)
#   - 30日以上空白時のElo平均回帰を予測・シミュレーションにも統一
#   - 冬の移籍・調子補正CSV (club_adjustments.csv: -3〜+3 / 自動減衰)
#   - 最大剰余法による勝率合計100%保証
#   - ブランド刻印＆行数自動調整付き表画像 / スコア実幅計測配置
#   - 累計・自信度別(S/A/B)・会心/波乱ハイライト＆review_result.png自動配信
#   - ウィンターブレイク向け画像＆投稿文ストック自動生成
# =========================================================
import os
import re
import json
import time
import random
import base64
import subprocess
import sys
import unicodedata
import warnings
import requests
from bs4 import BeautifulSoup
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.stats import nbinom, poisson
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

warnings.filterwarnings('ignore')

print('=========================================================')
print('🤖 【ヤタガラスAI】 完全自律型システム 起動 (v6.1)')
print('=========================================================\n')

# --- 0. 設定値・ブランドカラー・環境変数 ---
JPN_URL = "https://football-data.co.uk/new/JPN.csv"
LINE_INVITE_URL = "https://lin.ee/TxOkioS"
SEASON_START_YEAR = 2026
N_SIMULATIONS = 20000
# 1節で5試合以下しか消化されていない節は通算・平均・レビュー集計から除外（6試合以上のみ対象）
MIN_MATCHES_FOR_ROUND_ACC = 6

# ブランド設定
BRAND_HANDLE = "@yatagarasu__ai"
BRAND_TAGLINE = "予測を手にもっとサッカーを楽しもう。"
BRAND_RED = "#ec0105"
BRAND_RED_DARK = "#ac0000"
BRAND_WHITE = "#FFFFFF"

# X API自動投稿のオン/オフ（課金なし運用時は False のままでOK）
ENABLE_X_API_POST = os.environ.get("ENABLE_X_API_POST", "false").lower() == "true"

# レビュー通知の設定
# ※5試合だけだと20%刻みになるため、計算は「直近5節の平均正答率」です（表記を変えたい場合はここを編集）
REVIEW_RECENT_LABEL = "直近5節"
# LINE公式アカウントにもレビューを同時配信（初期値 true ／ Discordのみに戻す場合は "false" に変更）
SEND_REVIEW_TO_LINE = (os.environ.get("SEND_REVIEW_TO_LINE") or "true").strip().lower() == "true"

# ウィンターブレイク中の企画投稿を Discord へ自動送信するか（月・木に1本ずつ）
# まずは break_posts.txt と画像2枚の生成内容を確認できるよう初期値は "false" にしています
ENABLE_BREAK_DISCORD = (os.environ.get("ENABLE_BREAK_DISCORD") or "false").strip().lower() == "true"

# 予測モデル設定（model_params.json がリポジトリにあれば自動上書き）
MODEL_PARAMS_FILE = "model_params.json"
CLUB_ADJUST_FILE = "club_adjustments.csv"
XGA_DETAIL_FILE = "years.xGA_detail.csv"
MV_FILE = "years.MV.csv"

DEFAULT_MODEL_PARAMS = {
    "decay_rate": 0.0025,
    "elo_k": 24.0,
    "elo_hfa": 55.0,
    "elo_revert_keep": 0.78,
    "elo_edge_weight": 0.5,         # バックテストで 0.0〜0.5 を検証して最適値へ変更可
    "draw_boost": 0.76,
    "dc_rho": 0.13,
    "blowout_mult": 1.25,
    "nb_alpha": 0.14,
    "club_adjust_unit_weight": 0.035,  # スコア±1あたりの期待得点対数補正幅（約±3.5%）
    "club_adjust_fade_matches": 5,     # 基準日以降の消化試合数で線形フェードアウト
    "club_adjust_base_date": "2027-02-01",
}

def load_model_params(filepath=MODEL_PARAMS_FILE):
    params = dict(DEFAULT_MODEL_PARAMS)
    if os.path.exists(filepath):
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                for k, default_v in DEFAULT_MODEL_PARAMS.items():
                    if k not in loaded or loaded[k] is None:
                        continue
                    if isinstance(default_v, str):
                        params[k] = str(loaded[k]).strip()
                    elif isinstance(default_v, int):
                        params[k] = int(loaded[k])
                    else:
                        params[k] = float(loaded[k])
                print(f"⚙️ 『{filepath}』から最適化パラメータを読み込みました。")
        except Exception as e:
            print(f"⚠️ 『{filepath}』の読み込みに失敗したため初期値を使用します: {e}")
    return params

MODEL_PARAMS = load_model_params()

X_CLIENT_ID = os.environ.get("X_CLIENT_ID", "").strip()
X_CLIENT_SECRET = os.environ.get("X_CLIENT_SECRET", "").strip()
X_REFRESH_TOKEN = os.environ.get("X_REFRESH_TOKEN", "").strip()
GH_SECRETS_TOKEN = os.environ.get("GH_SECRETS_TOKEN", "").strip()
LINE_CHANNEL_ACCESS_TOKEN = os.environ.get("LINE_CHANNEL_ACCESS_TOKEN", "").strip()
DISCORD_WEBHOOK_URL = os.environ.get("DISCORD_WEBHOOK_URL", "").strip()

now_jst = pd.Timestamp.now(tz='Asia/Tokyo')
today_jst = now_jst.tz_localize(None).normalize()

# --- 共通ユーティリティ ---
def round_to_100(probs):
    """最大剰余法でパーセンテージ合計が必ず100になる整数リストを返す"""
    arr = np.array([max(0.0, float(x)) for x in probs], dtype=float)
    total = float(arr.sum())
    n = len(arr)
    if n == 0:
        return []
    if not np.isfinite(total) or total <= 0:
        base = [100 // n] * n
        for i in range(100 - sum(base)):
            base[i] += 1
        return base
    scaled = arr * (100.0 / total)
    floored = np.floor(scaled).astype(int)
    rem = 100 - int(floored.sum())
    if rem > 0:
        fracs = scaled - floored
        order = np.argsort(-fracs, kind='stable')
        for i in order[:rem]:
            floored[i] += 1
    return [int(x) for x in floored]

def x_weighted_len(text):
    """X投稿文字数チェック用（全角・絵文字=2、ASCII等=1）"""
    w = 0
    for ch in text:
        eaw = unicodedata.east_asian_width(ch)
        if eaw in ('F', 'W', 'A') or ord(ch) > 0x2000:
            w += 2
        else:
            w += 1
    return w

def format_date_range(d1, d2):
    d1_s = d1.strftime('%Y/%m/%d')
    if d1.date() == d2.date():
        return d1_s
    if d1.year == d2.year:
        return f"{d1_s}〜{d2.strftime('%m/%d')}"
    return f"{d1_s}〜{d2.strftime('%Y/%m/%d')}"

def apply_elo_regression(elo_dict, ref_date, target_date, keep):
    """ref_date から target_date まで30日以上空いている場合、1回だけ1500へ平均回帰させる"""
    out = dict(elo_dict)
    if ref_date is not None and target_date is not None and (target_date - ref_date).days >= 30:
        for t in out:
            out[t] = keep * out[t] + (1.0 - keep) * 1500.0
    return out

def format_review_pct(val, force_decimal=False):
    val_r = round(float(val), 1)
    if force_decimal:
        return f"{val_r:.1f}%"
    return f"{int(val_r)}%" if val_r.is_integer() else f"{val_r:.1f}%"

# --- 日本語フォント自動設定 ---
def setup_japanese_font():
    font_candidates = [
        '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc',
        '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
        '/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc',
        'C:/Windows/Fonts/meiryo.ttc',
        '/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc'
    ]
    for fp in font_candidates:
        if os.path.exists(fp):
            fm.fontManager.addfont(fp)
            prop = fm.FontProperties(fname=fp)
            plt.rcParams['font.family'] = prop.get_name()
            return prop
    plt.rcParams['font.sans-serif'] = ['Noto Sans CJK JP', 'IPAGothic', 'Meiryo', 'sans-serif']
    return None

jp_font_prop = setup_japanese_font()

# --- チーム名変換辞書 ＆ ダービー・伝統の一戦辞書（全17カード） ---
en_to_ja = {
    'Kashima Antlers': '鹿島A', 'Kawasaki Frontale': '川崎F',
    'Urawa Reds': '浦和R', 'Verdy': '東京V',
    'Shimizu S-Pulse': '清水S', 'FC Tokyo': 'F東京',
    'Nagoya Grampus': '名古屋G', 'Kashiwa Reysol': '柏R',
    'Yokohama F. Marinos': '横浜FM', 'Vissel Kobe': 'V神戸',
    'Kyoto': '京都S', 'Sanfrecce Hiroshima': 'S広島',
    'Machida': '町田Z', 'Gamba Osaka': 'G大阪',
    'Cerezo Osaka': 'C大阪', 'Fagiano Okayama': 'F岡山',
    'Mito': '水戸H', 'V-Varen Nagasaki': 'V長崎',
    'Avispa Fukuoka': 'A福岡', 'Chiba': 'J千葉',
}

en_to_short = {
    'Kashima Antlers': '鹿島', 'Kawasaki Frontale': '川崎',
    'Urawa Reds': '浦和', 'Verdy': '東京V',
    'Shimizu S-Pulse': '清水', 'FC Tokyo': 'FC東京',
    'Nagoya Grampus': '名古屋', 'Kashiwa Reysol': '柏',
    'Yokohama F. Marinos': '横浜FM', 'Vissel Kobe': '神戸',
    'Kyoto': '京都', 'Sanfrecce Hiroshima': '広島',
    'Machida': '町田', 'Gamba Osaka': 'G大阪',
    'Cerezo Osaka': 'C大阪', 'Fagiano Okayama': '岡山',
    'Mito': '水戸', 'V-Varen Nagasaki': '長崎',
    'Avispa Fukuoka': '福岡', 'Chiba': '千葉',
}

DERBY_PAIRS = {
    frozenset(['FC Tokyo', 'Kawasaki Frontale']): '多摩川クラシコ',
    frozenset(['FC Tokyo', 'Verdy']): '東京ダービー',
    frozenset(['Verdy', 'Machida']): '東京クラシック',
    frozenset(['FC Tokyo', 'Machida']): '新東京ダービー',
    frozenset(['Kawasaki Frontale', 'Machida']): '武相決戦',
    frozenset(['Yokohama F. Marinos', 'Kawasaki Frontale']): '神奈川ダービー',
    frozenset(['Kashima Antlers', 'Urawa Reds']): 'ナショナルダービー',
    frozenset(['Kashima Antlers', 'Yokohama F. Marinos']): 'オリジナル10名門対決',
    frozenset(['Kashima Antlers', 'Mito']): '茨城ダービー',
    frozenset(['Kashiwa Reysol', 'Chiba']): '千葉ダービー',
    frozenset(['Shimizu S-Pulse', 'Nagoya Grampus']): '東海ダービー',
    frozenset(['Gamba Osaka', 'Cerezo Osaka']): '大阪ダービー',
    frozenset(['Vissel Kobe', 'Kyoto']): '関西ダービー',
    frozenset(['Vissel Kobe', 'Gamba Osaka']): '阪神ダービー',
    frozenset(['Vissel Kobe', 'Cerezo Osaka']): '阪神ダービー',
    frozenset(['Sanfrecce Hiroshima', 'Fagiano Okayama']): '中国ダービー',
    frozenset(['Avispa Fukuoka', 'V-Varen Nagasaki']): '九州ダービー',
}

ja_official_to_en = {
    '鹿島アントラーズ': 'Kashima Antlers', '鹿島': 'Kashima Antlers', '鹿島A': 'Kashima Antlers',
    '川崎フロンターレ': 'Kawasaki Frontale', '川崎F': 'Kawasaki Frontale',
    '浦和レッズ': 'Urawa Reds', '浦和': 'Urawa Reds', '浦和R': 'Urawa Reds',
    '東京ヴェルディ': 'Verdy', '東京V': 'Verdy',
    '清水エスパルス': 'Shimizu S-Pulse', '清水': 'Shimizu S-Pulse', '清水S': 'Shimizu S-Pulse',
    'FC東京': 'FC Tokyo', 'F東京': 'FC Tokyo',
    '名古屋グランパス': 'Nagoya Grampus', '名古屋': 'Nagoya Grampus', '名古屋G': 'Nagoya Grampus',
    '柏レイソル': 'Kashiwa Reysol', '柏': 'Kashiwa Reysol', '柏R': 'Kashiwa Reysol',
    '横浜F・マリノス': 'Yokohama F. Marinos', '横浜Fマリノス': 'Yokohama F. Marinos', '横浜FM': 'Yokohama F. Marinos',
    'ヴィッセル神戸': 'Vissel Kobe', '神戸': 'Vissel Kobe', 'V神戸': 'Vissel Kobe',
    '京都サンガF.C.': 'Kyoto', '京都サンガFC': 'Kyoto', '京都': 'Kyoto', '京都S': 'Kyoto',
    'サンフレッチェ広島': 'Sanfrecce Hiroshima', '広島': 'Sanfrecce Hiroshima', 'S広島': 'Sanfrecce Hiroshima',
    'FC町田ゼルビア': 'Machida', '町田ゼルビア': 'Machida', '町田': 'Machida', '町田Z': 'Machida',
    'ガンバ大阪': 'Gamba Osaka', 'G大阪': 'Gamba Osaka',
    'セレッソ大阪': 'Cerezo Osaka', 'C大阪': 'Cerezo Osaka',
    'ファジアーノ岡山': 'Fagiano Okayama', '岡山': 'Fagiano Okayama', 'F岡山': 'Fagiano Okayama',
    '水戸ホーリーホック': 'Mito', '水戸': 'Mito', '水戸H': 'Mito',
    'V・ファーレン長崎': 'V-Varen Nagasaki', 'Vファーレン長崎': 'V-Varen Nagasaki', '長崎': 'V-Varen Nagasaki', 'V長崎': 'V-Varen Nagasaki',
    'アビスパ福岡': 'Avispa Fukuoka', '福岡': 'Avispa Fukuoka', 'A福岡': 'Avispa Fukuoka',
    'ジェフユナイテッド千葉': 'Chiba', 'ジェフ千葉': 'Chiba', '千葉': 'Chiba', 'J千葉': 'Chiba',
}

team_alias_map = {'Okayama': 'Fagiano Okayama'}
# --- v6.1 追加: 30クラブ対応エイリアス（現行20クラブ ＋ 過去J1在籍10クラブ） ---
V72_TEAM_ALIAS = {
    'Kyoto': 'Kyoto Sanga',
    'Kyoto Sanga FC': 'Kyoto Sanga',
    'Kyoto Sanga F.C.': 'Kyoto Sanga',
    'Okayama': 'Fagiano Okayama',
    'Machida Zelvia': 'Machida',
    'FC Machida Zelvia': 'Machida',
    'Tokyo Verdy': 'Verdy',
    'JEF United Chiba': 'Chiba',
    'JEF United Ichihara Chiba': 'Chiba',
    'Mito HollyHock': 'Mito',
    'Hiroshima': 'Sanfrecce Hiroshima',
    'Kashima': 'Kashima Antlers',
    'Kawasaki': 'Kawasaki Frontale',
    'Urawa': 'Urawa Reds',
    'Yokohama FM': 'Yokohama F. Marinos',
    'Yokohama F Marinos': 'Yokohama F. Marinos',
    'Shimizu': 'Shimizu S-Pulse',
    'Nagoya': 'Nagoya Grampus',
    'Kashiwa': 'Kashiwa Reysol',
    'Kobe': 'Vissel Kobe',
    'G-Osaka': 'Gamba Osaka',
    'C-Osaka': 'Cerezo Osaka',
    'Fukuoka': 'Avispa Fukuoka',
    'Nagasaki': 'V-Varen Nagasaki',
    'Consadole Sapporo': 'Hokkaido Consadole Sapporo',
    'Sapporo': 'Hokkaido Consadole Sapporo',
    'Shonan': 'Shonan Bellmare',
    'Tosu': 'Sagan Tosu',
    'Iwata': 'Jubilo Iwata',
    'Niigata': 'Albirex Niigata',
    'Sendai': 'Vegalta Sendai',
    'Oita': 'Oita Trinita',
    'Matsumoto': 'Matsumoto Yamaga',
    'Matsumoto Yamaga FC': 'Matsumoto Yamaga',
    'Tokushima': 'Tokushima Vortis',
}

def _v72_canon_team(name):
    if pd.isna(name):
        return ""
    s = str(name).strip()
    return V72_TEAM_ALIAS.get(s, s)

def normalize_any_team(raw_name):
    s = unicodedata.normalize('NFKC', str(raw_name)).strip()
    if s in team_alias_map:
        return team_alias_map[s]
    if s in en_to_ja:
        return s
    s_nospace = re.sub(r'\s+', '', s)
    if s_nospace in ja_official_to_en:
        return ja_official_to_en[s_nospace]
    for k, v in sorted(ja_official_to_en.items(), key=lambda x: len(x[0]), reverse=True):
        if k in s_nospace:
            return v
    for en_k in en_to_ja:
        if en_k.lower() == s.lower():
            return en_k
    return None

def normalize_ja_team(raw_name):
    return normalize_any_team(raw_name)

def robust_date_parse(s):
    s1 = pd.to_datetime(s, format='%d/%m/%Y', errors='coerce')
    s2 = pd.to_datetime(s, format='%Y-%m-%d', errors='coerce')
    s3 = pd.to_datetime(s, format='%Y/%m/%d', errors='coerce')
    return s1.fillna(s2).fillna(s3).fillna(pd.to_datetime(s, errors='coerce'))

def clean_and_unify_teams(df, cols):
    if df.empty:
        return df
    for col in cols:
        if col in df.columns:
            df[col] = df[col].astype(str).str.replace(r'^[\s ]+|[\s ]+$', '', regex=True)
            df[col] = df[col].replace(team_alias_map)
    return df

def load_club_adjustments(filepath=CLUB_ADJUST_FILE):
    """2列CSV（Team,Score / -3〜+3）を読み込む。ヘッダーあり・なし両対応"""
    scores = {}
    if not os.path.exists(filepath):
        return scores
    try:
        try:
            raw_df = pd.read_csv(filepath, encoding='utf-8-sig', header=None)
        except Exception:
            raw_df = pd.read_csv(filepath, encoding='shift_jis', header=None)
        if raw_df.shape[1] < 2:
            print(f"⚠️ 『{filepath}』の列数が不足しているためスキップしました。")
            return scores
        for _, r in raw_df.iterrows():
            t_raw = str(r.iloc[0]).strip()
            v_raw = pd.to_numeric(r.iloc[1], errors='coerce')
            if pd.isna(v_raw):
                continue  # ヘッダー行などは自動スキップ
            en_name = normalize_any_team(t_raw)
            if en_name:
                scores[en_name] = float(np.clip(float(v_raw), -3.0, 3.0))
        non_zero = sum(1 for v in scores.values() if abs(v) > 1e-9)
        if non_zero > 0:
            print(f"📋 『{filepath}』からクラブ補正を読み込みました（非ゼロ: {non_zero}クラブ / 基準日: {MODEL_PARAMS['club_adjust_base_date']}）。")
        else:
            print(f"📋 『{filepath}』を読み込みましたが、全クラブ 0 のため補正は実質オフです。")
    except Exception as e:
        print(f"⚠️ 『{filepath}』の読み込みに失敗したため補正なしで続行します: {e}")
    return scores

# --- X OAuth 2.0 ＆ GitHub Secret 自動更新ヘルパー（将来オンに戻すとき用に保持） ---
def update_github_secret(secret_name, secret_value, gh_pat):
    try:
        from nacl import encoding, public
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "PyNaCl"])
        from nacl import encoding, public

    repo = os.environ.get("GITHUB_REPOSITORY", "").strip()
    if not repo or not gh_pat:
        raise RuntimeError("GITHUB_REPOSITORY または GH_SECRETS_TOKEN が未設定です。")

    headers = {
        "Authorization": f"Bearer {gh_pat}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28"
    }
    pk_res = requests.get(
        f"https://api.github.com/repos/{repo}/actions/secrets/public-key",
        headers=headers,
        timeout=20
    )
    pk_res.raise_for_status()
    pk_data = pk_res.json()

    public_key = public.PublicKey(pk_data["key"].encode("utf-8"), encoding.Base64Encoder())
    sealed_box = public.SealedBox(public_key)
    encrypted = base64.b64encode(sealed_box.encrypt(secret_value.encode("utf-8"))).decode("utf-8")

    put_res = requests.put(
        f"https://api.github.com/repos/{repo}/actions/secrets/{secret_name}",
        headers=headers,
        json={"encrypted_value": encrypted, "key_id": pk_data["key_id"]},
        timeout=20
    )
    put_res.raise_for_status()
    print(f"🔐 GitHub Secret『{secret_name}』を新しいリフレッシュトークンで自動更新しました。")

def refresh_x_oauth2_token(client_id, client_secret, refresh_token):
    res = requests.post(
        "https://api.x.com/2/oauth2/token",
        auth=(client_id, client_secret),
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        data={
            "grant_type": "refresh_token",
            "refresh_token": refresh_token
        },
        timeout=20
    )
    if res.status_code != 200:
        raise RuntimeError(f"トークン更新失敗 ({res.status_code}): {res.text}")
    body = res.json()
    access_token = body.get("access_token")
    new_refresh_token = body.get("refresh_token")
    scope = body.get("scope", "")
    if not access_token:
        raise RuntimeError(f"access_token がレスポンスに含まれていません: {body}")
    return access_token, new_refresh_token, scope

def upload_x_media_v2(access_token, file_path):
    headers = {"Authorization": f"Bearer {access_token}"}
    with open(file_path, "rb") as f:
        files = {"media": (os.path.basename(file_path), f, "image/png")}
        data = {"media_category": "tweet_image"}
        res = requests.post(
            "https://api.x.com/2/media/upload",
            headers=headers,
            files=files,
            data=data,
            timeout=30
        )
    if res.status_code not in (200, 201, 202):
        raise RuntimeError(f"画像アップロード失敗 ({res.status_code}): {res.text}")
    body = res.json()
    media_id = body.get("data", {}).get("id") or body.get("media_id_string")
    if not media_id:
        raise RuntimeError(f"media_id が取得できませんでした: {body}")
    return str(media_id)

# --- 1A. ネット上から最新の JPN.csv を自動ダウンロード ---
def fetch_latest_jpn():
    try:
        headers = {'User-Agent': 'Mozilla/5.0'}
        res = requests.get(JPN_URL, headers=headers, timeout=30)
        res.raise_for_status()
        with open('JPN.csv', 'wb') as f:
            f.write(res.content)
        print("🌐 最新の『JPN.csv』をネット上から自動取得しました。")
    except Exception as e:
        print(f"⚠️ JPN.csvのダウンロードに失敗したためローカル版を使用します: {e}")

# --- 1B. Jリーグ公式サイトから最新日程＆公式節番号を自動取得 ---
def fetch_latest_jleague_schedule():
    headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
    url_patterns = [
        "https://www.jleague.jp/match/section/j1/{round_num}/",
        f"https://www.jleague.jp/match/section/j1/{SEASON_START_YEAR}/{{round_num}}/",
    ]
    rows = []
    empty_streak = 0

    for r_num in range(1, 39):
        found_in_round = 0
        for pat in url_patterns:
            if found_in_round > 0:
                break
            url = pat.format(round_num=r_num)
            try:
                res = requests.get(url, headers=headers, timeout=12)
                if res.status_code != 200:
                    continue

                soup = BeautifulSoup(res.text, 'html.parser')
                current_date_str = None

                for elem in soup.find_all(['h4', 'h3', 'div', 'tr']):
                    if elem.name in ['h4', 'h3', 'div']:
                        classes = ' '.join(elem.get('class', []))
                        if any(k in classes for k in ['leftTitle', 'matchDate', 'date']) or elem.name in ['h4', 'h3']:
                            txt = unicodedata.normalize('NFKC', elem.get_text(" ", strip=True))
                            m_full = re.search(r'(20\d{2})[年/](\d{1,2})[月/](\d{1,2})', txt)
                            m_md = re.search(r'(\d{1,2})月(\d{1,2})日', txt)
                            if m_full:
                                current_date_str = f"{int(m_full.group(1)):04d}-{int(m_full.group(2)):02d}-{int(m_full.group(3)):02d}"
                            elif m_md:
                                mo, dy = int(m_md.group(1)), int(m_md.group(2))
                                yr = SEASON_START_YEAR if mo >= 8 else (SEASON_START_YEAR + 1)
                                current_date_str = f"{yr:04d}-{mo:02d}-{dy:02d}"

                    elif elem.name == 'tr' and current_date_str:
                        clubs = elem.find_all(class_=re.compile(r'clubName|teamName'))
                        if len(clubs) >= 2:
                            h_en = normalize_ja_team(clubs[0].get_text(strip=True))
                            a_en = normalize_ja_team(clubs[1].get_text(strip=True))
                            if h_en and a_en and h_en != a_en:
                                rows.append({
                                    'Round': r_num,
                                    'Date': current_date_str,
                                    'Home': h_en,
                                    'Away': a_en
                                })
                                found_in_round += 1
            except Exception:
                continue

        if found_in_round == 0:
            empty_streak += 1
            if empty_streak >= 5:
                break
        else:
            empty_streak = 0
        time.sleep(0.1)

    if len(rows) >= 20:
        df_new_sched = pd.DataFrame(rows).drop_duplicates(subset=['Round', 'Home', 'Away'])
        df_new_sched.to_csv('J1_Schedule_2026_27.csv', index=False, encoding='utf-8-sig')
        print(f"📅 Jリーグ公式日程から最新スケジュール（全{len(df_new_sched)}試合・公式Round列付き）を取得しました！")
        return True
    return False

fetch_latest_jpn()
fetched_from_web = fetch_latest_jleague_schedule()

def load_csv_safe(filename, required=True):
    if not os.path.exists(filename):
        if required:
            print(f"⚠️ エラー: {filename} が見つかりません。")
        return pd.DataFrame()
    try:
        return pd.read_csv(filename, encoding='utf-8-sig')
    except Exception:
        return pd.read_csv(filename, encoding='shift_jis')

def load_xga_detail_dict(path=XGA_DETAIL_FILE):
    """years.xGA_detail.csv を読み込み、Available_From <= 試合日 で安全に参照できる辞書を作る"""
    if not os.path.exists(path):
        print(f"ℹ️ 『{path}』が見つからないため、守備期待値(xGA_detail)特徴量は欠損(NaN)として続行します。")
        return {}
    df = load_csv_safe(path, required=False)
    if df.empty or 'Team' not in df.columns or 'Available_From' not in df.columns or 'xGA' not in df.columns:
        print(f"⚠️ 『{path}』の必須列（Team / Available_From / xGA）が不足しているためスキップします。")
        return {}
    df['Team_Key'] = df['Team'].apply(_v72_canon_team)
    df['Available_From_DT'] = robust_date_parse(df['Available_From'])
    for col in ['xGA', 'GA', 'xGA_Diff', 'Is_Split_League']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        else:
            df[col] = np.nan
    df = df.dropna(subset=['Available_From_DT', 'xGA']).sort_values('Available_From_DT')
    out = {}
    for t_key, grp in df.groupby('Team_Key'):
        out[t_key] = grp[['Available_From_DT', 'xGA', 'GA', 'xGA_Diff', 'Is_Split_League']].to_dict('records')
    print(f"✅ 『{path}』読み込み完了（{len(df)}行 / {len(out)}クラブ・Rank列は不使用）")
    return out

def load_mv_dict(path=MV_FILE):
    """years.MV.csv を読み込み、試合年以前（最大1年遡り）の市場価値スナップショット辞書を作る"""
    if not os.path.exists(path):
        print(f"ℹ️ 『{path}』が見つからないため、市場価値(MV)特徴量は欠損(NaN)として続行します。")
        return {}
    df = load_csv_safe(path, required=False)
    if df.empty or 'Team' not in df.columns or 'Year' not in df.columns or 'AvgMV_Z' not in df.columns:
        print(f"⚠️ 『{path}』の必須列（Team / Year / AvgMV_Z）が不足しているためスキップします。")
        return {}
    df['Year'] = pd.to_numeric(df['Year'], errors='coerce')
    df['Team_Key'] = df['Team'].apply(_v72_canon_team)
    for col in ['AvgMV_Z', 'TotMV_Z', 'AvgMV_Ratio', 'TotMV_Ratio', 'AvgAge', 'ForeignRatio']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        else:
            df[col] = np.nan
    df = df.dropna(subset=['Year']).sort_values('Year')
    out = {}
    for t_key, grp in df.groupby('Team_Key'):
        out[t_key] = grp[['Year', 'AvgMV_Z', 'TotMV_Z', 'AvgMV_Ratio', 'TotMV_Ratio', 'AvgAge', 'ForeignRatio']].to_dict('records')
    print(f"✅ 『{path}』読み込み完了（{len(df)}行 / {len(out)}クラブ）")
    return out

def get_hist_xga_feats(xga_dict, team_name, match_date):
    """match_date 時点で参照可能な最新シーズンの (xGA, xGA_Diff) を返す。なければ (NaN, NaN)。"""
    recs = xga_dict.get(_v72_canon_team(team_name))
    if not recs or pd.isna(match_date):
        return np.nan, np.nan
    md = pd.Timestamp(match_date)
    best = None
    for r in recs:
        if r['Available_From_DT'] <= md:
            best = r
        else:
            break
    if best is None:
        return np.nan, np.nan
    xga_v = float(best['xGA']) if pd.notna(best['xGA']) else np.nan
    diff_v = float(best['xGA_Diff']) if pd.notna(best['xGA_Diff']) else np.nan
    return xga_v, diff_v

def get_mv_feat(mv_dict, team_name, match_date, col='AvgMV_Z', max_lookback_years=1):
    """match_date の年以前で直近（最大 max_lookback_years 年前まで）の市場価値指標を返す。"""
    recs = mv_dict.get(_v72_canon_team(team_name))
    if not recs or pd.isna(match_date):
        return np.nan
    target_y = pd.Timestamp(match_date).year
    best = None
    for r in recs:
        y = int(r['Year'])
        if y <= target_y and (target_y - y) <= max_lookback_years:
            best = r
    return float(best[col]) if (best is not None and pd.notna(best[col])) else np.nan

df_master = clean_and_unify_teams(load_csv_safe('JPN.csv'), ['Home', 'Away'])
df_schedule = clean_and_unify_teams(load_csv_safe('J1_Schedule_2026_27.csv'), ['Home', 'Away'])
df_hist_xg = clean_and_unify_teams(load_csv_safe('years.xG.csv', required=False), ['Team'])
xga_detail_dict = load_xga_detail_dict(XGA_DETAIL_FILE)
mv_dict = load_mv_dict(MV_FILE)
club_adj_scores = load_club_adjustments()

def compute_v72_pair_features(home_team, away_team, match_date):
    """学習(セクション3)と予測(セクション4)で共通に使う守備期待値・市場価値の8特徴量"""
    h_xga, h_xga_diff = get_hist_xga_feats(xga_detail_dict, home_team, match_date)
    a_xga, a_xga_diff = get_hist_xga_feats(xga_detail_dict, away_team, match_date)
    hist_xga_match_diff = (a_xga - h_xga) if (np.isfinite(h_xga) and np.isfinite(a_xga)) else np.nan

    h_mv_z = get_mv_feat(mv_dict, home_team, match_date, col='AvgMV_Z', max_lookback_years=1)
    a_mv_z = get_mv_feat(mv_dict, away_team, match_date, col='AvgMV_Z', max_lookback_years=1)
    mv_z_diff = (h_mv_z - a_mv_z) if (np.isfinite(h_mv_z) and np.isfinite(a_mv_z)) else np.nan

    return {
        'Home_Hist_xGA': h_xga,
        'Away_Hist_xGA': a_xga,
        'Hist_xGA_MatchDiff': hist_xga_match_diff,
        'Home_Hist_xGA_Diff': h_xga_diff,
        'Away_Hist_xGA_Diff': a_xga_diff,
        'Home_MV_Z': h_mv_z,
        'Away_MV_Z': a_mv_z,
        'MV_Z_Diff': mv_z_diff,
    }

if df_master.empty or df_schedule.empty:
    raise SystemExit("必須ファイル（JPN.csv または J1_Schedule_2026_27.csv）がありません。")

# --- 2. データの前処理 ＆ Round列の維持・自動補完 ---
df_master['Date_parsed'] = robust_date_parse(df_master['Date'])
df_schedule['Date_parsed'] = robust_date_parse(df_schedule['Date'])

df_train = df_master.dropna(subset=['Date_parsed', 'HG', 'AG', 'Home', 'Away']).sort_values('Date_parsed').reset_index(drop=True)
df_sched_valid = df_schedule.dropna(subset=['Date_parsed', 'Home', 'Away']).sort_values('Date_parsed').reset_index(drop=True)

if 'Round' in df_sched_valid.columns and not pd.to_numeric(df_sched_valid['Round'], errors='coerce').isna().any():
    df_sched_valid['Round_Num'] = pd.to_numeric(df_sched_valid['Round'], errors='coerce').astype(int)
else:
    season_cutoff = pd.Timestamp(f"{SEASON_START_YEAR}-07-15")
    df_past_s = df_train[df_train['Date_parsed'] >= season_cutoff][['Date_parsed', 'Home', 'Away']].copy()
    df_past_s['Home'] = df_past_s['Home'].astype(str)
    df_past_s['Away'] = df_past_s['Away'].astype(str)

    df_fut_s = df_sched_valid[['Date_parsed', 'Home', 'Away']].copy()
    df_fut_s['Home'] = df_fut_s['Home'].astype(str)
    df_fut_s['Away'] = df_fut_s['Away'].astype(str)

    df_timeline = pd.concat([df_past_s, df_fut_s], ignore_index=True)
    df_timeline = df_timeline.drop_duplicates(subset=['Home', 'Away'], keep='first').sort_values('Date_parsed').reset_index(drop=True)

    df_timeline['gap'] = df_timeline['Date_parsed'].diff().dt.days.fillna(0)
    df_timeline['block_id'] = (df_timeline['gap'] >= 3).cumsum()

    block_stats = df_timeline.groupby('block_id').agg(
        start_date=('Date_parsed', 'min'),
        count=('Home', 'count')
    ).reset_index()

    reg_blocks = block_stats[block_stats['count'] >= 5].copy().reset_index(drop=True)
    anchor_dt = pd.to_datetime("2026-12-12")
    anchor_pos = (reg_blocks['start_date'] - anchor_dt).abs().idxmin()
    reg_blocks['assigned_round'] = 19 + (reg_blocks.index - anchor_pos)

    block_to_round = dict(zip(reg_blocks['block_id'], reg_blocks['assigned_round']))
    round_match_counts = dict(zip(reg_blocks['assigned_round'], reg_blocks['count']))

    irr_blocks = block_stats[block_stats['count'] < 5].copy()
    for _, ib in irr_blocks.iterrows():
        bid = ib['block_id']
        icnt = ib['count']
        prior_regs = reg_blocks[reg_blocks['block_id'] < bid]
        matched_r = None
        for r_cand in prior_regs['assigned_round']:
            if round_match_counts.get(r_cand, 10) + icnt <= 10:
                matched_r = int(r_cand)
                round_match_counts[matched_r] = round_match_counts.get(matched_r, 0) + icnt
                break
        if matched_r is None and not prior_regs.empty:
            matched_r = int(prior_regs['assigned_round'].iloc[-1])
        elif matched_r is None:
            matched_r = 1
        block_to_round[bid] = matched_r

    df_timeline['Auto_Round'] = df_timeline['block_id'].map(block_to_round).astype(int)
    pair_to_round = dict(zip(df_timeline['Home'] + "_" + df_timeline['Away'], df_timeline['Auto_Round']))

    sched_pairs_series = df_sched_valid['Home'].astype(str) + "_" + df_sched_valid['Away'].astype(str)
    df_sched_valid['Round_Num'] = sched_pairs_series.map(pair_to_round).fillna(19).astype(int)

    df_save_sched = pd.DataFrame({
        'Round': df_sched_valid['Round_Num'],
        'Date': df_sched_valid['Date_parsed'].dt.strftime('%Y-%m-%d'),
        'Home': df_sched_valid['Home'].astype(str),
        'Away': df_sched_valid['Away'].astype(str)
    })
    df_save_sched.to_csv('J1_Schedule_2026_27.csv', index=False, encoding='utf-8-sig')
    print("✨ 全試合の節番号を自動計算し、『J1_Schedule_2026_27.csv』にRound列を保存しました！")

# 長期xG辞書
hist_xg_dict = {}
if not df_hist_xg.empty:
    col_xg = 'Weighted_xG' if 'Weighted_xG' in df_hist_xg.columns else ('Average_xG' if 'Average_xG' in df_hist_xg.columns else None)
    if col_xg:
        hist_xg_dict = dict(zip(df_hist_xg['Team'], df_hist_xg[col_xg]))

# 疲労度（中〇日）計算
df_all = pd.concat([df_master[['Date_parsed', 'Home', 'Away']], df_sched_valid[['Date_parsed', 'Home', 'Away']]])
df_team_dates = pd.concat([
    df_all[['Date_parsed', 'Home']].rename(columns={'Home': 'Team'}),
    df_all[['Date_parsed', 'Away']].rename(columns={'Away': 'Team'})
]).dropna().sort_values(['Team', 'Date_parsed']).drop_duplicates()
df_team_dates['Prev_Date'] = df_team_dates.groupby('Team')['Date_parsed'].shift(1)
df_team_dates['Rest_Days'] = (df_team_dates['Date_parsed'] - df_team_dates['Prev_Date']).dt.days.fillna(7).clip(upper=30)
rest_lookup = dict(zip(zip(df_team_dates['Team'], df_team_dates['Date_parsed']), df_team_dates['Rest_Days']))

# クラブ補正の減衰基準日以降におけるチーム別消化試合数カウント用
club_adj_base_dt = pd.to_datetime(MODEL_PARAMS["club_adjust_base_date"], errors='coerce')
def count_played_since(team, before_date, base_date):
    if pd.isna(base_date) or before_date < base_date:
        return 0
    sub = df_train[(df_train['Date_parsed'] >= base_date) & (df_train['Date_parsed'] < before_date)]
    if sub.empty:
        return 0
    return int(((sub['Home'].astype(str) == team) | (sub['Away'].astype(str) == team)).sum())

# --- 3. 時系列特徴量エンジニアリング（動的Eloレーティング ＋ リークなし直近成績） ---
league_avg_hg = df_train['HG'].mean() if df_train['HG'].mean() > 0 else 1.35
league_avg_ag = df_train['AG'].mean() if df_train['AG'].mean() > 0 else 1.15

ELO_K = float(MODEL_PARAMS["elo_k"])
ELO_HFA = float(MODEL_PARAMS["elo_hfa"])
ELO_REVERT_KEEP = float(MODEL_PARAMS["elo_revert_keep"])
DECAY_RATE = float(MODEL_PARAMS["decay_rate"])

elo_ratings = {}
elo_last_diff = {}
team_recent_history = {}
prev_match_date = None
feature_rows = []

for idx, row in df_train.iterrows():
    h = str(row['Home'])
    a = str(row['Away'])
    dt = row['Date_parsed']
    hg = float(row['HG'])
    ag = float(row['AG'])

    if prev_match_date is not None and (dt - prev_match_date).days >= 30:
        for t in elo_ratings:
            elo_ratings[t] = ELO_REVERT_KEEP * elo_ratings[t] + (1.0 - ELO_REVERT_KEEP) * 1500.0
    prev_match_date = dt

    h_elo = elo_ratings.get(h, 1500.0)
    a_elo = elo_ratings.get(a, 1500.0)

    h_hist = team_recent_history.get(h, [])[-5:]
    a_hist = team_recent_history.get(a, [])[-5:]

    h_gf5 = np.mean([x[0] for x in h_hist]) if h_hist else league_avg_hg
    h_ga5 = np.mean([x[1] for x in h_hist]) if h_hist else league_avg_ag
    h_pts5 = np.mean([x[2] for x in h_hist]) if h_hist else 1.35

    a_gf5 = np.mean([x[0] for x in a_hist]) if a_hist else league_avg_ag
    a_ga5 = np.mean([x[1] for x in a_hist]) if a_hist else league_avg_hg
    a_pts5 = np.mean([x[2] for x in a_hist]) if a_hist else 1.35

    h_rest = rest_lookup.get((h, dt), 7.0)
    a_rest = rest_lookup.get((a, dt), 7.0)

    f_row = {
        'Home_Elo': h_elo,
        'Away_Elo': a_elo,
        'Elo_Diff': h_elo - a_elo,
        'Home_Hist_xG': hist_xg_dict.get(h, 1.3),
        'Away_Hist_xG': hist_xg_dict.get(a, 1.3),
        'Home_GF5': h_gf5,
        'Home_GA5': h_ga5,
        'Home_Pts5': h_pts5,
        'Away_GF5': a_gf5,
        'Away_GA5': a_ga5,
        'Away_Pts5': a_pts5,
        'Home_Rest': h_rest,
        'Away_Rest': a_rest,
        'Rest_Diff': h_rest - a_rest
    }
    f_row.update(compute_v72_pair_features(h, a, dt))
    feature_rows.append(f_row)

    exp_h = 1.0 / (1.0 + 10.0 ** ((a_elo - (h_elo + ELO_HFA)) / 400.0))
    act_h = 1.0 if hg > ag else (0.5 if hg == ag else 0.0)
    goal_diff = abs(hg - ag)
    mov_mult = np.log(goal_diff + 1.0) * 0.7 + 1.0
    k_factor = ELO_K * mov_mult

    new_h_elo = h_elo + k_factor * (act_h - exp_h)
    new_a_elo = a_elo + k_factor * ((1.0 - act_h) - (1.0 - exp_h))
    elo_last_diff[h] = new_h_elo - h_elo
    elo_last_diff[a] = new_a_elo - a_elo
    elo_ratings[h] = new_h_elo
    elo_ratings[a] = new_a_elo

    h_pts = 3.0 if hg > ag else (1.0 if hg == ag else 0.0)
    a_pts = 3.0 if ag > hg else (1.0 if hg == ag else 0.0)
    team_recent_history.setdefault(h, []).append((hg, ag, h_pts, True))
    team_recent_history.setdefault(a, []).append((ag, hg, a_pts, False))

df_feat = pd.DataFrame(feature_rows)
df_train = pd.concat([df_train, df_feat], axis=1)
# 2020年以降の xGA_detail / MV マッチ率をログ表示（表記ゆれ・抜け漏れ確認用）
if xga_detail_dict or mv_dict:
    recent_chk = df_train[df_train['Date_parsed'] >= pd.Timestamp('2020-01-01')]
    if not recent_chk.empty:
        total_slots = len(recent_chk) * 2
        cov_xga = int(recent_chk['Home_Hist_xGA'].notna().sum() + recent_chk['Away_Hist_xGA'].notna().sum())
        cov_mv = int(recent_chk['Home_MV_Z'].notna().sum() + recent_chk['Away_MV_Z'].notna().sum())
        print(f"📊 特徴量カバレッジ(2020年〜): xGA_detail={cov_xga}/{total_slots} ({cov_xga/total_slots*100:.1f}%) / MV={cov_mv}/{total_slots} ({cov_mv/total_slots*100:.1f}%)")
        if xga_detail_dict:
            miss_h = recent_chk.loc[recent_chk['Home_Hist_xGA'].isna(), 'Home'].astype(str)
            miss_a = recent_chk.loc[recent_chk['Away_Hist_xGA'].isna(), 'Away'].astype(str)
            miss_xga = sorted(set(miss_h) | set(miss_a))
            if miss_xga:
                print(f"   ℹ️ xGA_detail未一致(昇格初年度など前シーズン値なし含む): {miss_xga[:15]}")
        if mv_dict:
            miss_mh = recent_chk.loc[recent_chk['Home_MV_Z'].isna(), 'Home'].astype(str)
            miss_ma = recent_chk.loc[recent_chk['Away_MV_Z'].isna(), 'Away'].astype(str)
            miss_mv = sorted(set(miss_mh) | set(miss_ma))
            if miss_mv:
                print(f"   ℹ️ MV未一致: {miss_mv[:15]}")
latest_date = df_train['Date_parsed'].max()
df_train['Days_Ago'] = (latest_date - df_train['Date_parsed']).dt.days
df_train['Weight'] = np.exp(-DECAY_RATE * df_train['Days_Ago'])

df_train['Home_cat'] = df_train['Home'].astype('category')
df_train['Away_cat'] = df_train['Away'].astype('category')

FEATURE_COLS = [
    'Home_cat', 'Away_cat',
    'Home_Elo', 'Away_Elo', 'Elo_Diff',
    'Home_Hist_xG', 'Away_Hist_xG',
    'Home_Hist_xGA', 'Away_Hist_xGA', 'Hist_xGA_MatchDiff',
    'Home_Hist_xGA_Diff', 'Away_Hist_xGA_Diff',
    'Home_MV_Z', 'Away_MV_Z', 'MV_Z_Diff',
    'Home_GF5', 'Home_GA5', 'Home_Pts5',
    'Away_GF5', 'Away_GA5', 'Away_Pts5',
    'Home_Rest', 'Away_Rest', 'Rest_Diff'
]
lgb_params = {
    'objective': 'poisson',
    'learning_rate': 0.035,
    'num_leaves': 12,
    'min_child_samples': 25,
    'subsample_for_bin': 500,
    'colsample_bytree': 0.85,
    'subsample': 0.85,
    'reg_alpha': 1.0,
    'reg_lambda': 2.0,
    'n_estimators': 120,
    'verbose': -1,
    'random_state': 42
}

model_home = lgb.LGBMRegressor(**lgb_params).fit(df_train[FEATURE_COLS], df_train['HG'], sample_weight=df_train['Weight'])
model_away = lgb.LGBMRegressor(**lgb_params).fit(df_train[FEATURE_COLS], df_train['AG'], sample_weight=df_train['Weight'])

# --- 4. 予測エンジン（パラメータ一元化 ＋ Elo空白回帰整合 ＋ クラブ補正CSV） ---
def compute_score_and_outcome_probs(lambda_home, lambda_away, mp=None):
    p_cfg = mp if mp is not None else MODEL_PARAMS
    draw_boost = float(p_cfg["draw_boost"])
    rho = float(p_cfg["dc_rho"])
    blowout_mult = float(p_cfg["blowout_mult"])
    alpha = float(p_cfg["nb_alpha"])

    closeness = max(0.0, 1.0 - (abs(lambda_home - lambda_away) / 0.34))
    low_score_factor = 1.15 if (lambda_home + lambda_away) <= 2.35 else (1.05 if (lambda_home + lambda_away) <= 2.75 else 1.00)

    use_nb = alpha >= 1e-4
    if use_nb:
        n_h, p_h = 1.0 / alpha, 1.0 / (1.0 + alpha * lambda_home)
        n_a, p_a = 1.0 / alpha, 1.0 / (1.0 + alpha * lambda_away)

    probs_arr = np.zeros(64)
    score_probs = {}
    idx = 0
    for hg in range(8):
        for ag in range(8):
            if use_nb:
                prob = nbinom.pmf(hg, n_h, p_h) * nbinom.pmf(ag, n_a, p_a)
            else:
                prob = poisson.pmf(hg, lambda_home) * poisson.pmf(ag, lambda_away)

            if hg == 0 and ag == 0:
                prob *= max(0.0, 1.0 - lambda_home * lambda_away * rho)
            elif hg == 0 and ag == 1:
                prob *= max(0.0, 1.0 + lambda_home * rho)
            elif hg == 1 and ag == 0:
                prob *= max(0.0, 1.0 + lambda_away * rho)
            elif hg == 1 and ag == 1:
                prob *= max(0.0, 1.0 - rho)

            if hg == ag and closeness > 0 and draw_boost > 0:
                prob *= (1.0 + (draw_boost * closeness * low_score_factor)) if hg <= 2 else (1.0 + (draw_boost * 0.5) * closeness)

            if blowout_mult != 1.0:
                if lambda_home >= lambda_away * 1.45 and hg >= ag + 2:
                    prob *= blowout_mult
                elif lambda_away >= lambda_home * 1.45 and ag >= hg + 2:
                    prob *= blowout_mult

            probs_arr[idx] = prob
            score_probs[f'{hg}-{ag}'] = prob
            idx += 1

    total_p = probs_arr.sum()
    if total_p <= 0 or not np.isfinite(total_p):
        probs_arr[:] = 1.0 / 64.0
        total_p = 1.0
    probs_arr /= total_p

    win_p, draw_p, lose_p = 0.0, 0.0, 0.0
    for k in score_probs:
        score_probs[k] = (score_probs[k] / total_p) * 100.0
        hg, ag = map(int, k.split('-'))
        if hg > ag:
            win_p += score_probs[k]
        elif hg == ag:
            draw_p += score_probs[k]
        else:
            lose_p += score_probs[k]

    return win_p, draw_p, lose_p, score_probs, probs_arr
    _fallback_warned = set()

def predict_match_full(home_team, away_team, match_date, elo_dict=None):
    use_elo = elo_dict if elo_dict is not None else apply_elo_regression(elo_ratings, latest_date, match_date, ELO_REVERT_KEEP)
    h_elo = use_elo.get(home_team, 1500.0)
    a_elo = use_elo.get(away_team, 1500.0)

    h_hist = team_recent_history.get(home_team, [])[-5:]
    a_hist = team_recent_history.get(away_team, [])[-5:]

    h_gf5 = np.mean([x[0] for x in h_hist]) if h_hist else league_avg_hg
    h_ga5 = np.mean([x[1] for x in h_hist]) if h_hist else league_avg_ag
    h_pts5 = np.mean([x[2] for x in h_hist]) if h_hist else 1.35

    a_gf5 = np.mean([x[0] for x in a_hist]) if a_hist else league_avg_ag
    a_ga5 = np.mean([x[1] for x in a_hist]) if a_hist else league_avg_hg
    a_pts5 = np.mean([x[2] for x in a_hist]) if a_hist else 1.35

    h_rest = rest_lookup.get((home_team, match_date), 7.0)
    a_rest = rest_lookup.get((away_team, match_date), 7.0)

    pred_row = {
        'Home_cat': home_team,
        'Away_cat': away_team,
        'Home_Elo': h_elo,
        'Away_Elo': a_elo,
        'Elo_Diff': h_elo - a_elo,
        'Home_Hist_xG': hist_xg_dict.get(home_team, 1.3),
        'Away_Hist_xG': hist_xg_dict.get(away_team, 1.3),
        'Home_GF5': h_gf5,
        'Home_GA5': h_ga5,
        'Home_Pts5': h_pts5,
        'Away_GF5': a_gf5,
        'Away_GA5': a_ga5,
        'Away_Pts5': a_pts5,
        'Home_Rest': h_rest,
        'Away_Rest': a_rest,
        'Rest_Diff': h_rest - a_rest
    }
    pred_row.update(compute_v72_pair_features(home_team, away_team, match_date))
    X_pred = pd.DataFrame([pred_row])[FEATURE_COLS]
    X_pred['Home_cat'] = pd.Categorical(X_pred['Home_cat'], categories=df_train['Home_cat'].cat.categories)
    X_pred['Away_cat'] = pd.Categorical(X_pred['Away_cat'], categories=df_train['Away_cat'].cat.categories)
    if X_pred['Home_cat'].isna().any() or X_pred['Away_cat'].isna().any():
        u_key = f"unk_cat:{home_team}:{away_team}"
        if u_key not in _fallback_warned:
            _fallback_warned.add(u_key)
            print(f"⚠️ 学習データ未登録クラブを検知（カテゴリNaNで予測継続）: {home_team} vs {away_team}")
    try:
        lambda_home = float(model_home.predict(X_pred)[0])
        lambda_away = float(model_away.predict(X_pred)[0])
    except Exception as e:
        f_key = f"pred_err:{home_team}:{away_team}"
        if f_key not in _fallback_warned:
            _fallback_warned.add(f_key)
            print(f"⚠️ 予測フォールバック発動 ({home_team} vs {away_team}): {type(e).__name__}: {e}")
        lambda_home, lambda_away = 1.35, 1.15
        
    # ELO二重カウント制御（model_params.json で 0.0 にすれば完全オフ）
    elo_edge_w = float(MODEL_PARAMS["elo_edge_weight"])
    if elo_edge_w != 0.0:
        elo_edge = np.clip((h_elo - a_elo) / 800.0, -0.22, 0.22)
        lambda_home = max(0.15, lambda_home * (1.0 + elo_edge * elo_edge_w))
        lambda_away = max(0.15, lambda_away * (1.0 - elo_edge * elo_edge_w))

    # 冬の移籍・監督交代・調子補正CSV（club_adjustments.csv / 自動フェードアウト）
    if club_adj_scores:
        fade_n = float(MODEL_PARAMS["club_adjust_fade_matches"])
        unit_w = float(MODEL_PARAMS["club_adjust_unit_weight"])
        if fade_n > 0 and unit_w > 0:
            played_h = count_played_since(home_team, match_date, club_adj_base_dt)
            played_a = count_played_since(away_team, match_date, club_adj_base_dt)
            fade_h = max(0.0, 1.0 - (played_h / fade_n))
            fade_a = max(0.0, 1.0 - (played_a / fade_n))
            eff_h = club_adj_scores.get(home_team, 0.0) * fade_h
            eff_a = club_adj_scores.get(away_team, 0.0) * fade_a
            if abs(eff_h) > 1e-9 or abs(eff_a) > 1e-9:
                lambda_home = max(0.15, lambda_home * float(np.exp(unit_w * (eff_h - 0.5 * eff_a))))
                lambda_away = max(0.15, lambda_away * float(np.exp(unit_w * (eff_a - 0.5 * eff_h))))

    win_p, draw_p, lose_p, score_probs, probs_arr = compute_score_and_outcome_probs(lambda_home, lambda_away)
    win_i, draw_i, lose_i = round_to_100([win_p, draw_p, lose_p])

    sorted_outcomes = sorted([win_p, draw_p, lose_p], reverse=True)
    top_p = sorted_outcomes[0]
    margin = sorted_outcomes[0] - sorted_outcomes[1]
    if top_p >= 54.0 and margin >= 24.0:
        conf_rank = "S"
    elif top_p >= 44.0 and margin >= 13.0:
        conf_rank = "A"
    else:
        conf_rank = "B"

    top3 = sorted(score_probs.items(), key=lambda x: x[1], reverse=True)[:3]
    return {
        'home_en': home_team,
        'away_en': away_team,
        'match': f"{en_to_ja.get(home_team, home_team)} vs {en_to_ja.get(away_team, away_team)}",
        'win': win_p,
        'draw': draw_p,
        'lose': lose_p,
        'win_i': win_i,
        'draw_i': draw_i,
        'lose_i': lose_i,
        'top_prob': round(top_p, 1),
        'conf': conf_rank,
        'elo_h': round(h_elo),
        'elo_a': round(a_elo),
        'exp_goals': lambda_home + lambda_away,
        'top3': top3,
        'top_score': top3[0][0] if top3 else "",
        'score_text': ', '.join([f"{k}({round(v)}%)" for k, v in top3]),
        'probs_arr': probs_arr
    }

# --- 5. 状態管理ファイルの読み込み ---
state_file = 'auto_state.json'
if os.path.exists(state_file):
    with open(state_file, 'r', encoding='utf-8') as f:
        state = json.load(f)
else:
    state = {}

state.setdefault('notified_matches', [])
state.setdefault('discord_notified_matches', [])
state.setdefault('x_notified_matches', [])
state.setdefault('saved_matches', {})
state.setdefault('break_post_history', {'sent_dates': [], 'next_idx': 0})

# --- 6. 過去配信試合の結果反映チェック ＆ 累計・自信度別(S/A/B)正答率集計 ---
acc_file = 'round_accuracy_log.csv'
df_acc = load_csv_safe(acc_file, required=False) if os.path.exists(acc_file) else pd.DataFrame(columns=['節番号', '節', '勝敗正答率(%)', '記録日'])

# 初回導入時に既存の過去節レビューが一斉送信されないよう初期化
had_reviewed_key = 'reviewed_rounds' in state
had_line_reviewed_key = 'line_reviewed_rounds' in state
state.setdefault('reviewed_rounds', [])
state.setdefault('line_reviewed_rounds', [])

if (not had_reviewed_key or not had_line_reviewed_key) and not df_acc.empty and '節番号' in df_acc.columns:
    existing_r_nums = pd.to_numeric(df_acc['節番号'], errors='coerce').dropna().astype(int).unique().tolist()
    if not had_reviewed_key:
        state['reviewed_rounds'] = sorted(list(set(existing_r_nums)))
    if not had_line_reviewed_key:
        state['line_reviewed_rounds'] = sorted(list(set(existing_r_nums)))

reviewed_rounds_set = set(int(x) for x in state['reviewed_rounds'])
line_reviewed_rounds_set = set(int(x) for x in state['line_reviewed_rounds'])

round_eval_stats = {}
round_eval_items = {}
round_match_records = {}
saved_round_counts = {}
saved_round_last_date = {}
conf_stats = {k: {'hits': 0, 'completed': 0} for k in ('S', 'A', 'B')}
total_hits = 0
total_completed = 0

CONF_RANK_ORDER = {'S': 3, 'A': 2, 'B': 1}
RES_JA_MAP = {'H': 'ホーム勝', 'D': '引分', 'A': 'アウェイ勝'}

for m_key, info in state['saved_matches'].items():
    r_num = int(info['round_num'])
    p_date = pd.to_datetime(info['date'])
    saved_round_counts[r_num] = saved_round_counts.get(r_num, 0) + 1
    if r_num not in saved_round_last_date or p_date > saved_round_last_date[r_num]:
        saved_round_last_date[r_num] = p_date

    cand = df_train[(df_train['Home'].astype(str) == info['home_en']) & (df_train['Away'].astype(str) == info['away_en'])].copy()
    if not cand.empty:
        cand['diff'] = (cand['Date_parsed'] - p_date).abs().dt.days
        matched = cand[cand['diff'] <= 3]
        if not matched.empty:
            actual = matched.iloc[0]
            hg_act = int(actual['HG'])
            ag_act = int(actual['AG'])
            act_res = 'H' if hg_act > ag_act else ('D' if hg_act == ag_act else 'A')
            pred_res = str(info.get('pred_res', 'H'))
            is_hit = 1 if act_res == pred_res else 0
            conf_val = str(info.get('conf', 'B'))
            if conf_val not in conf_stats:
                conf_val = 'B'

            round_eval_stats.setdefault(r_num, {'hits': 0, 'completed': 0})
            round_eval_stats[r_num]['hits'] += is_hit
            round_eval_stats[r_num]['completed'] += 1
            round_eval_items.setdefault(r_num, []).append((conf_val, is_hit))

            top_prob_val = info.get('top_prob')
            if top_prob_val is None:
                prob_cands = [info.get('win_i'), info.get('draw_i'), info.get('lose_i')]
                prob_cands = [float(x) for x in prob_cands if x is not None]
                top_prob_val = max(prob_cands) if prob_cands else None
            else:
                top_prob_val = float(top_prob_val)

            round_match_records.setdefault(r_num, []).append({
                'date': p_date.strftime('%Y-%m-%d'),
                'match': info.get('match', f"{en_to_ja.get(info['home_en'], info['home_en'])} vs {en_to_ja.get(info['away_en'], info['away_en'])}"),
                'home_short': en_to_short.get(info['home_en'], info['home_en']),
                'away_short': en_to_short.get(info['away_en'], info['away_en']),
                'pred_res': pred_res,
                'pred_label': RES_JA_MAP.get(pred_res, pred_res),
                'act_score': f"{hg_act}-{ag_act}",
                'act_res': act_res,
                'conf': conf_val,
                'top_prob': top_prob_val,
                'is_hit': bool(is_hit),
            })

# 6試合以上完了した節のみを通算・自信度別集計の対象にする（5試合以下は除外）
valid_acc_rounds = {
    r for r, st in round_eval_stats.items()
    if st['completed'] >= MIN_MATCHES_FOR_ROUND_ACC
}
excluded_acc_rounds = sorted(set(round_eval_stats.keys()) - valid_acc_rounds)
if excluded_acc_rounds:
    ex_detail = ", ".join([f"第{r}節({round_eval_stats[r]['completed']}試合)" for r in excluded_acc_rounds])
    print(f"ℹ️ 通算正答率の対象外（{MIN_MATCHES_FOR_ROUND_ACC - 1}試合以下）: {ex_detail}")

for r_num in sorted(valid_acc_rounds):
    for conf_val, is_hit in round_eval_items.get(r_num, []):
        conf_stats[conf_val]['hits'] += is_hit
        conf_stats[conf_val]['completed'] += 1
        total_hits += is_hit
        total_completed += 1

by_confidence = {}
for k in ('S', 'A', 'B'):
    c_h = conf_stats[k]['hits']
    c_n = conf_stats[k]['completed']
    by_confidence[k] = {
        'hits': c_h,
        'completed': c_n,
        'rate': round((c_h / c_n) * 100.0, 1) if c_n > 0 else None
    }
total_accuracy_rate = round((total_hits / total_completed) * 100.0, 1) if total_completed > 0 else None

pending_review_rounds = []
for r_num, st in round_eval_stats.items():
    if st['completed'] < MIN_MATCHES_FOR_ROUND_ACC:
        continue

    total_in_round = len(df_sched_valid[df_sched_valid['Round_Num'] == r_num])
    saved_in_round = saved_round_counts.get(r_num, 0)
    base_total = saved_in_round if saved_in_round > 0 else total_in_round

    if base_total > 0 and st['completed'] >= max(MIN_MATCHES_FOR_ROUND_ACC, int(base_total * 0.8)):
        rate = round((st['hits'] / st['completed']) * 100, 1)
        r_label = f"第{r_num}節"
        existing = df_acc[df_acc['節'] == r_label]
        existing_rate = pd.to_numeric(existing.iloc[0]['勝敗正答率(%)'], errors='coerce') if not existing.empty else np.nan
        existing_comp = pd.to_numeric(existing.iloc[0]['消化試合数'], errors='coerce') if (not existing.empty and '消化試合数' in existing.columns) else np.nan
        if existing.empty or pd.isna(existing_rate) or float(existing_rate) != rate or pd.isna(existing_comp) or int(existing_comp) != st['completed']:
            df_acc = df_acc[df_acc['節'] != r_label].copy()
            new_acc = pd.DataFrame([{
                '節番号': r_num, '節': r_label, '勝敗正答率(%)': rate,
                '記録日': today_jst.strftime('%Y-%m-%d'), '消化試合数': st['completed']
            }])
            df_acc = pd.concat([df_acc, new_acc], ignore_index=True)
            df_acc['節番号'] = pd.to_numeric(df_acc['節番号'], errors='coerce')
            df_acc = df_acc.dropna(subset=['節番号']).sort_values('節番号').reset_index(drop=True)
            df_acc['節番号'] = df_acc['節番号'].astype(int)
            df_acc.to_csv(acc_file, index=False, encoding='utf-8-sig')
            print(f"🎯 {r_label}の勝敗正答率（{rate}% / {st['completed']}試合消化）を記録・更新しました。")

        last_dt = saved_round_last_date.get(r_num, today_jst)
        is_all_done = (st['completed'] >= base_total)
        is_settled = (st['completed'] >= max(MIN_MATCHES_FOR_ROUND_ACC, int(base_total * 0.8)) and (today_jst - last_dt).days >= 3)
        if is_all_done or is_settled:
            pending_review_rounds.append(r_num)

def _is_valid_acc_row(row):
    rn_v = pd.to_numeric(row.get('節番号'), errors='coerce')
    if pd.isna(rn_v):
        return False
    rn = int(rn_v)
    if rn in round_eval_stats:
        return round_eval_stats[rn]['completed'] >= MIN_MATCHES_FOR_ROUND_ACC
    comp_v = pd.to_numeric(row.get('消化試合数'), errors='coerce')
    if pd.notna(comp_v):
        return int(comp_v) >= MIN_MATCHES_FOR_ROUND_ACC
    if rn in saved_round_counts:
        return saved_round_counts[rn] >= MIN_MATCHES_FOR_ROUND_ACC
    return True

df_acc_valid = df_acc[df_acc.apply(_is_valid_acc_row, axis=1)].copy().reset_index(drop=True) if not df_acc.empty else df_acc.copy()

# --- 6B. レビュー画像生成 ＆ 試合終了後の予想結果レビュー自動通知 ---
def generate_review_image(r_num, round_rate, recent5_avg, total_acc, conf_summary, records, out_path='review_result.png'):
    recs_sorted = sorted(records, key=lambda x: (x['date'], x['match']))
    n_rows = max(1, len(recs_sorted))
    fig_h = max(7.2, 3.0 + 0.50 * n_rows)
    header_h = 0.92 / fig_h
    summary_h = 1.15 / fig_h
    footer_h = 0.48 / fig_h

    fig, ax = plt.subplots(figsize=(12, fig_h), dpi=180)
    ax.axis('off')
    fig.patch.set_facecolor(BRAND_WHITE)

    # ヘッダー帯
    ax.add_patch(plt.Rectangle((0, 1.0 - header_h), 1, header_h, transform=ax.transAxes, color=BRAND_RED, clip_on=False))
    ax.add_patch(plt.Rectangle((0, 1.0 - header_h - 0.008), 1, 0.008, transform=ax.transAxes, color=BRAND_RED_DARK, clip_on=False))
    ax.text(0.5, 1.0 - header_h / 2.0, f"【J1 第{r_num}節 予想結果レビュー】", transform=ax.transAxes,
            color=BRAND_WHITE, fontsize=25, fontweight='bold', ha='center', va='center', fontproperties=jp_font_prop)

    # サマリーボックス（6項目）
    sum_top = 1.0 - header_h - 0.025
    sum_bot = sum_top - summary_h
    items = [
        ("今節正答率", format_review_pct(round_rate)),
        (REVIEW_RECENT_LABEL, format_review_pct(recent5_avg, force_decimal=True)),
        ("通算正答率", format_review_pct(total_acc, force_decimal=True) if total_acc is not None else "-"),
        ("自信度 S", f"{format_review_pct(conf_summary['S']['rate'])} ({conf_summary['S']['hits']}/{conf_summary['S']['completed']})" if conf_summary['S']['rate'] is not None else "-"),
        ("自信度 A", f"{format_review_pct(conf_summary['A']['rate'])} ({conf_summary['A']['hits']}/{conf_summary['A']['completed']})" if conf_summary['A']['rate'] is not None else "-"),
        ("自信度 B", f"{format_review_pct(conf_summary['B']['rate'])} ({conf_summary['B']['hits']}/{conf_summary['B']['completed']})" if conf_summary['B']['rate'] is not None else "-"),
    ]
    box_w = 0.96 / 6.0
    for idx_i, (lbl, val) in enumerate(items):
        x0 = 0.02 + idx_i * box_w
        bg = '#FDF0F0' if idx_i in (0, 3) else '#F5F5F5'
        ax.add_patch(plt.Rectangle((x0 + 0.004, sum_bot), box_w - 0.008, summary_h, transform=ax.transAxes,
                                   facecolor=bg, edgecolor='#E0E0E0', linewidth=1.0, clip_on=False))
        ax.text(x0 + box_w / 2.0, sum_top - summary_h * 0.30, lbl, transform=ax.transAxes,
                color='#444444', fontsize=11.5, fontweight='bold', ha='center', va='center', fontproperties=jp_font_prop)
        ax.text(x0 + box_w / 2.0, sum_bot + summary_h * 0.33, val, transform=ax.transAxes,
                color=BRAND_RED_DARK if idx_i == 0 else '#111111', fontsize=14.5 if idx_i < 3 else 11.8,
                fontweight='bold', ha='center', va='center', fontproperties=jp_font_prop)

    # 試合結果テーブル
    table_top = sum_bot - 0.025
    table_bot = footer_h + 0.015
    col_labels = ["試合", "AI予想 (自信度)", "実スコア", "結果"]
    cell_text = [
        [r['match'], f"{r['pred_label']} ({r['conf']})", r['act_score'], "○ 的中" if r['is_hit'] else "× 外れ"]
        for r in recs_sorted
    ]
    fs_row = 14.5 if n_rows <= 10 else max(11.0, 14.5 - (n_rows - 10) * 0.45)

    table = ax.table(cellText=cell_text, colLabels=col_labels, loc='center',
                     bbox=[0.02, table_bot, 0.96, table_top - table_bot],
                     cellLoc='center', colWidths=[0.36, 0.28, 0.16, 0.20])
    table.auto_set_font_size(False)

    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor('#DDDDDD')
        cell.set_linewidth(0.8)
        txt = cell.get_text()
        if jp_font_prop:
            txt.set_fontproperties(jp_font_prop)
        if r == 0:
            cell.set_facecolor(BRAND_WHITE)
            txt.set_fontsize(14)
            txt.set_fontweight('bold')
            txt.set_color('#111111')
        else:
            rec = recs_sorted[r - 1]
            is_odd = (r % 2 == 1)
            if c == 3:
                cell.set_facecolor('#FDF0F0' if rec['is_hit'] else '#EFEFEF')
                txt.set_color(BRAND_RED_DARK if rec['is_hit'] else '#555555')
            else:
                cell.set_facecolor(BRAND_WHITE if is_odd else '#F6F6F6')
                txt.set_color('#111111')
            txt.set_fontsize(fs_row)
            txt.set_fontweight('bold')

    fig.canvas.draw()
    y_head_bot = table_top - ((table_top - table_bot) / (n_rows + 1))
    ax.plot([0.02, 0.98], [y_head_bot, y_head_bot], transform=ax.transAxes, color=BRAND_RED_DARK, linewidth=1.8, clip_on=False)

    # ブランドフッター
    ax.text(0.02, footer_h * 0.45, f"{BRAND_HANDLE}  |  {BRAND_TAGLINE}", transform=ax.transAxes,
            color='#444444', fontsize=11.5, fontweight='bold', ha='left', va='center', fontproperties=jp_font_prop)
    ax.text(0.98, footer_h * 0.45, "※累計・自信度別は保存済み配信試合より集計", transform=ax.transAxes,
            color='#777777', fontsize=9.8, ha='right', va='center', fontproperties=jp_font_prop)

    plt.savefig(out_path, bbox_inches='tight', pad_inches=0.05)
    plt.close(fig)

def build_review_text(r_num, round_rate, recent5_avg, st_hits, st_comp, total_acc, conf_summary, records):
    header = f"【J1 第{r_num}節 予想結果レビュー】"
    line_rate = f"正答率：{format_review_pct(round_rate)}（{st_hits}/{st_comp}）"
    total_str = format_review_pct(total_acc, force_decimal=True) if total_acc is not None else "-"
    line_trend = f"{REVIEW_RECENT_LABEL}：{format_review_pct(recent5_avg, force_decimal=True)}｜通算：{total_str}"

    conf_parts = []
    for k in ('S', 'A', 'B'):
        cs = conf_summary[k]
        if cs['completed'] > 0:
            conf_parts.append(f"{k}:{format_review_pct(cs['rate'])}({cs['hits']}/{cs['completed']})")
        else:
            conf_parts.append(f"{k}:-")
    line_conf = "自信度 " + " ".join(conf_parts)

    def pick_key(x):
        return (x['top_prob'] if x['top_prob'] is not None else -1.0, CONF_RANK_ORDER.get(x['conf'], 0))

    hit_recs = [x for x in records if x['is_hit']]
    miss_recs = [x for x in records if not x['is_hit']]
    hl_lines = []
    if hit_recs:
        best_hit = max(hit_recs, key=pick_key)
        hl_lines.append(f"🎯会心：{best_hit['home_short']} {best_hit['act_score']} {best_hit['away_short']}({best_hit['conf']})")
    if miss_recs:
        big_upset = max(miss_recs, key=pick_key)
        hl_lines.append(f"⚡波乱：{big_upset['home_short']} {big_upset['act_score']} {big_upset['away_short']}({big_upset['conf']})")

    tag_line = "#Jリーグ #J1 #ヤタガラスAI"
    candidates = [
        "\n".join([header, line_rate, line_trend, line_conf] + hl_lines + [tag_line]),
        "\n".join([header, line_rate, line_trend, line_conf] + hl_lines[:1] + [tag_line]),
        "\n".join([header, line_rate, line_trend, line_conf, tag_line]),
        "\n".join([header, line_rate, line_trend]),
    ]
    for cand in candidates:
        if x_weighted_len(cand) <= 276:
            return cand
    return candidates[-1]

def build_line_review_text(r_num, round_rate, recent5_avg, total_acc):
    """LINE配信専用の予想結果レビュー文面（自信度・波乱なし／4行固定）"""
    def _fmt_pct(v):
        return f"{round(float(v))}%" if v is not None else "-"

    return (
        f"【J1 第{r_num}節 予想結果レビュー】\n"
        f"正答率：{_fmt_pct(round_rate)}\n"
        f"直近5節：{_fmt_pct(recent5_avg)}\n"
        f"通算：{_fmt_pct(total_acc)}"
    )

for r_num in sorted(set(pending_review_rounds)):
    need_discord = bool(DISCORD_WEBHOOK_URL) and (r_num not in reviewed_rounds_set)
    need_line = SEND_REVIEW_TO_LINE and bool(LINE_CHANNEL_ACCESS_TOKEN) and (r_num not in line_reviewed_rounds_set)
    if not need_discord and not need_line:
        continue

    df_acc_num = df_acc.copy()
    df_acc_num['節番号_num'] = pd.to_numeric(df_acc_num['節番号'], errors='coerce')
    df_acc_num['率_num'] = pd.to_numeric(df_acc_num['勝敗正答率(%)'], errors='coerce')
    df_acc_num = df_acc_num.dropna(subset=['節番号_num', '率_num'])
    row_r = df_acc_num[df_acc_num['節番号_num'].astype(int) == r_num]
    if row_r.empty:
        continue

    round_rate = float(row_r.iloc[-1]['率_num'])
    recent5_df = df_acc_num[df_acc_num['節番号_num'].astype(int) <= r_num].sort_values('節番号_num').tail(5)
    recent5_avg = float(recent5_df['率_num'].mean())
    r_recs = round_match_records.get(r_num, [])
    st_r = round_eval_stats.get(r_num, {'hits': 0, 'completed': 0})

    review_text = build_review_text(
        r_num, round_rate, recent5_avg, st_r['hits'], st_r['completed'],
        total_accuracy_rate, by_confidence, r_recs
    )
    with open('x_review.txt', 'w', encoding='utf-8') as f:
        f.write(review_text + '\n')

    has_review_img = False
    if r_recs:
        try:
            generate_review_image(
                r_num, round_rate, recent5_avg, total_accuracy_rate, by_confidence, r_recs, 'review_result.png'
            )
            has_review_img = True
        except Exception as e:
            print(f"⚠️ review_result.png の生成に失敗しました: {e}")

    if need_discord:
        try:
            if has_review_img and os.path.exists('review_result.png'):
                with open('review_result.png', 'rb') as f_rev:
                    dr_res = requests.post(
                        DISCORD_WEBHOOK_URL,
                        data={"payload_json": json.dumps({"content": review_text}, ensure_ascii=False)},
                        files={"files[0]": ("review_result.png", f_rev, "image/png")},
                        timeout=30
                    )
            else:
                dr_res = requests.post(
                    DISCORD_WEBHOOK_URL,
                    json={"content": review_text},
                    timeout=20
                )
            if dr_res.status_code not in (200, 204):
                print(f"⚠️ Discordレビュー送信エラー (HTTP {dr_res.status_code}): {dr_res.text[:300]}")
            else:
                reviewed_rounds_set.add(r_num)
                print(f"📊 Discordへ第{r_num}節の予想結果レビューを自動通知しました！")
        except Exception as e:
            print(f"⚠️ Discordレビュー送信エラー ({type(e).__name__})")

    if need_line:
        try:
            line_review_text = build_line_review_text(
                r_num, round_rate, recent5_avg, total_accuracy_rate
            )
            lr_res = requests.post(
                "https://api.line.me/v2/bot/message/broadcast",
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {LINE_CHANNEL_ACCESS_TOKEN}"
                },
                json={"messages": [{"type": "text", "text": line_review_text}]},
                timeout=20
            )
            lr_res.raise_for_status()
            line_reviewed_rounds_set.add(r_num)
            print(f"✅ LINEへ第{r_num}節の予想結果レビューを自動配信しました！")
        except Exception as e:
            print(f"⚠️ LINEレビュー送信エラー: {e}")

state['reviewed_rounds'] = sorted(list(reviewed_rounds_set))
state['line_reviewed_rounds'] = sorted(list(line_reviewed_rounds_set))

# --- 7. 次回開催ウィンドウの抽出 ---
upcoming_sched = df_sched_valid[df_sched_valid['Date_parsed'] >= today_jst].copy()
if upcoming_sched.empty:
    upcoming_sched = df_sched_valid.tail(10).copy()

upcoming_sched['win_gap'] = upcoming_sched['Date_parsed'].diff().dt.days.fillna(0)
upcoming_sched['Window_Group'] = (upcoming_sched['win_gap'] >= 3).cumsum()
target_matches = upcoming_sched[upcoming_sched['Window_Group'] == 0].copy()

first_match_date = target_matches['Date_parsed'].min()
last_match_date = target_matches['Date_parsed'].max()
target_date_label = format_date_range(first_match_date, last_match_date)
target_rounds = sorted(target_matches['Round_Num'].unique().tolist())
round_title_str = "・".join([f"第{r}節" for r in target_rounds])

# 空白期間（30日以上）を経た直後であれば、対象節予測に1回だけ平均回帰を掛けたELO辞書を用意
elo_ratings_for_target = apply_elo_regression(elo_ratings, latest_date, first_match_date, ELO_REVERT_KEEP)
if (first_match_date - latest_date).days >= 30:
    print(f"🔄 最終試合（{latest_date.strftime('%Y-%m-%d')}）から{(first_match_date - latest_date).days}日空くため、予測側にもElo平均回帰（保持率{ELO_REVERT_KEEP}）を適用しました。")

print(f"📅 ターゲット開催: {round_title_str}（{first_match_date.strftime('%Y-%m-%d')} 〜 {last_match_date.strftime('%Y-%m-%d')} / 全{len(target_matches)}試合）")

round_predictions = []
for _, row in target_matches.iterrows():
    r_num = int(row['Round_Num'])
    m_date_str = row['Date_parsed'].strftime('%Y-%m-%d')
    m_key = f"R{r_num}_{row['Home']}_{row['Away']}"
    res = predict_match_full(row['Home'], row['Away'], row['Date_parsed'], elo_dict=elo_ratings_for_target)
    res['round_num'] = r_num
    res['date'] = m_date_str
    res['match_key'] = m_key
    probs_map = {'H': res['win'], 'D': res['draw'], 'A': res['lose']}
    res['pred_res'] = max(probs_map, key=probs_map.get)
    round_predictions.append(res)

# --- 8. 表画像（PNG）自動生成（勝率100%保証・動的レイアウト・ブランド刻印） ---
def generate_prediction_images(title_str, date_label, preds):
    n_rows = max(1, len(preds))
    fig_h = max(6.75, 1.95 + 0.54 * n_rows)
    header_h = 0.96 / fig_h
    footer_h_win = 0.78 / fig_h
    footer_h_sc = 0.44 / fig_h

    t_len = len(title_str)
    title_fs = 26 if t_len <= 9 else (22 if t_len <= 14 else max(16.5, 22 - (t_len - 14) * 0.55))
    base_fs = 18 if n_rows <= 5 else (15.5 if n_rows <= 10 else max(11.0, 15.5 - (n_rows - 10) * 0.45))
    header_fs = 17 if n_rows <= 5 else (15.0 if n_rows <= 10 else max(11.5, 15.0 - (n_rows - 10) * 0.35))

    # === 1枚目：勝率予想表 ===
    fig, ax = plt.subplots(figsize=(12, fig_h), dpi=180)
    ax.axis('off')
    fig.patch.set_facecolor(BRAND_WHITE)

    ax.add_patch(plt.Rectangle((0, 1.0 - header_h), 1, header_h, transform=ax.transAxes, color=BRAND_RED, clip_on=False))
    ax.add_patch(plt.Rectangle((0, 1.0 - header_h - 0.008), 1, 0.008, transform=ax.transAxes, color=BRAND_RED_DARK, clip_on=False))
    ax.text(0.5, 1.0 - header_h * 0.42, f"【J1 {title_str} 勝率予想】", transform=ax.transAxes,
            color=BRAND_WHITE, fontsize=title_fs, fontweight='bold', ha='center', va='center', fontproperties=jp_font_prop)
    ax.text(0.5, 1.0 - header_h * 0.80, f"開催日程: {date_label}（全{len(preds)}試合）", transform=ax.transAxes,
            color='#FFE8E8', fontsize=11.5, fontweight='bold', ha='center', va='center', fontproperties=jp_font_prop)

    col_labels = ["試合", "H（ホーム）", "D（引き分け）", "A（アウェイ）"]
    cell_text = [[p['match'], f"{p['win_i']}%", f"{p['draw_i']}%", f"{p['lose_i']}%"] for p in preds]

    y_bot = footer_h_win + 0.012
    y_top = 1.0 - header_h - 0.02
    table = ax.table(cellText=cell_text, colLabels=col_labels, loc='center',
                     bbox=[0.01, y_bot, 0.98, y_top - y_bot], cellLoc='center', colWidths=[0.33, 0.22, 0.23, 0.22])
    table.auto_set_font_size(False)

    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor('#DDDDDD')
        cell.set_linewidth(0.8)
        txt = cell.get_text()
        if jp_font_prop:
            txt.set_fontproperties(jp_font_prop)
        if r == 0:
            cell.set_facecolor(BRAND_WHITE)
            txt.set_fontsize(header_fs)
            txt.set_fontweight('bold')
            txt.set_color('#111111')
        else:
            is_odd = (r % 2 == 1)
            if c == 1:
                cell.set_facecolor('#FDF0F0' if is_odd else '#F9E1E1')
            elif c == 3 and is_odd:
                cell.set_facecolor('#FDF4F4')
            else:
                cell.set_facecolor(BRAND_WHITE if is_odd else '#EFEFEF')

            txt.set_fontsize(base_fs)
            txt.set_fontweight('bold')
            if c == 0:
                txt.set_color('#111111')
            else:
                vals = [preds[r - 1]['win_i'], preds[r - 1]['draw_i'], preds[r - 1]['lose_i']]
                max_v = max(vals)
                txt.set_color(BRAND_RED_DARK if vals[c - 1] == max_v else '#111111')

    fig.canvas.draw()
    x_split = 0.01 + 0.98 * 0.33
    y_head_bot = y_top - ((y_top - y_bot) / (n_rows + 1))
    ax.plot([0.01, 0.99], [y_head_bot, y_head_bot], transform=ax.transAxes, color=BRAND_RED_DARK, linewidth=1.8, clip_on=False)
    ax.plot([x_split, x_split], [y_bot, y_top], transform=ax.transAxes, color=BRAND_RED_DARK, linewidth=1.8, clip_on=False)

    ax.plot([0.16, 0.84], [footer_h_win * 0.90, footer_h_win * 0.90], transform=ax.transAxes, color='#222222', linewidth=1.2, clip_on=False)
    ax.text(0.5, footer_h_win * 0.64, "H: ホーム側の勝利   D: 引き分け   A: アウェイ側の勝利（合計100%）", transform=ax.transAxes,
            color='#111111', fontsize=12.5, fontweight='bold', ha='center', va='center', fontproperties=jp_font_prop)
    ax.plot([0.16, 0.84], [footer_h_win * 0.40, footer_h_win * 0.40], transform=ax.transAxes, color='#222222', linewidth=1.2, clip_on=False)
    ax.text(0.02, footer_h_win * 0.17, f"{BRAND_HANDLE}  |  {BRAND_TAGLINE}", transform=ax.transAxes,
            color='#444444', fontsize=11.0, fontweight='bold', ha='left', va='center', fontproperties=jp_font_prop)
    ax.text(0.98, footer_h_win * 0.17, f"{date_label}", transform=ax.transAxes,
            color='#777777', fontsize=10.5, ha='right', va='center', fontproperties=jp_font_prop)

    plt.savefig('win_prob.png', bbox_inches='tight', pad_inches=0.04)
    plt.close(fig)

    # === 2枚目：スコア予想表（実描画幅計測でスコア黒太字＋パーセント赤太字を完全中央配置） ===
    fig, ax = plt.subplots(figsize=(12, fig_h), dpi=180)
    ax.axis('off')
    fig.patch.set_facecolor(BRAND_WHITE)

    ax.add_patch(plt.Rectangle((0, 1.0 - header_h), 1, header_h, transform=ax.transAxes, color=BRAND_RED, clip_on=False))
    ax.add_patch(plt.Rectangle((0, 1.0 - header_h - 0.008), 1, 0.008, transform=ax.transAxes, color=BRAND_RED_DARK, clip_on=False))
    ax.text(0.5, 1.0 - header_h * 0.42, f"【J1 {title_str} スコア予想】", transform=ax.transAxes,
            color=BRAND_WHITE, fontsize=title_fs, fontweight='bold', ha='center', va='center', fontproperties=jp_font_prop)
    ax.text(0.5, 1.0 - header_h * 0.80, f"開催日程: {date_label}（確率上位3スコア）", transform=ax.transAxes,
            color='#FFE8E8', fontsize=11.5, fontweight='bold', ha='center', va='center', fontproperties=jp_font_prop)

    col_labels_s = ["試合", "1位予想", "2位予想", "3位予想"]
    cell_text_s = [[p['match'], "", "", ""] for p in preds]

    y_bot_s = footer_h_sc + 0.012
    y_top_s = 1.0 - header_h - 0.02
    table_s = ax.table(cellText=cell_text_s, colLabels=col_labels_s, loc='center',
                       bbox=[0.01, y_bot_s, 0.98, y_top_s - y_bot_s], cellLoc='center', colWidths=[0.28, 0.24, 0.24, 0.24])
    table_s.auto_set_font_size(False)

    for (r, c), cell in table_s.get_celld().items():
        cell.set_edgecolor('#DDDDDD')
        cell.set_linewidth(0.8)
        txt = cell.get_text()
        if jp_font_prop:
            txt.set_fontproperties(jp_font_prop)
        if r == 0:
            cell.set_facecolor('#F9E1E1' if c == 1 else BRAND_WHITE)
            txt.set_fontsize(header_fs)
            txt.set_fontweight('bold')
            txt.set_color('#111111')
        else:
            is_odd = (r % 2 == 1)
            if c == 1:
                cell.set_facecolor('#FDF0F0' if is_odd else '#F9E1E1')
            else:
                cell.set_facecolor(BRAND_WHITE if is_odd else '#EFEFEF')
            if c == 0:
                txt.set_fontsize(base_fs)
                txt.set_fontweight('bold')
                txt.set_color('#111111')

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    ax_box = ax.get_window_extent(renderer=renderer)

    for r_idx, p in enumerate(preds):
        t3 = p['top3']
        for c_idx in range(1, 4):
            if c_idx - 1 >= len(t3):
                continue
            sc_str, sc_prob = t3[c_idx - 1]
            pc_str = f"({round(sc_prob)}%)"
            cell = table_s[(r_idx + 1, c_idx)]
            bbox = cell.get_bbox()
            cx = (bbox.x0 + bbox.x1) / 2.0
            cy = (bbox.y0 + bbox.y1) / 2.0
            try:
                t_sc = ax.text(cx, cy, sc_str, transform=ax.transAxes,
                               color='#111111', fontsize=base_fs, fontweight='bold', ha='left', va='center', fontproperties=jp_font_prop)
                t_pc = ax.text(cx, cy, pc_str, transform=ax.transAxes,
                               color=BRAND_RED_DARK, fontsize=base_fs, fontweight='bold', ha='left', va='center', fontproperties=jp_font_prop)
                w_sc = t_sc.get_window_extent(renderer=renderer).width / ax_box.width
                w_pc = t_pc.get_window_extent(renderer=renderer).width / ax_box.width
                gap = 0.004
                max_w = bbox.width * 0.90
                if (w_sc + gap + w_pc) > max_w and max_w > 0:
                    new_fs = max(8.5, base_fs * (max_w / (w_sc + gap + w_pc)))
                    t_sc.set_fontsize(new_fs)
                    t_pc.set_fontsize(new_fs)
                    w_sc = t_sc.get_window_extent(renderer=renderer).width / ax_box.width
                    w_pc = t_pc.get_window_extent(renderer=renderer).width / ax_box.width
                start_x = cx - (w_sc + gap + w_pc) / 2.0
                t_sc.set_position((start_x, cy))
                t_pc.set_position((start_x + w_sc + gap, cy))
            except Exception:
                ax.text(cx - 0.004, cy, sc_str, transform=ax.transAxes,
                        color='#111111', fontsize=base_fs, fontweight='bold', ha='right', va='center', fontproperties=jp_font_prop)
                ax.text(cx + 0.004, cy, pc_str, transform=ax.transAxes,
                        color=BRAND_RED_DARK, fontsize=base_fs, fontweight='bold', ha='left', va='center', fontproperties=jp_font_prop)

    x_split_s = 0.01 + 0.98 * 0.28
    y_head_bot_s = y_top_s - ((y_top_s - y_bot_s) / (n_rows + 1))
    ax.plot([0.01, 0.99], [y_head_bot_s, y_head_bot_s], transform=ax.transAxes, color=BRAND_RED_DARK, linewidth=1.8, clip_on=False)
    ax.plot([x_split_s, x_split_s], [y_bot_s, y_top_s], transform=ax.transAxes, color=BRAND_RED_DARK, linewidth=1.8, clip_on=False)

    ax.text(0.02, footer_h_sc * 0.42, f"{BRAND_HANDLE}  |  {BRAND_TAGLINE}", transform=ax.transAxes,
            color='#444444', fontsize=11.0, fontweight='bold', ha='left', va='center', fontproperties=jp_font_prop)
    ax.text(0.98, footer_h_sc * 0.42, f"{date_label}", transform=ax.transAxes,
            color='#777777', fontsize=10.5, ha='right', va='center', fontproperties=jp_font_prop)

    plt.savefig('score_prob.png', bbox_inches='tight', pad_inches=0.04)
    plt.close(fig)
    print("🖼️ 表画像『win_prob.png』『score_prob.png』を自動生成しました（勝率合計100%・ブランド刻印済み）。")

generate_prediction_images(round_title_str, target_date_label, round_predictions)

# --- X（旧Twitter）投稿文面の自動生成（会話CTA付き・ウェイト自動チェック） ---
def build_x_post_text(title_str, preds, seed_date=None):
    seed_key = (seed_date or now_jst.strftime('%Y-%m-%d')) + title_str
    rng_word = random.Random(seed_key)

    team_top_probs = []
    for p in preds:
        if p['win_i'] >= p['lose_i']:
            team_top_probs.append((en_to_short.get(p['home_en'], p['home_en']), p['win_i']))
        else:
            team_top_probs.append((en_to_short.get(p['away_en'], p['away_en']), p['lose_i']))
    team_top_probs.sort(key=lambda x: x[1], reverse=True)

    over80 = [t for t, prob in team_top_probs if prob >= 80]
    over70 = [t for t, prob in team_top_probs if prob >= 70]
    best_t, best_p = team_top_probs[0]

    if len(over80) >= 2:
        line2 = rng_word.choice([
            f"🏆{over80[0]} & {over80[1]}は勝率 \"8割\" 超え！",
            f"🏆{over80[0]}と{over80[1]}が勝率 \"80%\" 突破！",
            f"🏆AI高評価！{over80[0]} & {over80[1]}は勝率8割超え！"
        ])
    elif len(over80) == 1:
        line2 = rng_word.choice([
            f"🏆{over80[0]}は勝率 \"8割\" 超え予測！",
            f"🏆今節の本命は{over80[0]}！勝率 \"80%\" 超え！",
            f"🏆AI注目本命は{over80[0]}（勝率{best_p}%）！"
        ])
    elif len(over70) >= 2:
        line2 = rng_word.choice([
            f"🏆{over70[0]} & {over70[1]}は勝率 \"7割\" 超え！",
            f"🏆{over70[0]}と{over70[1]}が勝率70%超え！",
            f"🏆今節の軸は{over70[0]} & {over70[1]}！勝率7割超え！"
        ])
    elif len(over70) == 1:
        line2 = rng_word.choice([
            f"🏆{over70[0]}は勝率 \"7割\" 超え予測！",
            f"🏆今節の本命は{over70[0]}（勝率{best_p}%）！",
            f"🏆AI高評価の{over70[0]}は勝率 \"{best_p}%\" ！"
        ])
    else:
        line2 = rng_word.choice([
            f"🏆{best_t}の勝率は \"{best_p}%\" 予測！",
            f"🏆混戦模様！最高勝率は{best_t}の \"{best_p}%\" ！",
            f"🏆波乱の予感も？最高評価は{best_t}（{best_p}%）！"
        ])

    derby_candidates = []
    for p in preds:
        pair_key = frozenset([p['home_en'], p['away_en']])
        if pair_key in DERBY_PAIRS:
            h_s = en_to_short.get(p['home_en'], p['home_en'])
            a_s = en_to_short.get(p['away_en'], p['away_en'])
            derby_candidates.append((DERBY_PAIRS[pair_key], h_s, a_s))

    close_card = min(preds, key=lambda x: abs(x['win_i'] - x['lose_i']))
    win_lose_gap = abs(close_card['win_i'] - close_card['lose_i'])
    top_elo_card = max(preds, key=lambda x: x['elo_h'] + x['elo_a'])
    goal_fest_card = max(preds, key=lambda x: x['exp_goals'])

    if derby_candidates:
        d_name, dh, da = derby_candidates[0]
        line3 = rng_word.choice([
            f"🔥今節は【{d_name}】！勝利はどっち？",
            f"🔥【{d_name}】({dh}×{da})！AIの予測は！？",
            f"🔥プライド戦【{d_name}】！白星を掴むのは！？"
        ])
    elif win_lose_gap <= 4:
        ch = en_to_short.get(close_card['home_en'], close_card['home_en'])
        ca = en_to_short.get(close_card['away_en'], close_card['away_en'])
        line3 = rng_word.choice([
            f"⚡「{ch} vs {ca}」は勝率差わずか{win_lose_gap}%の拮抗！",
            f"⚖️AIも迷う接戦！「{ch} vs {ca}」の行方は？",
            f"🔥紙一重！「{ch} vs {ca}」は1点勝負か！？"
        ])
    elif (top_elo_card['elo_h'] + top_elo_card['elo_a']) >= 3120:
        eh = en_to_short.get(top_elo_card['home_en'], top_elo_card['home_en'])
        ea = en_to_short.get(top_elo_card['away_en'], top_elo_card['away_en'])
        line3 = rng_word.choice([
            f"👑ELO上位激突！「{eh} vs {ea}」を制するのは？",
            f"🔥ビッグマッチ「{eh} vs {ea}」に注目！"
        ])
    elif goal_fest_card['exp_goals'] >= 2.85:
        gh = en_to_short.get(goal_fest_card['home_en'], goal_fest_card['home_en'])
        ga = en_to_short.get(goal_fest_card['away_en'], goal_fest_card['away_en'])
        line3 = rng_word.choice([
            f"⚽打ち合い予想！「{gh} vs {ga}」に注目！",
            f"🔥乱打戦の予感！「{gh} vs {ga}」は何点動く？"
        ])
    else:
        th = en_to_short.get(top_elo_card['home_en'], top_elo_card['home_en'])
        ta = en_to_short.get(top_elo_card['away_en'], top_elo_card['away_en'])
        line3 = rng_word.choice([
            f"🔥注目は「{th} vs {ta}」！勝利はどちらに？",
            f"⚔️見逃せない「{th} vs {ta}」！勝敗&スコア予測を公開！"
        ])

    cta_line = rng_word.choice([
        "💬あなたの注目カード・予想スコアもリプで！",
        "💬この予想、納得？波乱が起きそうな一戦はリプで！",
        "💬推しのスコア予想をぜひリプで教えてください！"
    ])
    header = f"【J1 {title_str} 勝率&スコア予想】"
    tags = "#Jリーグ #J1 #ヤタガラスAI"

    candidates = [
        f"{header}\n{line2}\n{line3}\n{cta_line}\n{tags}",
        f"{header}\n{line2}\n{line3}\n{tags}",
        f"{header}\n{line2}\n{tags}",
    ]
    for cand in candidates:
        if x_weighted_len(cand) <= 276:
            return cand
    return candidates[-1]

x_post_text_latest = build_x_post_text(
    round_title_str, round_predictions, first_match_date.strftime('%Y-%m-%d')
)
with open('x_post.txt', 'w', encoding='utf-8') as f:
    f.write(x_post_text_latest + '\n')
print("📝 X投稿用の文面『x_post.txt』を自動生成しました。")

# --- 9. 開催初日朝6時台の自動検知 ＆ LINE ＆ Discord ＆ X 自動配信 ---
is_delivery_window = first_match_date <= today_jst <= last_match_date
unsent_line = [p for p in round_predictions if p['match_key'] not in state['notified_matches']]
unsent_discord = [p for p in round_predictions if p['match_key'] not in state['discord_notified_matches']]
unsent_x = [p for p in round_predictions if p['match_key'] not in state['x_notified_matches']]

# 9A. LINE公式アカウントへの配信（ifブロック・msg1/msg2組み立てを復元）
if is_delivery_window and unsent_line:
    unsent_rounds = sorted(list(set(p['round_num'] for p in unsent_line)))
    unsent_title = "・".join([f"第{r}節" for r in unsent_rounds])
    unsent_dates = [pd.to_datetime(p['date']) for p in unsent_line]
    unsent_date_label = format_date_range(min(unsent_dates), max(unsent_dates))
    print(f"🚀 {unsent_title}（LINE未配信 {len(unsent_line)}試合）の配信タイミングを検知しました！")

    line_sent_ok = False
    if LINE_CHANNEL_ACCESS_TOKEN:
        win_lines = [f"【J1 {unsent_title} 勝率予想】", f"開催：{unsent_date_label}", ""]
        score_lines = [f"【J1 {unsent_title} スコア予想】", f"開催：{unsent_date_label}", ""]
        for p in unsent_line:
            win_lines.append(f"・{p['match']}\n  H {p['win_i']}% / D {p['draw_i']}% / A {p['lose_i']}%")
            score_lines.append(f"・{p['match']}\n  {p['score_text']}")
        win_lines.append("\n※H:ホーム勝 / D:引分 / A:アウェイ勝（合計100%）")
        score_lines.append(f"\n{BRAND_TAGLINE}")
        msg1_text = "\n".join(win_lines)
        msg2_text = "\n".join(score_lines)

        try:
            line_res = requests.post(
                "https://api.line.me/v2/bot/message/broadcast",
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {LINE_CHANNEL_ACCESS_TOKEN}"
                },
                json={
                    "messages": [
                        {"type": "text", "text": msg1_text},
                        {"type": "text", "text": msg2_text}
                    ]
                },
                timeout=20
            )
            line_res.raise_for_status()
            line_sent_ok = True
            print("✅ LINE公式アカウントへ自動配信しました！")
        except Exception as e:
            print(f"⚠️ LINE送信エラー: {e}")
    else:
        print("ℹ️ LINE_CHANNEL_ACCESS_TOKEN 未設定のためLINE送信はスキップしました。")

    for p in unsent_line:
        if line_sent_ok:
            state['notified_matches'].append(p['match_key'])
        state['saved_matches'][p['match_key']] = {
            'round_num': p['round_num'],
            'date': p['date'],
            'home_en': p['home_en'],
            'away_en': p['away_en'],
            'match': p['match'],
            'pred_res': p['pred_res'],
            'conf': p['conf'],
            'win_i': p['win_i'],
            'draw_i': p['draw_i'],
            'lose_i': p['lose_i'],
            'top_prob': p['top_prob'],
            'top_score': p['top_score'],
        }
else:
    print(f"ℹ️ LINE配信は待機中です（{round_title_str} / 対象日: {first_match_date.strftime('%Y-%m-%d')} 〜 {last_match_date.strftime('%Y-%m-%d')}、または送信済み）。")
# 9B. Discord Webhookへの自動通知（そのままXに貼れる投稿文 ＋ 表画像2枚）
if not DISCORD_WEBHOOK_URL:
    print("ℹ️ DISCORD_WEBHOOK_URL 未設定のためDiscord通知はスキップしました。")
elif is_delivery_window and unsent_discord:
    d_rounds = sorted(list(set(p['round_num'] for p in unsent_discord)))
    d_title = "・".join([f"第{r}節" for r in d_rounds])
    discord_post_text = build_x_post_text(
        d_title, unsent_discord, first_match_date.strftime('%Y-%m-%d')
    )
    try:
        with open('win_prob.png', 'rb') as f_win, open('score_prob.png', 'rb') as f_score:
            d_res = requests.post(
                DISCORD_WEBHOOK_URL,
                data={
                    "payload_json": json.dumps(
                        {"content": discord_post_text},
                        ensure_ascii=False
                    )
                },
                files={
                    "files[0]": ("win_prob.png", f_win, "image/png"),
                    "files[1]": ("score_prob.png", f_score, "image/png"),
                },
                timeout=30
            )
        if d_res.status_code not in (200, 204):
            print(f"⚠️ Discord送信エラー (HTTP {d_res.status_code}): {d_res.text[:300]}")
        else:
            print(f"📣 Discordへ投稿文＋画像2枚を自動通知しました！（{d_title}）")
            for p in unsent_discord:
                state['discord_notified_matches'].append(p['match_key'])
    except Exception as e:
        print(f"⚠️ Discord送信エラー ({type(e).__name__})")
else:
    print(f"ℹ️ Discord通知は待機中です（{round_title_str} / 対象日: {first_match_date.strftime('%Y-%m-%d')} 〜 {last_match_date.strftime('%Y-%m-%d')}、または送信済み）。")

# 9C. X（旧Twitter）への画像2枚付き自動投稿（ENABLE_X_API_POST=true 時のみ稼働）
if not ENABLE_X_API_POST:
    print("ℹ️ X API自動投稿はオフ（無料・半自動運用モード）です。Discord通知または『win_prob.png』『score_prob.png』『x_post.txt』で投稿できます。")
elif is_delivery_window and unsent_x:
    missing_vars = [
        name for name, val in [
            ("X_CLIENT_ID", X_CLIENT_ID),
            ("X_CLIENT_SECRET", X_CLIENT_SECRET),
            ("X_REFRESH_TOKEN", X_REFRESH_TOKEN),
            ("GH_SECRETS_TOKEN", GH_SECRETS_TOKEN),
        ] if not val
    ]
    if missing_vars:
        print(f"ℹ️ X投稿用シークレットが未設定のためスキップしました: {', '.join(missing_vars)}")
    else:
        try:
            access_token, new_refresh_token, scope = refresh_x_oauth2_token(
                X_CLIENT_ID, X_CLIENT_SECRET, X_REFRESH_TOKEN
            )
            print(f"🔑 X OAuth 2.0 トークンを更新しました (scope: {scope})")

            if new_refresh_token:
                update_github_secret("X_REFRESH_TOKEN", new_refresh_token, GH_SECRETS_TOKEN)
            else:
                print("⚠️ レスポンスに新しい refresh_token がありません（offline.access スコープ未付与の可能性）。")

            media_id_win = upload_x_media_v2(access_token, 'win_prob.png')
            media_id_score = upload_x_media_v2(access_token, 'score_prob.png')

            x_rounds = sorted(list(set(p['round_num'] for p in unsent_x)))
            x_title = "・".join([f"第{r}節" for r in x_rounds])
            post_text = build_x_post_text(x_title, unsent_x, first_match_date.strftime('%Y-%m-%d'))

            tweet_res = requests.post(
                "https://api.x.com/2/tweets",
                headers={
                    "Authorization": f"Bearer {access_token}",
                    "Content-Type": "application/json"
                },
                json={
                    "text": post_text,
                    "media": {"media_ids": [media_id_win, media_id_score]}
                },
                timeout=20
            )
            if tweet_res.status_code not in (200, 201):
                raise RuntimeError(f"ポスト送信失敗 ({tweet_res.status_code}): {tweet_res.text}")

            print(f"🐦 X（旧Twitter）へ画像2枚付きで自動投稿しました！\n---\n{post_text}\n---")
            for p in unsent_x:
                state['x_notified_matches'].append(p['match_key'])
        except Exception as e:
            print(f"⚠️ X自動投稿エラー: {e}")
else:
    print(f"ℹ️ 本日は配信タイミング外、または {round_title_str} の配信・投稿は完了済みです。")

# --- 10. シーズン優勝シミュレーター（5,000回計算・空白回帰統一） ---
season_start_dt = pd.Timestamp(f"{SEASON_START_YEAR}-08-01")
df_season_played = df_train[df_train['Date_parsed'] >= season_start_dt].copy()
df_season_played['Home'] = df_season_played['Home'].astype(str)
df_season_played['Away'] = df_season_played['Away'].astype(str)

all_teams = sorted(list(
    set(df_sched_valid['Home'].astype(str)) |
    set(df_sched_valid['Away'].astype(str)) |
    set(df_season_played['Home']) |
    set(df_season_played['Away'])
))
team_to_idx = {t: i for i, t in enumerate(all_teams)}
n_teams = len(all_teams)

curr_pts = np.zeros(n_teams, dtype=int)
curr_gd = np.zeros(n_teams, dtype=int)
curr_gf = np.zeros(n_teams, dtype=int)
curr_played = np.zeros(n_teams, dtype=int)

for _, row in df_season_played.iterrows():
    hi, ai = team_to_idx[row['Home']], team_to_idx[row['Away']]
    hg, ag = int(row['HG']), int(row['AG'])
    curr_played[hi] += 1; curr_played[ai] += 1
    curr_gf[hi] += hg; curr_gf[ai] += ag
    curr_gd[hi] += (hg - ag); curr_gd[ai] += (ag - hg)
    if hg > ag: curr_pts[hi] += 3
    elif hg < ag: curr_pts[ai] += 3
    else: curr_pts[hi] += 1; curr_pts[ai] += 1

played_pairs = set(df_season_played['Home'] + "_" + df_season_played['Away'])
sched_pairs = df_sched_valid['Home'].astype(str) + "_" + df_sched_valid['Away'].astype(str)
rem_matches = df_sched_valid[~sched_pairs.isin(played_pairs)].sort_values('Date_parsed').copy()

rng = np.random.default_rng(42)
sim_pts = np.tile(curr_pts, (N_SIMULATIONS, 1))
sim_gd = np.tile(curr_gd, (N_SIMULATIONS, 1))
sim_gf = np.tile(curr_gf, (N_SIMULATIONS, 1))

sim_elos = dict(elo_ratings)
sim_prev_dt = latest_date
for _, row in rem_matches.iterrows():
    m_dt = row['Date_parsed']
    sim_elos = apply_elo_regression(sim_elos, sim_prev_dt, m_dt, ELO_REVERT_KEEP)
    sim_prev_dt = m_dt
    hi, ai = team_to_idx[str(row['Home'])], team_to_idx[str(row['Away'])]
    probs = predict_match_full(str(row['Home']), str(row['Away']), m_dt, elo_dict=sim_elos)['probs_arr']
    sampled = rng.choice(64, size=N_SIMULATIONS, p=probs)
    hg_s, ag_s = sampled // 8, sampled % 8
    sim_gf[:, hi] += hg_s; sim_gf[:, ai] += ag_s
    sim_gd[:, hi] += (hg_s - ag_s); sim_gd[:, ai] += (ag_s - hg_s)
    sim_pts[:, hi] += np.where(hg_s > ag_s, 3, np.where(hg_s == ag_s, 1, 0))
    sim_pts[:, ai] += np.where(ag_s > hg_s, 3, np.where(ag_s == hg_s, 1, 0))

comp_score = sim_pts.astype(np.float64) * 1e7 + sim_gd.astype(np.float64) * 1e4 + sim_gf.astype(np.float64) * 1e1 + rng.random((N_SIMULATIONS, n_teams))
order = np.argsort(-comp_score, axis=1)
ranks = np.empty_like(order)
ranks[np.arange(N_SIMULATIONS)[:, None], order] = np.arange(1, n_teams + 1)

sim_rows = []
elo_rows = []
for i, team in enumerate(all_teams):
    tr = ranks[:, i]
    exp_p = float(np.mean(sim_pts[:, i]))
    e_val = float(elo_ratings.get(team, 1500.0))
    e_diff = float(elo_last_diff.get(team, 0.0))
    ja_name = en_to_ja.get(team, team)

    sim_rows.append({
        'team': ja_name,
        'played': int(curr_played[i]),
        'curr_pts': int(curr_pts[i]),
        'add_pts': round(exp_p - curr_pts[i], 1),
        'exp_pts': round(exp_p, 1),
        'exp_rank': float(np.mean(tr)),
        'win_title': round(float(np.mean(tr == 1) * 100), 1),
        'top3': round(float(np.mean(tr <= 3) * 100), 1),
        'relegation': round(float(np.mean(tr >= 18) * 100), 1)
    })

    elo_rows.append({
        'team': ja_name,
        'elo': round(e_val),
        'elo_raw': e_val,
        'diff': round(e_diff, 1),
        'played': int(curr_played[i]),
        'curr_pts': int(curr_pts[i])
    })

df_sim = pd.DataFrame(sim_rows).sort_values(['exp_rank', 'exp_pts'], ascending=[True, False]).reset_index(drop=True)
df_sim['rank'] = df_sim.index + 1

df_elo_rank = pd.DataFrame(elo_rows).sort_values('elo_raw', ascending=False).reset_index(drop=True)
df_elo_rank['rank'] = df_elo_rank.index + 1

print("🏆 シーズン優勝シミュレーター ＆ ELOパワーランキングの計算が完了しました。")

# --- 10B. ウィンターブレイク／オフシーズン用ストック画像＆投稿文の自動生成 ---
def generate_elo_ranking_image(df_elo, updated_str, out_path='elo_ranking.png'):
    n_rows = max(1, len(df_elo))
    fig_h = max(8.2, 2.0 + 0.42 * n_rows)
    header_h = 0.90 / fig_h
    footer_h = 0.44 / fig_h

    fig, ax = plt.subplots(figsize=(11, fig_h), dpi=180)
    ax.axis('off')
    fig.patch.set_facecolor(BRAND_WHITE)

    ax.add_patch(plt.Rectangle((0, 1.0 - header_h), 1, header_h, transform=ax.transAxes, color=BRAND_RED, clip_on=False))
    ax.add_patch(plt.Rectangle((0, 1.0 - header_h - 0.006), 1, 0.006, transform=ax.transAxes, color=BRAND_RED_DARK, clip_on=False))
    ax.text(0.5, 1.0 - header_h * 0.42, "【J1 ELOパワーランキング】", transform=ax.transAxes,
            color=BRAND_WHITE, fontsize=23, fontweight='bold', ha='center', va='center', fontproperties=jp_font_prop)
    ax.text(0.5, 1.0 - header_h * 0.80, f"集計基準日: {updated_str}（直近試合終了時点）", transform=ax.transAxes,
            color='#FFE8E8', fontsize=10.8, fontweight='bold', ha='center', va='center', fontproperties=jp_font_prop)

    y_bot = footer_h + 0.012
    y_top = 1.0 - header_h - 0.018
    col_labels = ["順位", "クラブ", "ELO", "前節比", "試合", "勝点"]
    cell_text = [
        [str(int(r['rank'])), r['team'], str(int(r['elo'])),
         f"+{r['diff']:.1f}" if r['diff'] > 0 else f"{r['diff']:.1f}",
         str(int(r['played'])), str(int(r['curr_pts']))]
        for _, r in df_elo.iterrows()
    ]
    tbl = ax.table(cellText=cell_text, colLabels=col_labels, loc='center',
                   bbox=[0.02, y_bot, 0.96, y_top - y_bot], cellLoc='center',
                   colWidths=[0.10, 0.28, 0.16, 0.18, 0.13, 0.15])
    tbl.auto_set_font_size(False)

    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor('#DDDDDD')
        cell.set_linewidth(0.7)
        txt = cell.get_text()
        if jp_font_prop:
            txt.set_fontproperties(jp_font_prop)
        if r == 0:
            cell.set_facecolor(BRAND_WHITE)
            txt.set_fontsize(13.0)
            txt.set_fontweight('bold')
            txt.set_color('#111111')
        else:
            is_top3 = (r <= 3)
            bg = '#FDF0F0' if is_top3 else (BRAND_WHITE if r % 2 == 1 else '#F4F4F4')
            cell.set_facecolor(bg)
            txt.set_fontsize(12.2)
            txt.set_fontweight('bold')
            if c == 2:
                txt.set_color(BRAND_RED_DARK if is_top3 else '#111111')
            elif c == 3:
                d_val = float(df_elo.iloc[r - 1]['diff'])
                txt.set_color(BRAND_RED_DARK if d_val > 0 else ('#444444' if d_val == 0 else '#1A5276'))
            else:
                txt.set_color('#111111')

    fig.canvas.draw()
    y_head_bot = y_top - ((y_top - y_bot) / (n_rows + 1))
    ax.plot([0.02, 0.98], [y_head_bot, y_head_bot], transform=ax.transAxes, color=BRAND_RED_DARK, linewidth=1.8, clip_on=False)
    ax.text(0.02, footer_h * 0.45, f"{BRAND_HANDLE}  |  {BRAND_TAGLINE}", transform=ax.transAxes,
            color='#444444', fontsize=10.5, fontweight='bold', ha='left', va='center', fontproperties=jp_font_prop)
    ax.text(0.98, footer_h * 0.45, "※独自Elo算出（実力値の目安）", transform=ax.transAxes,
            color='#777777', fontsize=9.5, ha='right', va='center', fontproperties=jp_font_prop)

    plt.savefig(out_path, bbox_inches='tight', pad_inches=0.05)
    plt.close(fig)

def generate_season_sim_image(df_s, rem_count, updated_str, out_path='season_sim.png'):
    n_rows = max(1, len(df_s))
    fig_h = max(8.2, 2.0 + 0.42 * n_rows)
    header_h = 0.90 / fig_h
    footer_h = 0.44 / fig_h

    fig, ax = plt.subplots(figsize=(12, fig_h), dpi=180)
    ax.axis('off')
    fig.patch.set_facecolor(BRAND_WHITE)

    ax.add_patch(plt.Rectangle((0, 1.0 - header_h), 1, header_h, transform=ax.transAxes, color=BRAND_RED, clip_on=False))
    ax.add_patch(plt.Rectangle((0, 1.0 - header_h - 0.006), 1, 0.006, transform=ax.transAxes, color=BRAND_RED_DARK, clip_on=False))
    ax.text(0.5, 1.0 - header_h * 0.42, "【J1 後半戦シミュレーション（5,000回予測）】", transform=ax.transAxes,
            color=BRAND_WHITE, fontsize=22, fontweight='bold', ha='center', va='center', fontproperties=jp_font_prop)
    ax.text(0.5, 1.0 - header_h * 0.80, f"集計基準日: {updated_str}（残り未消化 {rem_count}試合）", transform=ax.transAxes,
            color='#FFE8E8', fontsize=10.8, fontweight='bold', ha='center', va='center', fontproperties=jp_font_prop)

    y_bot = footer_h + 0.012
    y_top = 1.0 - header_h - 0.018
    col_labels = ["順位", "クラブ", "現在勝点", "予想最終", "優勝率", "TOP3", "18位以下"]
    cell_text = [
        [str(int(r['rank'])), r['team'], str(int(r['curr_pts'])), f"{r['exp_pts']:.1f}",
         f"{r['win_title']:.1f}%", f"{r['top3']:.1f}%", f"{r['relegation']:.1f}%"]
        for _, r in df_s.iterrows()
    ]
    tbl = ax.table(cellText=cell_text, colLabels=col_labels, loc='center',
                   bbox=[0.02, y_bot, 0.96, y_top - y_bot], cellLoc='center',
                   colWidths=[0.08, 0.24, 0.13, 0.13, 0.14, 0.14, 0.14])
    tbl.auto_set_font_size(False)

    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor('#DDDDDD')
        cell.set_linewidth(0.7)
        txt = cell.get_text()
        if jp_font_prop:
            txt.set_fontproperties(jp_font_prop)
        if r == 0:
            cell.set_facecolor(BRAND_WHITE)
            txt.set_fontsize(12.5)
            txt.set_fontweight('bold')
            txt.set_color('#111111')
        else:
            is_top3 = (r <= 3)
            is_rel = (r >= max(1, n_rows - 2))
            bg = '#FDF0F0' if is_top3 else ('#EEF3F8' if is_rel else (BRAND_WHITE if r % 2 == 1 else '#F4F4F4'))
            cell.set_facecolor(bg)
            txt.set_fontsize(11.8)
            txt.set_fontweight('bold')
            if c == 4 and float(df_s.iloc[r - 1]['win_title']) >= 10.0:
                txt.set_color(BRAND_RED_DARK)
            elif c == 6 and float(df_s.iloc[r - 1]['relegation']) >= 20.0:
                txt.set_color('#1A5276')
            else:
                txt.set_color('#111111')

    fig.canvas.draw()
    y_head_bot = y_top - ((y_top - y_bot) / (n_rows + 1))
    ax.plot([0.02, 0.98], [y_head_bot, y_head_bot], transform=ax.transAxes, color=BRAND_RED_DARK, linewidth=1.8, clip_on=False)
    ax.text(0.02, footer_h * 0.45, f"{BRAND_HANDLE}  |  {BRAND_TAGLINE}", transform=ax.transAxes,
            color='#444444', fontsize=10.5, fontweight='bold', ha='left', va='center', fontproperties=jp_font_prop)
    ax.text(0.98, footer_h * 0.45, f"N={N_SIMULATIONS:,}回シミュレーション", transform=ax.transAxes,
            color='#777777', fontsize=9.5, ha='right', va='center', fontproperties=jp_font_prop)

    plt.savefig(out_path, bbox_inches='tight', pad_inches=0.05)
    plt.close(fig)

def build_break_posts(df_elo, df_s, df_rem, df_hist, elo_pred_dict, updated_str):
    posts = []

    # 企画1: ELOパワーランキング TOP5
    top5_elo = df_elo.head(5)
    elo_lines = [f"【J1 ヤタガラスAI ELOランキング TOP5】"]
    for _, r in top5_elo.iterrows():
        diff_s = f"+{r['diff']:.1f}" if r['diff'] > 0 else f"{r['diff']:.1f}"
        elo_lines.append(f"{int(r['rank'])}位 {r['team']}：{int(r['elo'])}（{diff_s}）")
    elo_lines.append("💬あなたの推しの評価はどうですか？リプで！")
    elo_lines.append("#Jリーグ #J1 #ヤタガラスAI")
    posts.append({"key": "elo", "image": "elo_ranking.png", "text": "\n".join(elo_lines)})

    # 企画2: 優勝・TOP3・残留争いシミュレーション
    top3_sim = df_s.head(3)
    rel_sim = df_s.sort_values('relegation', ascending=False).head(2)
    sim_lines = ["【J1 後半戦AIシミュレーション（5,000回）】", "▼優勝確率TOP3"]
    for _, r in top3_sim.iterrows():
        sim_lines.append(f"{int(r['rank'])}位 {r['team']}：{r['win_title']:.1f}%（TOP3 {r['top3']:.1f}%）")
    sim_lines.append("▼18位以下リスク上位")
    for _, r in rel_sim.iterrows():
        sim_lines.append(f"{r['team']}：{r['relegation']:.1f}%")
    sim_lines.append("#Jリーグ #J1 #ヤタガラスAI")
    posts.append({"key": "sim", "image": "season_sim.png", "text": "\n".join(sim_lines)})

    # 企画3: 再開後の注目ダービー（過去対戦実績＋現戦力プレビュー）
    if not df_rem.empty:
        derby_found = []
        for _, row in df_rem.iterrows():
            h, a = str(row['Home']), str(row['Away'])
            pk = frozenset([h, a])
            if pk in DERBY_PAIRS:
                derby_found.append((row['Date_parsed'], int(row['Round_Num']), DERBY_PAIRS[pk], h, a))
        if derby_found:
            d_dt, d_rnd, d_name, h, a = derby_found[0]
            h2h = df_hist[((df_hist['Home'].astype(str) == h) & (df_hist['Away'].astype(str) == a)) |
                          ((df_hist['Home'].astype(str) == a) & (df_hist['Away'].astype(str) == h))].sort_values('Date_parsed')
            h_wins = d_cnt = a_wins = 0
            for _, hr in h2h.iterrows():
                hhg, hag = float(hr['HG']), float(hr['AG'])
                if hhg == hag:
                    d_cnt += 1
                elif (str(hr['Home']) == h and hhg > hag) or (str(hr['Away']) == h and hag > hhg):
                    h_wins += 1
                else:
                    a_wins += 1
            pred_d = predict_match_full(h, a, d_dt, elo_dict=elo_pred_dict)
            hs = en_to_short.get(h, h)
            as_ = en_to_short.get(a, a)
            last_str = ""
            if not h2h.empty:
                lr = h2h.iloc[-1]
                last_str = f"\n前回：{en_to_short.get(str(lr['Home']), str(lr['Home']))} {int(lr['HG'])}-{int(lr['AG'])} {en_to_short.get(str(lr['Away']), str(lr['Away']))}（{lr['Date_parsed'].strftime('%Y/%m/%d')}）"
            d_text = (
                f"【注目ダービー展望】第{d_rnd}節 {d_name}\n"
                f"{hs} vs {as_}（{d_dt.strftime('%Y/%m/%d')}）\n"
                f"データ内通算：{hs}{h_wins}勝 {d_cnt}分 {as_}{a_wins}勝{last_str}\n"
                f"現時点AI予測：H {pred_d['win_i']}% / D {pred_d['draw_i']}% / A {pred_d['lose_i']}%\n"
                f"#Jリーグ #J1 #ヤタガラスAI"
            )
            posts.append({"key": "derby", "image": None, "text": d_text})

    # ファイル保存
    with open('break_posts.txt', 'w', encoding='utf-8') as f:
        f.write(f"=== ヤタガラスAI オフ/ウィンターブレイク投稿ストック（{updated_str}） ===\n\n")
        for i, item in enumerate(posts, 1):
            f.write(f"--- 【投稿案 {i}: {item['key']}】 添付画像: {item['image'] or 'なし'} ---\n")
            f.write(item['text'] + "\n\n")
    return posts

updated_date_str = now_jst.strftime('%Y/%m/%d')
generate_elo_ranking_image(df_elo_rank, updated_date_str, 'elo_ranking.png')
generate_season_sim_image(df_sim, int(len(rem_matches)), updated_date_str, 'season_sim.png')
break_posts = build_break_posts(df_elo_rank, df_sim, rem_matches, df_train, elo_ratings_for_target, updated_date_str)
print("📦 ブレイク企画用『elo_ranking.png』『season_sim.png』『break_posts.txt』を自動生成しました。")

# 任意の自動送信（長期中断期間中かつ ENABLE_BREAK_DISCORD=true の月・木に1本ずつ）
days_to_next = (first_match_date - today_jst).days
if ENABLE_BREAK_DISCORD and DISCORD_WEBHOOK_URL and days_to_next >= 7 and break_posts:
    hist = state.get('break_post_history', {'sent_dates': [], 'next_idx': 0})
    today_s = today_jst.strftime('%Y-%m-%d')
    if now_jst.weekday() in (0, 3) and today_s not in hist.get('sent_dates', []):
        idx_send = int(hist.get('next_idx', 0)) % len(break_posts)
        bp = break_posts[idx_send]
        try:
            if bp['image'] and os.path.exists(bp['image']):
                with open(bp['image'], 'rb') as fi:
                    b_res = requests.post(
                        DISCORD_WEBHOOK_URL,
                        data={"payload_json": json.dumps({"content": bp['text']}, ensure_ascii=False)},
                        files={"files[0]": (bp['image'], fi, "image/png")},
                        timeout=30
                    )
            else:
                b_res = requests.post(DISCORD_WEBHOOK_URL, json={"content": bp['text']}, timeout=20)
            if b_res.status_code in (200, 204):
                hist.setdefault('sent_dates', []).append(today_s)
                hist['sent_dates'] = hist['sent_dates'][-30:]
                hist['next_idx'] = (idx_send + 1) % len(break_posts)
                state['break_post_history'] = hist
                print(f"📣 ブレイク企画『{bp['key']}』をDiscordへ自動通知しました！")
            else:
                print(f"⚠️ ブレイク企画Discord送信エラー (HTTP {b_res.status_code}): {b_res.text[:250]}")
        except Exception as e:
            print(f"⚠️ ブレイク企画Discord送信エラー ({type(e).__name__})")

# --- 11. 状態保存 ＆ Googleサイト自動更新用JSONの出力 ---
with open(state_file, 'w', encoding='utf-8') as f:
    json.dump(state, f, ensure_ascii=False, indent=2)

avg_acc = round(float(df_acc['勝敗正答率(%)'].mean()), 1) if not df_acc.empty else None
acc_records = df_acc.to_dict(orient='records') if not df_acc.empty else []

site_data = {
    'updated_at': now_jst.strftime('%Y-%m-%d %H:%M'),
    'version': 'v6.0',
    'round_num': target_rounds[0] if len(target_rounds) == 1 else round_title_str,
    'target_date_range': target_date_label,
    'rem_matches_count': int(len(rem_matches)),
    'predictions': [
        {
            'match': p['match'],
            'conf': p['conf'],
            'win': p['win_i'],
            'draw': p['draw_i'],
            'lose': p['lose_i'],
            'score': p['score_text']
        }
        for p in round_predictions
    ],
    'elo_ranking': df_elo_rank[['rank', 'team', 'elo', 'diff', 'played', 'curr_pts']].to_dict(orient='records'),
    'simulation': df_sim[['rank', 'team', 'played', 'curr_pts', 'add_pts', 'exp_pts', 'win_title', 'top3', 'relegation']].to_dict(orient='records'),
    'accuracy': {
        'average': avg_acc,
        'total_average': total_accuracy_rate,
        'total_hits': total_hits,
        'total_completed': total_completed,
        'by_confidence': by_confidence,
        'rounds': acc_records
    }
}

with open('site_data.json', 'w', encoding='utf-8') as f:
    json.dump(site_data, f, ensure_ascii=False, indent=2)

print("💾 Googleサイト自動更新用『site_data.json』と『auto_state.json』を保存しました！")
