# =========================================================
# ヤタガラスAI 完全自律型パイプライン (GitHub Actions対応)
# Version: v5.5 Full-Auto (Discord予想通知 ＋ 試合終了後レビュー自動通知版)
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
from scipy.stats import nbinom
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

warnings.filterwarnings('ignore')

print('=========================================================')
print('🤖 【ヤタガラスAI】 完全自律型システム 起動 (v5.5)')
print('=========================================================\n')

# --- 0. 設定値 ＆ 環境変数 ---
JPN_URL = "https://football-data.co.uk/new/JPN.csv"
LINE_INVITE_URL = "https://lin.ee/TxOkioS"
SEASON_START_YEAR = 2026
N_SIMULATIONS = 5000

# X API自動投稿のオン/オフ（課金なし運用時は False のままでOK）
ENABLE_X_API_POST = os.environ.get("ENABLE_X_API_POST", "false").lower() == "true"

# レビュー通知の設定
# ※5試合だけだと20%刻みになるため、計算は「直近5節の平均正答率」です（表記を変えたい場合はここを編集）
REVIEW_RECENT_LABEL = "直近5節"
# LINE公式アカウントにもレビューを送る場合は "true" に変更（無料メッセージ枠を消費するため初期値は false）
SEND_REVIEW_TO_LINE = os.environ.get("SEND_REVIEW_TO_LINE", "false").lower() == "true"

X_CLIENT_ID = os.environ.get("X_CLIENT_ID", "").strip()
X_CLIENT_SECRET = os.environ.get("X_CLIENT_SECRET", "").strip()
X_REFRESH_TOKEN = os.environ.get("X_REFRESH_TOKEN", "").strip()
GH_SECRETS_TOKEN = os.environ.get("GH_SECRETS_TOKEN", "").strip()
LINE_CHANNEL_ACCESS_TOKEN = os.environ.get("LINE_CHANNEL_ACCESS_TOKEN", "").strip()
DISCORD_WEBHOOK_URL = os.environ.get("DISCORD_WEBHOOK_URL", "").strip()

now_jst = pd.Timestamp.now(tz='Asia/Tokyo')
today_jst = now_jst.tz_localize(None).normalize()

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

def normalize_ja_team(raw_name):
    s = unicodedata.normalize('NFKC', str(raw_name)).strip()
    s = re.sub(r'\s+', '', s)
    if s in ja_official_to_en:
        return ja_official_to_en[s]
    for k, v in sorted(ja_official_to_en.items(), key=lambda x: len(x[0]), reverse=True):
        if k in s:
            return v
    return None

def robust_date_parse(s):
    s1 = pd.to_datetime(s, format='%d/%m/%Y', errors='coerce')
    s2 = pd.to_datetime(s, format='%Y-%m-%d', errors='coerce')
    s3 = pd.to_datetime(s, format='%Y/%m/%d', errors='coerce')
    return s1.fillna(s2).fillna(s3).fillna(pd.to_datetime(s, errors='coerce'))

team_alias_map = {'Okayama': 'Fagiano Okayama'}

def clean_and_unify_teams(df, cols):
    if df.empty:
        return df
    for col in cols:
        if col in df.columns:
            df[col] = df[col].astype(str).str.replace(r'^[\s ]+|[\s ]+$', '', regex=True)
            df[col] = df[col].replace(team_alias_map)
    return df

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

df_master = clean_and_unify_teams(load_csv_safe('JPN.csv'), ['Home', 'Away'])
df_schedule = clean_and_unify_teams(load_csv_safe('J1_Schedule_2026_27.csv'), ['Home', 'Away'])
df_hist_xg = clean_and_unify_teams(load_csv_safe('years.xG.csv', required=False), ['Team'])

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

# --- 3. 時系列特徴量エンジニアリング（動的Eloレーティング ＋ リークなし直近成績） ---
league_avg_hg = df_train['HG'].mean() if df_train['HG'].mean() > 0 else 1.35
league_avg_ag = df_train['AG'].mean() if df_train['AG'].mean() > 0 else 1.15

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
            elo_ratings[t] = 0.78 * elo_ratings[t] + 0.22 * 1500.0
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

    feature_rows.append({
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
    })

    exp_h = 1.0 / (1.0 + 10.0 ** ((a_elo - (h_elo + 55.0)) / 400.0))
    act_h = 1.0 if hg > ag else (0.5 if hg == ag else 0.0)
    goal_diff = abs(hg - ag)
    mov_mult = np.log(goal_diff + 1.0) * 0.7 + 1.0
    k_factor = 24.0 * mov_mult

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

latest_date = df_train['Date_parsed'].max()
df_train['Days_Ago'] = (latest_date - df_train['Date_parsed']).dt.days
df_train['Weight'] = np.exp(-0.0025 * df_train['Days_Ago'])

df_train['Home_cat'] = df_train['Home'].astype('category')
df_train['Away_cat'] = df_train['Away'].astype('category')

FEATURE_COLS = [
    'Home_cat', 'Away_cat',
    'Home_Elo', 'Away_Elo', 'Elo_Diff',
    'Home_Hist_xG', 'Away_Hist_xG',
    'Home_GF5', 'Home_GA5', 'Home_Pts5',
    'Away_GF5', 'Away_GA5', 'Away_Pts5',
    'Home_Rest', 'Away_Rest', 'Rest_Diff'
]

params = {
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

model_home = lgb.LGBMRegressor(**params).fit(df_train[FEATURE_COLS], df_train['HG'], sample_weight=df_train['Weight'])
model_away = lgb.LGBMRegressor(**params).fit(df_train[FEATURE_COLS], df_train['AG'], sample_weight=df_train['Weight'])

# --- 4. 予測エンジン（Elo統合 ＋ 引き分け水増し継続 ＋ 自信度S/A/B判定） ---
def compute_score_and_outcome_probs(lambda_home, lambda_away):
    closeness = max(0.0, 1.0 - (abs(lambda_home - lambda_away) / 0.34))
    low_score_factor = 1.15 if (lambda_home + lambda_away) <= 2.35 else (1.05 if (lambda_home + lambda_away) <= 2.75 else 1.00)

    alpha = 0.14
    n_h, p_h = 1 / alpha, 1 / (1 + alpha * lambda_home)
    n_a, p_a = 1 / alpha, 1 / (1 + alpha * lambda_away)

    probs_arr = np.zeros(64)
    score_probs = {}
    idx = 0
    for hg in range(8):
        for ag in range(8):
            prob = nbinom.pmf(hg, n_h, p_h) * nbinom.pmf(ag, n_a, p_a)
            rho = 0.13
            if hg == 0 and ag == 0: prob *= max(0, 1 - lambda_home * lambda_away * rho)
            elif hg == 0 and ag == 1: prob *= max(0, 1 + lambda_home * rho)
            elif hg == 1 and ag == 0: prob *= max(0, 1 + lambda_away * rho)
            elif hg == 1 and ag == 1: prob *= max(0, 1 - rho)

            if hg == ag and closeness > 0:
                prob *= (1.0 + (0.76 * closeness * low_score_factor)) if hg <= 2 else (1.0 + 0.38 * closeness)

            if lambda_home >= lambda_away * 1.45 and hg >= ag + 2: prob *= 1.25
            elif lambda_away >= lambda_home * 1.45 and ag >= hg + 2: prob *= 1.25

            probs_arr[idx] = prob
            score_probs[f'{hg}-{ag}'] = prob
            idx += 1

    total_p = probs_arr.sum()
    probs_arr /= total_p

    win_p, draw_p, lose_p = 0.0, 0.0, 0.0
    for k in score_probs:
        score_probs[k] = (score_probs[k] / total_p) * 100
        hg, ag = map(int, k.split('-'))
        if hg > ag: win_p += score_probs[k]
        elif hg == ag: draw_p += score_probs[k]
        else: lose_p += score_probs[k]

    return win_p, draw_p, lose_p, score_probs, probs_arr

def predict_match_full(home_team, away_team, match_date):
    h_elo = elo_ratings.get(home_team, 1500.0)
    a_elo = elo_ratings.get(away_team, 1500.0)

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

    X_pred = pd.DataFrame([{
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
    }])
    X_pred['Home_cat'] = X_pred['Home_cat'].astype(df_train['Home_cat'].dtype)
    X_pred['Away_cat'] = X_pred['Away_cat'].astype(df_train['Away_cat'].dtype)

    try:
        lambda_home = float(model_home.predict(X_pred)[0])
        lambda_away = float(model_away.predict(X_pred)[0])
    except Exception:
        lambda_home, lambda_away = 1.35, 1.15

    elo_edge = np.clip((h_elo - a_elo) / 800.0, -0.22, 0.22)
    lambda_home = max(0.15, lambda_home * (1.0 + elo_edge * 0.5))
    lambda_away = max(0.15, lambda_away * (1.0 - elo_edge * 0.5))

    win_p, draw_p, lose_p, score_probs, probs_arr = compute_score_and_outcome_probs(lambda_home, lambda_away)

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
        'conf': conf_rank,
        'elo_h': round(h_elo),
        'elo_a': round(a_elo),
        'exp_goals': lambda_home + lambda_away,
        'top3': top3,
        'score_text': ', '.join([f"{k}({v:.0f}%)" for k, v in top3]),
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

# --- 6. 過去配信試合の結果反映チェック ＆ 節別正答率の自動計算・再集計 ---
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
saved_round_counts = {}
saved_round_last_date = {}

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
            act_res = 'H' if actual['HG'] > actual['AG'] else ('D' if actual['HG'] == actual['AG'] else 'A')
            is_hit = 1 if act_res == info['pred_res'] else 0
            round_eval_stats.setdefault(r_num, {'hits': 0, 'completed': 0})
            round_eval_stats[r_num]['hits'] += is_hit
            round_eval_stats[r_num]['completed'] += 1

pending_review_rounds = []
for r_num, st in round_eval_stats.items():
    total_in_round = len(df_sched_valid[df_sched_valid['Round_Num'] == r_num])
    saved_in_round = saved_round_counts.get(r_num, 0)
    base_total = saved_in_round if saved_in_round > 0 else total_in_round

    if base_total > 0 and st['completed'] >= max(1, int(base_total * 0.8)):
        rate = round((st['hits'] / st['completed']) * 100, 1)
        r_label = f"第{r_num}節"
        existing = df_acc[df_acc['節'] == r_label]
        existing_rate = pd.to_numeric(existing.iloc[0]['勝敗正答率(%)'], errors='coerce') if not existing.empty else np.nan
        if existing.empty or pd.isna(existing_rate) or float(existing_rate) != rate:
            df_acc = df_acc[df_acc['節'] != r_label].copy()
            new_acc = pd.DataFrame([{
                '節番号': r_num, '節': r_label, '勝敗正答率(%)': rate,
                '記録日': today_jst.strftime('%Y-%m-%d')
            }])
            df_acc = pd.concat([df_acc, new_acc], ignore_index=True)
            df_acc['節番号'] = pd.to_numeric(df_acc['節番号'], errors='coerce')
            df_acc = df_acc.dropna(subset=['節番号']).sort_values('節番号').reset_index(drop=True)
            df_acc['節番号'] = df_acc['節番号'].astype(int)
            df_acc.to_csv(acc_file, index=False, encoding='utf-8-sig')
            print(f"🎯 {r_label}の勝敗正答率（{rate}% / {st['completed']}試合消化）を記録・更新しました。")

        # 全試合反映完了、または8割以上反映＋最終試合日から3日経過でレビュー送信対象に
        last_dt = saved_round_last_date.get(r_num, today_jst)
        is_all_done = (st['completed'] >= base_total)
        is_settled = (st['completed'] >= max(1, int(base_total * 0.8)) and (today_jst - last_dt).days >= 3)
        if is_all_done or is_settled:
            pending_review_rounds.append(r_num)

# --- 6B. 試合終了後の予想結果レビュー自動通知（Discord ＆ 任意でLINE） ---
def format_review_pct(val, force_decimal=False):
    val_r = round(float(val), 1)
    if force_decimal:
        return f"{val_r:.1f}%"
    return f"{int(val_r)}%" if val_r.is_integer() else f"{val_r:.1f}%"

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

    review_text = (
        f"【J1 第{r_num}節 予想結果レビュー】\n"
        f"正答率：{format_review_pct(round_rate)}\n"
        f"{REVIEW_RECENT_LABEL}：{format_review_pct(recent5_avg, force_decimal=True)}"
    )

    with open('x_review.txt', 'w', encoding='utf-8') as f:
        f.write(review_text + '\n')

    if need_discord:
        try:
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
            lr_res = requests.post(
                "https://api.line.me/v2/bot/message/broadcast",
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {LINE_CHANNEL_ACCESS_TOKEN}"
                },
                json={"messages": [{"type": "text", "text": review_text}]},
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
target_rounds = sorted(target_matches['Round_Num'].unique().tolist())
round_title_str = "・".join([f"第{r}節" for r in target_rounds])

print(f"📅 ターゲット開催: {round_title_str}（{first_match_date.strftime('%Y-%m-%d')} 〜 {last_match_date.strftime('%Y-%m-%d')} / 全{len(target_matches)}試合）")

round_predictions = []
for _, row in target_matches.iterrows():
    r_num = int(row['Round_Num'])
    m_date_str = row['Date_parsed'].strftime('%Y-%m-%d')
    m_key = f"R{r_num}_{row['Home']}_{row['Away']}"
    res = predict_match_full(row['Home'], row['Away'], row['Date_parsed'])
    res['round_num'] = r_num
    res['date'] = m_date_str
    res['match_key'] = m_key
    probs_map = {'H': res['win'], 'D': res['draw'], 'A': res['lose']}
    res['pred_res'] = max(probs_map, key=probs_map.get)
    round_predictions.append(res)

# --- 8. 表画像（PNG）自動生成（添付デザイン完全再現版） ---
def generate_prediction_images(title_str, preds):
    n_rows = len(preds)
    base_fs = 18 if n_rows <= 5 else 15.5
    header_fs = 17 if n_rows <= 5 else 15.5

    # === 1枚目：勝率予想表 ===
    fig, ax = plt.subplots(figsize=(12, 6.75), dpi=180)
    ax.axis('off')
    fig.patch.set_facecolor('white')

    ax.add_patch(plt.Rectangle((0, 0.855), 1, 0.145, transform=ax.transAxes, color='#B80000', clip_on=False))
    ax.text(0.5, 0.928, f"【J1 {title_str} 勝率予想】", transform=ax.transAxes,
            color='white', fontsize=27, fontweight='bold', ha='center', va='center', fontproperties=jp_font_prop)

    col_labels = ["試合", "H（ホーム）", "D（引き分け）", "A（アウェイ）"]
    cell_text = [[p['match'], f"{round(p['win'])}%", f"{round(p['draw'])}%", f"{round(p['lose'])}%"] for p in preds]

    table = ax.table(cellText=cell_text, colLabels=col_labels, loc='center',
                     bbox=[0.01, 0.085, 0.98, 0.765], cellLoc='center', colWidths=[0.33, 0.22, 0.23, 0.22])
    table.auto_set_font_size(False)

    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor('#DDDDDD')
        cell.set_linewidth(0.8)
        txt = cell.get_text()
        if jp_font_prop:
            txt.set_fontproperties(jp_font_prop)
        if r == 0:
            cell.set_facecolor('#FFFFFF')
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
                cell.set_facecolor('#FFFFFF' if is_odd else '#EFEFEF')

            txt.set_fontsize(base_fs)
            txt.set_fontweight('bold')
            if c == 0:
                txt.set_color('#111111')
            else:
                vals = [round(preds[r-1]['win']), round(preds[r-1]['draw']), round(preds[r-1]['lose'])]
                max_v = max(vals)
                txt.set_color('#C00000' if vals[c-1] == max_v else '#111111')

    fig.canvas.draw()
    x_split = 0.01 + 0.98 * 0.33
    y_top = 0.085 + 0.765
    y_bot = 0.085
    y_head_bot = y_top - (0.765 / (n_rows + 1))
    ax.plot([0.01, 0.99], [y_head_bot, y_head_bot], transform=ax.transAxes, color='#B80000', linewidth=1.8, clip_on=False)
    ax.plot([x_split, x_split], [y_bot, y_top], transform=ax.transAxes, color='#B80000', linewidth=1.8, clip_on=False)

    ax.plot([0.19, 0.81], [0.068, 0.068], transform=ax.transAxes, color='#222222', linewidth=1.3, clip_on=False)
    ax.text(0.5, 0.038, "H: ホーム側の勝利   D: 引き分け   A: アウェイ側の勝利", transform=ax.transAxes,
            color='#111111', fontsize=14, fontweight='bold', ha='center', va='center', fontproperties=jp_font_prop)
    ax.plot([0.19, 0.81], [0.010, 0.010], transform=ax.transAxes, color='#222222', linewidth=1.3, clip_on=False)

    plt.savefig('win_prob.png', bbox_inches='tight', pad_inches=0.04)
    plt.close(fig)

    # === 2枚目：スコア予想表（スコア黒太字 ＋ パーセント赤太字） ===
    fig, ax = plt.subplots(figsize=(12, 6.75), dpi=180)
    ax.axis('off')
    fig.patch.set_facecolor('white')

    ax.add_patch(plt.Rectangle((0, 0.855), 1, 0.145, transform=ax.transAxes, color='#B80000', clip_on=False))
    ax.text(0.5, 0.928, f"【J1 {title_str} スコア予想】", transform=ax.transAxes,
            color='white', fontsize=27, fontweight='bold', ha='center', va='center', fontproperties=jp_font_prop)

    col_labels_s = ["試合", "1位予想", "2位予想", "3位予想"]
    cell_text_s = [[p['match'], "", "", ""] for p in preds]

    table_s = ax.table(cellText=cell_text_s, colLabels=col_labels_s, loc='center',
                       bbox=[0.01, 0.015, 0.98, 0.835], cellLoc='center', colWidths=[0.28, 0.24, 0.24, 0.24])
    table_s.auto_set_font_size(False)

    for (r, c), cell in table_s.get_celld().items():
        cell.set_edgecolor('#DDDDDD')
        cell.set_linewidth(0.8)
        txt = cell.get_text()
        if jp_font_prop:
            txt.set_fontproperties(jp_font_prop)
        if r == 0:
            cell.set_facecolor('#F9E1E1' if c == 1 else '#FFFFFF')
            txt.set_fontsize(header_fs)
            txt.set_fontweight('bold')
            txt.set_color('#111111')
        else:
            is_odd = (r % 2 == 1)
            if c == 1:
                cell.set_facecolor('#FDF0F0' if is_odd else '#F9E1E1')
            else:
                cell.set_facecolor('#FFFFFF' if is_odd else '#EFEFEF')
            if c == 0:
                txt.set_fontsize(base_fs)
                txt.set_fontweight('bold')
                txt.set_color('#111111')

    fig.canvas.draw()
    for r_idx, p in enumerate(preds):
        t3 = p['top3']
        for c_idx in range(1, 4):
            if c_idx - 1 >= len(t3):
                continue
            sc_str, sc_prob = t3[c_idx - 1]
            cell = table_s[(r_idx + 1, c_idx)]
            bbox = cell.get_bbox()
            cx = (bbox.x0 + bbox.x1) / 2.0
            cy = (bbox.y0 + bbox.y1) / 2.0
            ax.text(cx - 0.004, cy, sc_str, transform=ax.transAxes,
                    color='#111111', fontsize=base_fs, fontweight='bold', ha='right', va='center', fontproperties=jp_font_prop)
            ax.text(cx + 0.004, cy, f"({round(sc_prob)}%)", transform=ax.transAxes,
                    color='#C00000', fontsize=base_fs, fontweight='bold', ha='left', va='center', fontproperties=jp_font_prop)

    x_split_s = 0.01 + 0.98 * 0.28
    y_top_s = 0.015 + 0.835
    y_bot_s = 0.015
    y_head_bot_s = y_top_s - (0.835 / (n_rows + 1))
    ax.plot([0.01, 0.99], [y_head_bot_s, y_head_bot_s], transform=ax.transAxes, color='#B80000', linewidth=1.8, clip_on=False)
    ax.plot([x_split_s, x_split_s], [y_bot_s, y_top_s], transform=ax.transAxes, color='#B80000', linewidth=1.8, clip_on=False)

    plt.savefig('score_prob.png', bbox_inches='tight', pad_inches=0.04)
    plt.close(fig)
    print("🖼️ 表画像『win_prob.png』『score_prob.png』を自動生成しました。")

generate_prediction_images(round_title_str, round_predictions)

# --- X（旧Twitter）投稿文面の自動生成 ＆ x_post.txt への自動保存 ---
def build_x_post_text(title_str, preds, seed_date=None):
    seed_key = (seed_date or now_jst.strftime('%Y-%m-%d')) + title_str
    rng_word = random.Random(seed_key)

    team_top_probs = []
    for p in preds:
        if p['win'] >= p['lose']:
            team_top_probs.append((en_to_short.get(p['home_en'], p['home_en']), round(p['win'])))
        else:
            team_top_probs.append((en_to_short.get(p['away_en'], p['away_en']), round(p['lose'])))
    team_top_probs.sort(key=lambda x: x[1], reverse=True)

    over80 = [t for t, prob in team_top_probs if prob >= 80]
    over70 = [t for t, prob in team_top_probs if prob >= 70]
    best_t, best_p = team_top_probs[0]

    if len(over80) >= 2:
        line2 = rng_word.choice([
            f"🏆{over80[0]} & {over80[1]}は勝率 \"8割\" 超え！",
            f"🏆{over80[0]}と{over80[1]}が勝率 \"80%\" 突破の鉄板評価！",
            f"🏆AIが太鼓判！{over80[0]} & {over80[1]}は勝率8割超え！"
        ])
    elif len(over80) == 1:
        line2 = rng_word.choice([
            f"🏆{over80[0]}は勝率 \"8割\" 超え予測！死角なしか！？",
            f"🏆今節の絶対的本命は{over80[0]}！勝率 \"80%\" 超え！",
            f"🏆AIが導き出した本命は{over80[0]}（勝率{best_p}%）！"
        ])
    elif len(over70) >= 2:
        line2 = rng_word.choice([
            f"🏆{over70[0]} & {over70[1]}は勝率 \"7割\" 超え！",
            f"🏆{over70[0]}と{over70[1]}が勝率70%超えの有力予測！",
            f"🏆今節の軸は{over70[0]} & {over70[1]}！勝率7割超え！"
        ])
    elif len(over70) == 1:
        line2 = rng_word.choice([
            f"🏆{over70[0]}は勝率 \"7割\" 超え予測！勝利なるか！？",
            f"🏆今節の注目本命は{over70[0]}（勝率{best_p}%）！",
            f"🏆AI高評価の{over70[0]}、勝率 \"{best_p}%\" で白星発進か！？"
        ])
    else:
        line2 = rng_word.choice([
            f"🏆{best_t}の勝率は \"{best_p}%\" 予測！勝利なるか！？",
            f"🏆混戦模様の今節、最高勝率は{best_t}の \"{best_p}%\" ！",
            f"🏆波乱の予感も！？AI最高評価は{best_t}（{best_p}%）！"
        ])

    derby_candidates = []
    for p in preds:
        pair_key = frozenset([p['home_en'], p['away_en']])
        if pair_key in DERBY_PAIRS:
            h_s = en_to_short.get(p['home_en'], p['home_en'])
            a_s = en_to_short.get(p['away_en'], p['away_en'])
            derby_candidates.append((DERBY_PAIRS[pair_key], h_s, a_s))

    close_card = min(preds, key=lambda x: abs(x['win'] - x['lose']))
    win_lose_gap = abs(round(close_card['win']) - round(close_card['lose']))
    top_elo_card = max(preds, key=lambda x: x['elo_h'] + x['elo_a'])
    goal_fest_card = max(preds, key=lambda x: x['exp_goals'])

    if derby_candidates:
        d_name, dh, da = derby_candidates[0]
        line3 = rng_word.choice([
            f"🔥今節は【{d_name}】！勝利はどちらの手に！？",
            f"🔥激戦必至の【{d_name}】({dh}×{da})！AIの予測は！？",
            f"🔥プライドを懸けた【{d_name}】！白星を掴むのは！？",
            f"🔥注目の【{d_name}】開催！勝利の女神が微笑むのは！？"
        ])
    elif win_lose_gap <= 4:
        ch = en_to_short.get(close_card['home_en'], close_card['home_en'])
        ca = en_to_short.get(close_card['away_en'], close_card['away_en'])
        line3 = rng_word.choice([
            f"⚡「{ch} vs {ca}」は勝率差わずか{win_lose_gap}%の超拮抗カード！",
            f"⚖️AIも迷う大接戦！「{ch} vs {ca}」の行方は！？",
            f"🔥紙一重の勝負！「{ch} vs {ca}」は1点が勝敗を分けるか！？"
        ])
    elif (top_elo_card['elo_h'] + top_elo_card['elo_a']) >= 3120:
        eh = en_to_short.get(top_elo_card['home_en'], top_elo_card['home_en'])
        ea = en_to_short.get(top_elo_card['away_en'], top_elo_card['away_en'])
        line3 = rng_word.choice([
            f"👑ELO上位激突の頂上決戦！「{eh} vs {ea}」を制するのは！？",
            f"🔥実力伯仲のビッグマッチ！「{eh} vs {ea}」に注目！",
            f"⚔️強豪同士が激突！「{eh} vs {ea}」の勝敗予測は！？"
        ])
    elif goal_fest_card['exp_goals'] >= 2.85:
        gh = en_to_short.get(goal_fest_card['home_en'], goal_fest_card['home_en'])
        ga = en_to_short.get(goal_fest_card['away_en'], goal_fest_card['away_en'])
        line3 = rng_word.choice([
            f"⚽打ち合い必至のゴールラッシュ予想！「{gh} vs {ga}」に注目！",
            f"🔥攻撃陣爆発の予感！「{gh} vs {ga}」は乱打戦になるか！？"
        ])
    else:
        th = en_to_short.get(top_elo_card['home_en'], top_elo_card['home_en'])
        ta = en_to_short.get(top_elo_card['away_en'], top_elo_card['away_en'])
        line3 = rng_word.choice([
            f"🔥注目の一戦は「{th} vs {ta}」！勝利はどちらの手に！？",
            f"⚔️見逃せない「{th} vs {ta}」！AIが導く勝敗＆スコアは！？",
            f"📢全試合の勝率＆ピタリスコア予測を公開！今節の注目は{th}×{ta}！"
        ])

    post = f"【J1 {title_str} 勝率&スコア予想】\n{line2}\n{line3}\n#Jリーグ #J1 #ヤタガラスAI"
    if len(post) > 138:
        post = f"【J1 {title_str} 勝率&スコア予想】\n{line2}\n#Jリーグ #J1 #ヤタガラスAI"
    return post

x_post_text_latest = build_x_post_text(
    round_title_str, round_predictions, first_match_date.strftime('%Y-%m-%d')
)
with open('x_post.txt', 'w', encoding='utf-8') as f:
    f.write(x_post_text_latest + '\n')
print("📝 X投稿用の文面『x_post.txt』を自動生成しました。")

# --- 9. 開催初日朝7時台の自動検知 ＆ LINE ＆ Discord ＆ X 自動配信 ---
is_delivery_window = first_match_date <= today_jst <= last_match_date
unsent_line = [p for p in round_predictions if p['match_key'] not in state['notified_matches']]
unsent_discord = [p for p in round_predictions if p['match_key'] not in state['discord_notified_matches']]
unsent_x = [p for p in round_predictions if p['match_key'] not in state['x_notified_matches']]

# 9A. LINE公式アカウントへの配信
if is_delivery_window and unsent_line:
    unsent_rounds = sorted(list(set(p['round_num'] for p in unsent_line)))
    unsent_title = "・".join([f"第{r}節" for r in unsent_rounds])
    print(f"🚀 {unsent_title}（LINE未配信 {len(unsent_line)}試合）の配信タイミングを検知しました！")

    if LINE_CHANNEL_ACCESS_TOKEN:
        msg1_lines = [f"【J1 {unsent_title} 最新予想】", "【勝率予想】"]
        for p in unsent_line:
            prefix = f"[第{p['round_num']}節] " if len(unsent_rounds) > 1 else ""
            msg1_lines.append(f"{prefix}{p['match']}\nH:{p['win']:.0f}% D:{p['draw']:.0f}% A:{p['lose']:.0f}%")
        msg1_lines.append("\nH:ホーム側勝利の予想確率")
        msg1_lines.append("D:引き分けの予想確率")
        msg1_lines.append("A:アウェイ側勝利の予想確率")
        msg1_text = "\n".join(msg1_lines)

        msg2_lines = ["【スコア予想】"]
        for p in unsent_line:
            prefix = f"[第{p['round_num']}節] " if len(unsent_rounds) > 1 else ""
            msg2_lines.append(f"{prefix}{p['match']}\n{p['score_text']}")
        msg2_text = "\n".join(msg2_lines)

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
            print("✅ LINE公式アカウントへ2通分割で自動配信しました！")
        except Exception as e:
            print(f"⚠️ LINE送信エラー: {e}")
    else:
        print("ℹ️ LINE_CHANNEL_ACCESS_TOKEN 未設定のためLINE送信はスキップしました。")

    for p in unsent_line:
        state['notified_matches'].append(p['match_key'])
        state['saved_matches'][p['match_key']] = {
            'round_num': p['round_num'],
            'date': p['date'],
            'home_en': p['home_en'],
            'away_en': p['away_en'],
            'match': p['match'],
            'pred_res': p['pred_res'],
            'conf': p['conf']
        }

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

# --- 10. シーズン優勝シミュレーター（5,000回計算・Googleサイト用） ---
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
rem_matches = df_sched_valid[~sched_pairs.isin(played_pairs)].copy()

rng = np.random.default_rng(42)
sim_pts = np.tile(curr_pts, (N_SIMULATIONS, 1))
sim_gd = np.tile(curr_gd, (N_SIMULATIONS, 1))
sim_gf = np.tile(curr_gf, (N_SIMULATIONS, 1))

for _, row in rem_matches.iterrows():
    hi, ai = team_to_idx[str(row['Home'])], team_to_idx[str(row['Away'])]
    probs = predict_match_full(str(row['Home']), str(row['Away']), row['Date_parsed'])['probs_arr']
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

print(f"🏆 シーズン優勝シミュレーター ＆ ELOパワーランキングの計算が完了しました。")

# --- 11. 状態保存 ＆ Googleサイト自動更新用JSONの出力 ---
with open(state_file, 'w', encoding='utf-8') as f:
    json.dump(state, f, ensure_ascii=False, indent=2)

avg_acc = round(float(df_acc['勝敗正答率(%)'].mean()), 1) if not df_acc.empty else None
acc_records = df_acc.to_dict(orient='records') if not df_acc.empty else []

site_data = {
    'updated_at': now_jst.strftime('%Y-%m-%d %H:%M'),
    'round_num': target_rounds[0] if len(target_rounds) == 1 else round_title_str,
    'rem_matches_count': int(len(rem_matches)),
    'predictions': [
        {
            'match': p['match'],
            'conf': p['conf'],
            'win': round(p['win']),
            'draw': round(p['draw']),
            'lose': round(p['lose']),
            'score': p['score_text']
        }
        for p in round_predictions
    ],
    'elo_ranking': df_elo_rank[['rank', 'team', 'elo', 'diff', 'played', 'curr_pts']].to_dict(orient='records'),
    'simulation': df_sim[['rank', 'team', 'played', 'curr_pts', 'add_pts', 'exp_pts', 'win_title', 'top3', 'relegation']].to_dict(orient='records'),
    'accuracy': {
        'average': avg_acc,
        'rounds': acc_records
    }
}

with open('site_data.json', 'w', encoding='utf-8') as f:
    json.dump(site_data, f, ensure_ascii=False, indent=2)

print("💾 Googleサイト自動更新用『site_data.json』と『auto_state.json』を保存しました！")
