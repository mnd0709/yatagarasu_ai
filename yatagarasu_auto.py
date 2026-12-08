# =========================================================
# ヤタガラスAI 完全自律型パイプライン (GitHub Actions対応)
# Version: v2.0 Full-Auto (Engine v1.5.1 + Simulator v1.0.4)
# =========================================================
import os
import re
import json
import warnings
import requests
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
print('🤖 【ヤタガラスAI】 完全自律型システム 起動')
print('=========================================================\n')

# --- 0. 設定値 ＆ 環境変数（GitHub Secretsから自動読み込み） ---
JPN_URL = "https://football-data.co.uk/new/JPN.csv"
LINE_INVITE_URL = "https://lin.ee/TxOkioS"
N_SIMULATIONS = 5000

X_API_KEY = os.environ.get("X_API_KEY", "").strip()
X_API_SECRET = os.environ.get("X_API_SECRET", "").strip()
X_ACCESS_TOKEN = os.environ.get("X_ACCESS_TOKEN", "").strip()
X_ACCESS_SECRET = os.environ.get("X_ACCESS_SECRET", "").strip()
LINE_CHANNEL_ACCESS_TOKEN = os.environ.get("LINE_CHANNEL_ACCESS_TOKEN", "").strip()

now_jst = pd.Timestamp.now(tz='Asia/Tokyo')
today_jst = now_jst.tz_localize(None).normalize()

# --- 日本語フォント自動設定（Linux / Windows / Mac対応） ---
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

# --- ユーティリティ関数 ---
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

# --- 1. ネット上から最新の JPN.csv を自動ダウンロード ---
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

fetch_latest_jpn()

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
df_form = clean_and_unify_teams(load_csv_safe('J1scores.csv', required=False), ['Team'])
df_xg = clean_and_unify_teams(load_csv_safe('J1_xG_Data.csv', required=False), ['Team'])
df_hist_xg = clean_and_unify_teams(load_csv_safe('years.xG.csv', required=False), ['Team'])

if df_master.empty or df_schedule.empty:
    raise SystemExit("必須ファイル（JPN.csv または J1_Schedule_2026_27.csv）がありません。")

# --- 2. データの前処理 ＆ 節番号の自動割り当て ---
df_master['Date_parsed'] = robust_date_parse(df_master['Date'])
df_schedule['Date_parsed'] = robust_date_parse(df_schedule['Date'])

df_train = df_master.dropna(subset=['Date_parsed', 'HG', 'AG', 'Home', 'Away']).sort_values('Date_parsed').copy()
df_sched_valid = df_schedule.dropna(subset=['Date_parsed', 'Home', 'Away']).sort_values('Date_parsed').copy()

# スケジュールを日付間隔（3日以上空いたら次の節）で自動的に節番号へグループ化
df_sched_valid['gap'] = df_sched_valid['Date_parsed'].diff().dt.days.fillna(0)
df_sched_valid['Round_Num'] = (df_sched_valid['gap'] >= 3).cumsum() + 1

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

# --- 3. LightGBM 学習 ---
latest_date = df_train['Date_parsed'].max()
df_train['Days_Ago'] = (latest_date - df_train['Date_parsed']).dt.days
df_train['Weight'] = np.exp(-0.0035 * df_train['Days_Ago'])
df_train['Home_Hist_xG'] = df_train['Home'].map(hist_xg_dict).fillna(1.3)
df_train['Away_Hist_xG'] = df_train['Away'].map(hist_xg_dict).fillna(1.3)

df_train = pd.merge(df_train, df_team_dates[['Date_parsed', 'Team', 'Rest_Days']],
                    left_on=['Date_parsed', 'Home'], right_on=['Date_parsed', 'Team'], how='left').rename(columns={'Rest_Days': 'Home_Rest'}).drop(columns=['Team'])
df_train = pd.merge(df_train, df_team_dates[['Date_parsed', 'Team', 'Rest_Days']],
                    left_on=['Date_parsed', 'Away'], right_on=['Date_parsed', 'Team'], how='left').rename(columns={'Rest_Days': 'Away_Rest'}).drop(columns=['Team'])
df_train['Home_Rest'] = df_train['Home_Rest'].fillna(7)
df_train['Away_Rest'] = df_train['Away_Rest'].fillna(7)

league_avg_hg = df_train['HG'].mean() if df_train['HG'].mean() > 0 else 1.35
league_avg_ag = df_train['AG'].mean() if df_train['AG'].mean() > 0 else 1.15
league_avg_goals = (league_avg_hg + league_avg_ag) / 2

home_stats = df_train[['Date_parsed', 'Home', 'HG', 'AG']].rename(columns={'Home': 'Team', 'HG': 'GF', 'AG': 'GA'})
away_stats = df_train[['Date_parsed', 'Away', 'AG', 'HG']].rename(columns={'Away': 'Team', 'AG': 'GF', 'HG': 'GA'})
all_team_stats = pd.concat([home_stats, away_stats]).sort_values(['Team', 'Date_parsed'])

recent_5 = all_team_stats.groupby('Team').tail(5)
agg_all = recent_5.groupby('Team').agg(cnt=('GF', 'count'), sum_gf=('GF', 'sum'), sum_ga=('GA', 'sum'))
recent_gf_dict = ((agg_all['sum_gf'] + np.maximum(0, 5 - agg_all['cnt']) * league_avg_goals) / np.maximum(5, agg_all['cnt'])).to_dict()
recent_ga_dict = ((agg_all['sum_ga'] + np.maximum(0, 5 - agg_all['cnt']) * league_avg_goals) / np.maximum(5, agg_all['cnt'])).to_dict()

recent_h4 = df_train.groupby('Home').tail(4)
agg_h = recent_h4.groupby('Home').agg(cnt=('HG', 'count'), sum_gf=('HG', 'sum'), sum_ga=('AG', 'sum'))
home_gf_dict = ((agg_h['sum_gf'] + np.maximum(0, 4 - agg_h['cnt']) * league_avg_hg) / np.maximum(4, agg_h['cnt'])).to_dict()
home_ga_dict = ((agg_h['sum_ga'] + np.maximum(0, 4 - agg_h['cnt']) * league_avg_ag) / np.maximum(4, agg_h['cnt'])).to_dict()

recent_a4 = df_train.groupby('Away').tail(4)
agg_a = recent_a4.groupby('Away').agg(cnt=('AG', 'count'), sum_gf=('AG', 'sum'), sum_ga=('HG', 'sum'))
away_gf_dict = ((agg_a['sum_gf'] + np.maximum(0, 4 - agg_a['cnt']) * league_avg_ag) / np.maximum(4, agg_a['cnt'])).to_dict()
away_ga_dict = ((agg_a['sum_ga'] + np.maximum(0, 4 - agg_a['cnt']) * league_avg_hg) / np.maximum(4, agg_a['cnt'])).to_dict()

# --- ★ ローカルCSV不要！JPN.csvから調子スコアとxG差分を自動計算 ---
form_data = {}
if not df_form.empty and 'Score' in df_form.columns:
    form_data = dict(zip(df_form['Team'], df_form['Score'].fillna(0)))
else:
    # 直近5試合の勝ち点と得失点から調子スコア(-1.0〜+1.0)を自動算出
    for team, grp in recent_5.groupby('Team'):
        pts = np.where(grp['GF'] > grp['GA'], 3, np.where(grp['GF'] == grp['GA'], 1, 0)).mean()
        gd = (grp['GF'] - grp['GA']).mean()
        form_data[team] = np.clip(((pts - 1.35) / 1.65) * 0.7 + (gd / 2.5) * 0.3, -1.0, 1.0)

xg_diff_data = {}
if not df_xg.empty and 'Diff' in df_xg.columns:
    xg_diff_data = dict(zip(df_xg['Team'], df_xg['Diff'].fillna(0)))
else:
    # 直近5試合の得失点とシュート実績（あれば）からxG乖離を自動推定
    for team, grp in recent_5.groupby('Team'):
        hist_exp = hist_xg_dict.get(team, league_avg_goals)
        actual_gf = grp['GF'].mean()
        xg_diff_data[team] = np.clip((actual_gf - hist_exp) * 0.5, -0.8, 0.8)

df_train['Home'] = df_train['Home'].astype('category')
df_train['Away'] = df_train['Away'].astype('category')
X_train = df_train[['Home', 'Away', 'Home_Hist_xG', 'Away_Hist_xG', 'Home_Rest', 'Away_Rest']]
params = {'objective': 'poisson', 'learning_rate': 0.05, 'num_leaves': 15, 'verbose': -1, 'random_state': 42}

model_home = lgb.LGBMRegressor(**params).fit(X_train, df_train['HG'], sample_weight=df_train['Weight'])
model_away = lgb.LGBMRegressor(**params).fit(X_train, df_train['AG'], sample_weight=df_train['Weight'])

# --- 4. 予測エンジン（v1.5.1） ---
def predict_match_full(home_team, away_team, match_date):
    h_hist_xg = hist_xg_dict.get(home_team, 1.3)
    a_hist_xg = hist_xg_dict.get(away_team, 1.3)

    try: h_rest = df_team_dates[(df_team_dates['Team'] == home_team) & (df_team_dates['Date_parsed'] == match_date)]['Rest_Days'].values[0]
    except: h_rest = 7
    try: a_rest = df_team_dates[(df_team_dates['Team'] == away_team) & (df_team_dates['Date_parsed'] == match_date)]['Rest_Days'].values[0]
    except: a_rest = 7

    X_pred = pd.DataFrame({
        'Home': [home_team], 'Away': [away_team],
        'Home_Hist_xG': [h_hist_xg], 'Away_Hist_xG': [a_hist_xg],
        'Home_Rest': [h_rest], 'Away_Rest': [a_rest]
    })
    X_pred['Home'] = X_pred['Home'].astype(df_train['Home'].dtype)
    X_pred['Away'] = X_pred['Away'].astype(df_train['Away'].dtype)

    try:
        lambda_home = model_home.predict(X_pred)[0]
        lambda_away = model_away.predict(X_pred)[0]
    except:
        lambda_home, lambda_away = 1.3, 1.1

    rest_adj_h = 0.05 if h_rest >= 14 else (-0.05 if h_rest <= 3 else 0)
    rest_adj_a = 0.05 if a_rest >= 14 else (-0.05 if a_rest <= 3 else 0)

    adj_h = (form_data.get(home_team, 0) * 0.12) + (-xg_diff_data.get(home_team, 0) * 0.18) + rest_adj_h
    adj_a = (form_data.get(away_team, 0) * 0.12) + (-xg_diff_data.get(away_team, 0) * 0.18) + rest_adj_a

    h_att_idx = np.clip(0.6 * (home_gf_dict.get(home_team, league_avg_hg) / league_avg_hg) + 0.4 * (recent_gf_dict.get(home_team, league_avg_goals) / league_avg_goals), 0.70, 1.35)
    h_def_idx = np.clip(0.6 * (home_ga_dict.get(home_team, league_avg_ag) / league_avg_ag) + 0.4 * (recent_ga_dict.get(home_team, league_avg_goals) / league_avg_goals), 0.70, 1.35)
    a_att_idx = np.clip(0.6 * (away_gf_dict.get(away_team, league_avg_ag) / league_avg_ag) + 0.4 * (recent_gf_dict.get(away_team, league_avg_goals) / league_avg_goals), 0.70, 1.35)
    a_def_idx = np.clip(0.6 * (away_ga_dict.get(away_team, league_avg_hg) / league_avg_hg) + 0.4 * (recent_ga_dict.get(away_team, league_avg_goals) / league_avg_goals), 0.70, 1.35)

    lambda_home = max(0.1, lambda_home * (1 + adj_h) * (0.75 + 0.25 * (h_att_idx * a_def_idx)))
    lambda_away = max(0.1, lambda_away * (1 + adj_a) * (0.75 + 0.25 * (a_att_idx * h_def_idx)))

    closeness = max(0.0, 1.0 - (abs(lambda_home - lambda_away) / 0.40))
    low_score_factor = 1.15 if (lambda_home + lambda_away) <= 2.4 else (1.05 if (lambda_home + lambda_away) <= 2.8 else 1.00)

    alpha = 0.15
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
                prob *= (1.0 + (0.98 * closeness * low_score_factor)) if hg <= 2 else (1.0 + 0.45 * closeness)

            if lambda_home >= lambda_away * 1.5 and hg >= ag + 2: prob *= 1.35
            elif lambda_away >= lambda_home * 1.5 and ag >= hg + 2: prob *= 1.35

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

    top3 = sorted(score_probs.items(), key=lambda x: x[1], reverse=True)[:3]
    return {
        'home_en': home_team,
        'away_en': away_team,
        'match': f"{en_to_ja.get(home_team, home_team)} vs {en_to_ja.get(away_team, away_team)}",
        'win': win_p,
        'draw': draw_p,
        'lose': lose_p,
        'top3': top3,
        'score_text': ', '.join([f"{k}({v:.0f}%)" for k, v in top3]),
        'probs_arr': probs_arr
    }

# --- 5. 状態管理ファイル（配信済み節・結果待ち節）の読み込み ---
state_file = 'auto_state.json'
if os.path.exists(state_file):
    with open(state_file, 'r', encoding='utf-8') as f:
        state = json.load(f)
else:
    state = {'notified_rounds': [], 'evaluated_rounds': [], 'saved_predictions': {}}

# --- 6. 過去配信節の結果反映チェック（JPN.csv更新の自動検知 ＆ 正答率記録） ---
acc_file = 'round_accuracy_log.csv'
if os.path.exists(acc_file):
    df_acc = load_csv_safe(acc_file, required=False)
else:
    df_acc = pd.DataFrame(columns=['節番号', '節', '勝敗正答率(%)', '記録日'])

for r_str, preds_list in list(state.get('saved_predictions', {}).items()):
    r_num = int(r_str)
    if r_num in state['evaluated_rounds']:
        continue

    hits, completed = 0, 0
    for p in preds_list:
        p_date = pd.to_datetime(p['date'])
        cand = df_train[(df_train['Home'] == p['home_en']) & (df_train['Away'] == p['away_en'])].copy()
        if not cand.empty:
            cand['diff'] = (cand['Date_parsed'] - p_date).abs().dt.days
            matched = cand[cand['diff'] <= 3]
            if not matched.empty:
                actual = matched.iloc[0]
                act_res = 'H' if actual['HG'] > actual['AG'] else ('D' if actual['HG'] == actual['AG'] else 'A')
                if act_res == p['pred_res']:
                    hits += 1
                completed += 1

    # その節の8割以上の試合結果がJPN.csvに反映されたら正答率を確定記録
    if completed >= max(1, int(len(preds_list) * 0.8)):
        rate = round((hits / completed) * 100, 1)
        r_label = f"第{r_num}節"
        df_acc = df_acc[df_acc['節'] != r_label].copy()
        new_acc = pd.DataFrame([{
            '節番号': r_num, '節': r_label, '勝敗正答率(%)': rate,
            '記録日': today_jst.strftime('%Y-%m-%d')
        }])
        df_acc = pd.concat([df_acc, new_acc], ignore_index=True).sort_values('節番号').reset_index(drop=True)
        df_acc.to_csv(acc_file, index=False, encoding='utf-8-sig')
        state['evaluated_rounds'].append(r_num)
        print(f"🎯 結果更新を自動検知！{r_label}の勝敗正答率（{rate}%）を記録しました。")

# --- 7. 次節の抽出 ＆ 赤白の表画像（PNG）自動生成 ---
# 本日以降の未消化試合を含む最も近い節を取得
upcoming_sched = df_sched_valid[df_sched_valid['Date_parsed'] >= today_jst].copy()
if upcoming_sched.empty:
    upcoming_sched = df_sched_valid.tail(10).copy()

target_round_num = int(upcoming_sched['Round_Num'].iloc[0])
round_matches = df_sched_valid[df_sched_valid['Round_Num'] == target_round_num].copy()
first_match_date = round_matches['Date_parsed'].min()
last_match_date = round_matches['Date_parsed'].max()

print(f"📅 ターゲット節: 第{target_round_num}節（{first_match_date.strftime('%Y-%m-%d')} 〜 {last_match_date.strftime('%Y-%m-%d')}）")

round_predictions = []
for _, row in round_matches.iterrows():
    res = predict_match_full(row['Home'], row['Away'], row['Date_parsed'])
    res['date'] = row['Date_parsed'].strftime('%Y-%m-%d')
    probs_map = {'H': res['win'], 'D': res['draw'], 'A': res['lose']}
    res['pred_res'] = max(probs_map, key=probs_map.get)
    round_predictions.append(res)

# 赤白表画像の自動生成関数
def generate_prediction_images(round_num, preds):
    # 1) 勝率予想画像 (win_prob.png)
    fig, ax = plt.subplots(figsize=(12, 6.75), dpi=160)
    ax.axis('off')
    fig.patch.set_facecolor('white')

    # 赤いタイトルバー
    ax.add_patch(plt.Rectangle((0, 0.86), 1, 0.14, transform=ax.transAxes, color='#B80000', clip_on=False))
    ax.text(0.5, 0.93, f"【J1 第{round_num}節 勝率予想】", transform=ax.transAxes,
            color='white', fontsize=24, fontweight='bold', ha='center', va='center', fontproperties=jp_font_prop)

    # テーブルデータ作成
    col_labels = ["試合", "H (ホーム)", "D (引き分け)", "A (アウェイ)"]
    cell_text = []
    for p in preds:
        cell_text.append([p['match'], f"{p['win']:.0f}%", f"{p['draw']:.0f}%", f"{p['lose']:.0f}%"])

    table = ax.table(cellText=cell_text, colLabels=col_labels, loc='center',
                     bbox=[0.02, 0.08, 0.96, 0.77], cellLoc='center', colWidths=[0.34, 0.22, 0.22, 0.22])
    table.auto_set_font_size(False)

    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor('#CCCCCC')
        cell.set_linewidth(0.8)
        txt = cell.get_text()
        if jp_font_prop:
            txt.set_fontproperties(jp_font_prop)
        if r == 0:
            cell.set_facecolor('#FFFFFF')
            cell.set_edgecolor('#B80000')
            cell.set_linewidth(1.5)
            txt.set_fontsize(15)
            txt.set_fontweight('bold')
            txt.set_color('#111111')
        else:
            bg = '#FFFFFF' if r % 2 == 1 else '#EFEFEF'
            cell.set_facecolor(bg)
            txt.set_fontsize(16)
            txt.set_fontweight('bold')
            if c == 0:
                txt.set_color('#111111')
            else:
                vals = [round(preds[r-1]['win']), round(preds[r-1]['draw']), round(preds[r-1]['lose'])]
                max_v = max(vals)
                txt.set_color('#C00000' if vals[c-1] == max_v else '#222222')

    ax.text(0.5, 0.03, "H: ホーム側の勝利   D: 引き分け   A: アウェイ側の勝利", transform=ax.transAxes,
            color='#111111', fontsize=13, fontweight='bold', ha='center', va='center', fontproperties=jp_font_prop)
    plt.savefig('win_prob.png', bbox_inches='tight', pad_inches=0.05)
    plt.close(fig)

    # 2) スコア予想画像 (score_prob.png)
    fig, ax = plt.subplots(figsize=(12, 6.75), dpi=160)
    ax.axis('off')
    fig.patch.set_facecolor('white')

    ax.add_patch(plt.Rectangle((0, 0.86), 1, 0.14, transform=ax.transAxes, color='#B80000', clip_on=False))
    ax.text(0.5, 0.93, f"【J1 第{round_num}節 スコア予想】", transform=ax.transAxes,
            color='white', fontsize=24, fontweight='bold', ha='center', va='center', fontproperties=jp_font_prop)

    col_labels_s = ["試合", "1位予想", "2位予想", "3位予想"]
    cell_text_s = []
    for p in preds:
        t3 = p['top3']
        s1 = f"{t3[0][0]} ({t3[0][1]:.0f}%)" if len(t3) > 0 else "-"
        s2 = f"{t3[1][0]} ({t3[1][1]:.0f}%)" if len(t3) > 1 else "-"
        s3 = f"{t3[2][0]} ({t3[2][1]:.0f}%)" if len(t3) > 2 else "-"
        cell_text_s.append([p['match'], s1, s2, s3])

    table_s = ax.table(cellText=cell_text_s, colLabels=col_labels_s, loc='center',
                       bbox=[0.02, 0.04, 0.96, 0.81], cellLoc='center', colWidths=[0.28, 0.24, 0.24, 0.24])
    table_s.auto_set_font_size(False)

    for (r, c), cell in table_s.get_celld().items():
        cell.set_edgecolor('#CCCCCC')
        cell.set_linewidth(0.8)
        txt = cell.get_text()
        if jp_font_prop:
            txt.set_fontproperties(jp_font_prop)
        if r == 0:
            cell.set_facecolor('#FFFFFF')
            cell.set_edgecolor('#B80000')
            cell.set_linewidth(1.5)
            txt.set_fontsize(15)
            txt.set_fontweight('bold')
            txt.set_color('#111111')
        else:
            bg = '#FFFFFF' if r % 2 == 1 else '#EFEFEF'
            cell.set_facecolor(bg)
            txt.set_fontsize(15)
            txt.set_fontweight('bold')
            txt.set_color('#111111' if c == 0 else '#C00000')

    plt.savefig('score_prob.png', bbox_inches='tight', pad_inches=0.05)
    plt.close(fig)
    print("🖼️ 表画像『win_prob.png』『score_prob.png』を自動生成しました。")

generate_prediction_images(target_round_num, round_predictions)

# --- 8. 試合前日〜当日の自動検知 ＆ X・LINE自動配信 ---
is_delivery_window = (first_match_date - pd.Timedelta(days=1)) <= today_jst <= last_match_date
already_notified = (target_round_num in state['notified_rounds'])

if is_delivery_window and not already_notified:
    print(f"🚀 第{target_round_num}節の配信タイミングを検知しました！XとLINEへ自動送信します...")

    # A. LINE 2通分割送信（1通目：勝率予想、2通目：スコア予想）
    if LINE_CHANNEL_ACCESS_TOKEN:
        msg1_lines = [f"【J1 第{target_round_num}節 勝率予想】", "ヤタガラスAIによる全試合の勝率予測です⚽️\n"]
        for p in round_predictions:
            msg1_lines.append(f"{p['match']}\nH:{p['win']:.0f}% D:{p['draw']:.0f}% A:{p['lose']:.0f}%")
        msg1_lines.append("\nH:ホーム勝利 D:引き分け A:アウェイ勝利")
        msg1_text = "\n".join(msg1_lines)

        msg2_lines = [f"【J1 第{target_round_num}節 スコア予想Top3】", "AIが算出した出現確率上位スコアです🎯\n"]
        for p in round_predictions:
            msg2_lines.append(f"{p['match']}\n{p['score_text']}")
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

    # B. X（Twitter）自動ポスト（勝率予想画像1枚 ＋ LINE誘導）
    if X_API_KEY and X_API_SECRET and X_ACCESS_TOKEN and X_ACCESS_SECRET:
        try:
            import tweepy
            # ハイライト抽出（一番勝率が高いチーム）
            best_p = max(round_predictions, key=lambda x: max(x['win'], x['lose']))
            top_team = best_p['match'].split(' vs ')[0] if best_p['win'] >= best_p['lose'] else best_p['match'].split(' vs ')[1]
            top_val = max(best_p['win'], best_p['lose'])

            tweet_text = (
                f"【J1 第{target_round_num}節 勝率予想】\n"
                f"🏆今節の最有力は {top_team}（勝率{top_val:.0f}%）！\n"
                f"過去実績×xG×疲労度から全試合の勝率を算出しました⚽️\n\n"
                f"全試合の『ピタリスコア予想Top3』はLINE友だち限定で配信中👇\n"
                f"{LINE_INVITE_URL}\n"
                f"#Jリーグ #J1"
            )

            auth = tweepy.OAuth1UserHandler(X_API_KEY, X_API_SECRET, X_ACCESS_TOKEN, X_ACCESS_SECRET)
            api_v1 = tweepy.API(auth)
            media = api_v1.media_upload(filename="win_prob.png")

            client_v2 = tweepy.Client(
                consumer_key=X_API_KEY, consumer_secret=X_API_SECRET,
                access_token=X_ACCESS_TOKEN, access_token_secret=X_ACCESS_SECRET
            )
            client_v2.create_tweet(text=tweet_text, media_ids=[media.media_id])
            print("✅ X（Twitter）へ勝率予想画像を自動ポストしました！")
        except Exception as e:
            print(f"⚠️ X投稿エラー: {e}")
    else:
        print("ℹ️ X APIキー未設定のためX投稿はスキップしました。")

    # 配信済みとして記録し、結果答え合わせ用に予測を保存
    state['notified_rounds'].append(target_round_num)
    state['saved_predictions'][str(target_round_num)] = [
        {
            'date': p['date'],
            'home_en': p['home_en'],
            'away_en': p['away_en'],
            'match': p['match'],
            'pred_res': p['pred_res']
        }
        for p in round_predictions
    ]
else:
    print(f"ℹ️ 本日は配信タイミング外、または第{target_round_num}節は配信済みです。")

# --- 9. シーズン順位シミュレーター（5,000回計算） ---
sched_min_date = df_sched_valid['Date_parsed'].min()
season_start = pd.Timestamp('2026-08-01') if (pd.notna(sched_min_date) and sched_min_date >= pd.Timestamp('2026-08-01')) else sched_min_date
df_season_played = df_train[df_train['Date_parsed'] >= season_start].copy()

all_teams = sorted(list(set(df_sched_valid['Home']) | set(df_sched_valid['Away']) | set(df_season_played['Home']) | set(df_season_played['Away'])))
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

played_keys = set(df_season_played['Date_parsed'].dt.strftime('%Y-%m-%d') + "_" + df_season_played['Home'] + "_" + df_season_played['Away'])
sched_keys = df_sched_valid['Date_parsed'].dt.strftime('%Y-%m-%d') + "_" + df_sched_valid['Home'] + "_" + df_sched_valid['Away']
rem_matches = df_sched_valid[~sched_keys.isin(played_keys)].copy()

rng = np.random.default_rng(42)
sim_pts = np.tile(curr_pts, (N_SIMULATIONS, 1))
sim_gd = np.tile(curr_gd, (N_SIMULATIONS, 1))
sim_gf = np.tile(curr_gf, (N_SIMULATIONS, 1))

for _, row in rem_matches.iterrows():
    hi, ai = team_to_idx[row['Home']], team_to_idx[row['Away']]
    probs = predict_match_full(row['Home'], row['Away'], row['Date_parsed'])['probs_arr']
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
for i, team in enumerate(all_teams):
    tr = ranks[:, i]
    exp_p = float(np.mean(sim_pts[:, i]))
    sim_rows.append({
        'team': en_to_ja.get(team, team),
        'played': int(curr_played[i]),
        'curr_pts': int(curr_pts[i]),
        'add_pts': round(exp_p - curr_pts[i], 1),
        'exp_pts': round(exp_p, 1),
        'exp_rank': float(np.mean(tr)),
        'win_title': round(float(np.mean(tr == 1) * 100), 1),
        'top3': round(float(np.mean(tr <= 3) * 100), 1),
        'relegation': round(float(np.mean(tr >= 18) * 100), 1)
    })

df_sim = pd.DataFrame(sim_rows).sort_values(['exp_rank', 'exp_pts'], ascending=[True, False]).reset_index(drop=True)
df_sim['rank'] = df_sim.index + 1

# --- 10. 状態保存 ＆ Googleサイト自動更新用JSONの出力 ---
with open(state_file, 'w', encoding='utf-8') as f:
    json.dump(state, f, ensure_ascii=False, indent=2)

avg_acc = round(float(df_acc['勝敗正答率(%)'].mean()), 1) if not df_acc.empty else None
acc_records = df_acc.to_dict(orient='records') if not df_acc.empty else []

site_data = {
    'updated_at': now_jst.strftime('%Y-%m-%d %H:%M'),
    'round_num': target_round_num,
    'predictions': [
        {
            'match': p['match'],
            'win': round(p['win']),
            'draw': round(p['draw']),
            'lose': round(p['lose']),
            'score': p['score_text']
        }
        for p in round_predictions
    ],
    'simulation': df_sim[['rank', 'team', 'played', 'curr_pts', 'add_pts', 'exp_pts', 'win_title', 'top3', 'relegation']].to_dict(orient='records'),
    'accuracy': {
        'average': avg_acc,
        'rounds': acc_records
    }
}

with open('site_data.json', 'w', encoding='utf-8') as f:
    json.dump(site_data, f, ensure_ascii=False, indent=2)

print("💾 Googleサイト自動更新用『site_data.json』と『auto_state.json』を保存しました！")
