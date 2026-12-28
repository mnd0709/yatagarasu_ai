# =====================================================================
# ヤタガラスAI 本体 v7.2.1 (Yatagarasu AI Core Engine)
# ---------------------------------------------------------------------
# 予測を手にもっとサッカーを楽しもう。
#
# 【これまでのラボ検証 (R1〜R5) + 外部データ相関分析の反映点】
#   1. クラブ名ID保持 (Home_cat/Away_cat): R4でnoCatに対し -0.0019 RPS / +1.7pt
#   2. 忘却アルゴリズム最適点:
#        - Elo (k=24, hfa=55, keep=0.78)
#        - Pi-Rating (lr=0.035, gamma=0.70)
#        - Online Poisson (lr=0.045, decay=0.997, season_keep=0.82)
#        - Dixon-Coles MLE (hl=365, reg=25.0) ← R5で最適点確認済み
#   3. xG / xGA / xGD / 揺り戻し差分 (100%完全リークゼロ・確定後解禁):
#        - 実測相関 (2019-2025): xGA_t→xGA_{t+1} (+0.566) vs GA_t (+0.460)
#        - xGA_Diff_t (失点-xGA) → 翌年ΔGA (-0.509) の強い平均回帰シグナル
#   4. 市場価値 (AvgMV_Z: 年度内対数Zスコア):
#        - 実測相関: AvgMV_Z_t→Rank_{t+1} (-0.631) が前年順位(+0.472)を凌駕
#        - 昇格組 (N=14): AvgMV_Z vs Rank (-0.628) vs TotMV_Z (-0.517)
#        - 一律昇格ペナルティはR5で悪化したため廃止し、AvgMV_Zベースの
#          スマートベイズ事前分布 (DC_Smart) を実装
#        - Squad/AvgAge/ForeignRatioは低相関ノイズのためコア特徴量から除外
#   5. 厳選5モデル構成 + L2正則化アンサンブル & 温度/切片校正:
#        - DC_Smart / LGBM_Compact_wCat / LGBM_OppAdj_wCat /
#          LGBM_Resid_OA_wCat / Rating_OrdLogit
#        - 過学習を抑えた厳選プール & 10x10スコア行列整合トップ3出力
#
# 【使い方 (Google Colab / ローカル共通)】
#   同フォルダに以下を配置して実行:
#     - JPN.csv (無ければfootball-data.co.ukから自動取得)
#     - years.xG.csv (任意・推奨)
#     - years.xGA.csv または years.xGA_detail.csv (任意・推奨)
#     - years.MV.csv (任意・推奨)
#     - fixtures.csv (任意: Home,Away,Date 列で次回節を自動予測)
# =====================================================================
import os
import re
import time
import bisect
import argparse
import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.optimize import minimize
from scipy.stats import poisson
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------
# 設定（Colabから直接書き換えても、CLI引数でも変更可能）
# ---------------------------------------------------------------------
CONFIG = {
    "JPN_PATH": "JPN.csv",
    "JPN_URL": "https://football-data.co.uk/new/JPN.csv",
    "XG_PATH": "years.xG.csv",
    "XGA_DETAIL_PATH": "years.xGA_detail.csv",
    "XGA_WIDE_PATH": "years.xGA.csv",
    "MV_PATH": "years.MV.csv",
    "FIXTURES_PATH": "fixtures.csv",   # 存在すれば自動予測、無ければサンプルコード案内
    "EVAL_START": "2021-01-01",
    "HOLDOUT_START": "2026-01-01",
    "WINDOW_DAYS": 30,
    # バックテスト時のMV利用モード:
    #   "lag_only" (デフォルト: 前年MVのみ使用・100%完全リークゼロ)
    #   "cur_avg"  (開幕前スナップショット想定・参考上限)
    #   "none"     (MV未使用)
    "MV_BACKTEST_MODE": "lag_only",
    # DCベイズ事前分布モード:
    #   "xg_xga_mvprom" (xG/xGA優先、未経験の昇格組はAvgMV_Zで補完)
    #   "xg_xga"        (xG/xGAのみ)
    #   "none"          (事前分布なし: R5ベース)
    "DC_PRIOR_MODE": "xg_xga_mvprom",
    "DC_HL": 365.0,
    "DC_REG": 25.0,
    "DC_A_XG": 0.10,
    "DC_A_MV": 0.12,
    # 評価・アブレーション実行フラグ
    "RUN_ABLATION": True,
    "RUN_BACKTEST": True,
    # 出力ファイル
    "OUT_DIAG_CSV": "yatagarasu_diagnostics.csv",
    "OUT_POWER_CSV": "yatagarasu_team_power.csv",
    "OUT_PRED_CSV": "yatagarasu_predictions.csv",
    "OUT_OOF_CSV": "yatagarasu_oof_history.csv",
    # LGBM分散低減シード
    "COMPACT_SEEDS": [42, 2026, 777],
    "FULL_SEEDS": [42, 2026],
    # アンサンブル/校正のL2正則化（過学習抑制）
    "ENS_L2_REG": 0.0020,
    "CAL_L2_REG": 0.0008,
    # xG/xGA過去年減衰率
    "XG_DECAY": 0.72,
}

# 季節データ解禁日（100%リークゼロ保証: シーズン終了後のみ参照可能）
XG_SEASON_META = [
    ("2019年", 2019, 2019.0, pd.Timestamp("2020-01-01")),
    ("2020年", 2020, 2020.0, pd.Timestamp("2021-01-01")),
    ("2021年", 2021, 2021.0, pd.Timestamp("2022-01-01")),
    ("2022年", 2022, 2022.0, pd.Timestamp("2023-01-01")),
    ("2023年", 2023, 2023.0, pd.Timestamp("2024-01-01")),
    ("2024年", 2024, 2024.0, pd.Timestamp("2025-01-01")),
    ("2025年", 2025, 2025.0, pd.Timestamp("2026-01-01")),
    ("100年構想リーグ", None, 2025.6, pd.Timestamp("2026-07-01")),
]
XG_META_BY_COL = {c: (yi, ov, ad) for c, yi, ov, ad in XG_SEASON_META}

TEAM_ALIAS_MAP = {
    "Okayama": "Fagiano Okayama",
}

# どんな表記揺れ(日本語/英語略称/全角/スペース差)でもJPN.csvの実チーム名へ自動解決
# ※ "yokohama fc" を "yokohama f" より先に判定して誤爆を完全防止
TEAM_KEYWORD_GROUPS = [
    (["yokohama fc", "横浜fc"], ["yokohama fc"]),
    (["marinos", "yokohama f", "マリノス"], ["marinos", "yokohama f"]),
    (["sanfrecce", "hiroshima", "サンフレッチェ", "広島"], ["hiroshima", "sanfrecce"]),
    (["fc tokyo", "fc東京", "f.c. tokyo"], ["fc tokyo", "tokyo"]),
    (["kawasaki", "frontale", "川崎"], ["kawasaki", "frontale"]),
    (["cerezo", "セレッソ"], ["cerezo"]),
    (["gamba", "ガンバ"], ["gamba"]),
    (["kashima", "antlers", "鹿島"], ["kashima", "antlers"]),
    (["jubilo", "iwata", "磐田"], ["iwata", "jubilo"]),
    (["oita", "trinita", "大分"], ["oita", "trinita"]),
    (["nagoya", "grampus", "名古屋"], ["nagoya", "grampus"]),
    (["sagan", "tosu", "鳥栖"], ["tosu", "sagan"]),
    (["sapporo", "consadole", "札幌"], ["sapporo", "consadole"]),
    (["matsumoto", "yamaga", "松本"], ["matsumoto", "yamaga"]),
    (["urawa", "浦和"], ["urawa"]),
    (["vegalta", "sendai", "仙台"], ["sendai", "vegalta"]),
    (["vissel", "kobe", "神戸"], ["kobe", "vissel"]),
    (["shimizu", "s-pulse", "清水"], ["shimizu", "s-pulse"]),
    (["shonan", "bellmare", "湘南"], ["shonan", "bellmare"]),
    (["kashiwa", "reysol", "柏"], ["kashiwa", "reysol"]),
    (["avispa", "fukuoka", "福岡"], ["avispa", "fukuoka"]),
    (["tokushima", "vortis", "徳島"], ["tokushima", "vortis"]),
    (["kyoto", "sanga", "京都"], ["kyoto", "sanga"]),
    (["albirex", "niigata", "新潟"], ["niigata", "albirex"]),
    (["machida", "zelvia", "町田"], ["machida", "zelvia"]),
    (["verdy", "ヴェルディ"], ["verdy"]),
    (["okayama", "fagiano", "岡山"], ["okayama", "fagiano"]),
    (["mito", "hollyhock", "水戸"], ["mito"]),
    (["nagasaki", "v-varen", "長崎"], ["nagasaki", "v-varen"]),
    (["chiba", "jef", "千葉"], ["chiba", "jef"]),
]

FULLWIDTH_TRANS = str.maketrans(
    "ＡＢＣＤＥＦＧＨＩＪＫＬＭＮＯＰＱＲＳＴＵＶＷＸＹＺ"
    "ａｂｃｄｅｆｇｈｉｊｋｌｍｎｏｐｑｒｓｔｕｖｗｘｙｚ"
    "０１２３４５６７８９．・　",
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "abcdefghijklmnopqrstuvwxyz"
    "0123456789.  "
)


# ---------------------------------------------------------------------
# 1. I/O & チーム表記揺れ自動解決ユーティリティ
# ---------------------------------------------------------------------
def load_csv_safe(path: str) -> pd.DataFrame:
    for enc in ("utf-8-sig", "utf-8", "shift_jis", "cp932"):
        try:
            return pd.read_csv(path, encoding=enc)
        except Exception:
            continue
    raise ValueError(f"Failed to read CSV with supported encodings: {path}")


def robust_date_parse(s: pd.Series) -> pd.Series:
    s1 = pd.to_datetime(s, format="%d/%m/%Y", errors="coerce")
    s2 = pd.to_datetime(s, format="%Y-%m-%d", errors="coerce")
    s3 = pd.to_datetime(s, format="%Y/%m/%d", errors="coerce")
    return s1.fillna(s2).fillna(s3).fillna(pd.to_datetime(s, errors="coerce"))


def normalize_token(name: str) -> str:
    s = str(name).translate(FULLWIDTH_TRANS)
    s = re.sub(r"\s*(Japanese|AFC).*$", "", s).strip()
    return re.sub(r"\s+", " ", s.lower()).replace("f.c.", "").replace("f.c", "").strip()


def resolve_team_to_jpn(raw_name: str, jpn_teams: List[str]) -> Optional[str]:
    if raw_name is None or (isinstance(raw_name, float) and np.isnan(raw_name)):
        return None
    s_raw = str(raw_name).strip()
    if s_raw in TEAM_ALIAS_MAP:
        s_raw = TEAM_ALIAS_MAP[s_raw]
    if s_raw in jpn_teams:
        return s_raw

    tok = normalize_token(s_raw)
    tok_ns = tok.replace(" ", "")
    for src_kws, dst_kws in TEAM_KEYWORD_GROUPS:
        if any(k in tok or k.replace(" ", "") in tok_ns for k in src_kws):
            # 横浜FCと横浜FMの衝突を防ぐため優先完全/部分判定
            for jt in jpn_teams:
                jl = jt.lower()
                if "yokohama" in dst_kws[0] and dst_kws[0] == "yokohama fc":
                    if "yokohama fc" in jl:
                        return jt
                elif "marinos" in dst_kws[0]:
                    if "marinos" in jl or ("yokohama" in jl and "fc" not in jl):
                        return jt
                else:
                    if any(dk in jl for dk in dst_kws):
                        # "tokyo" のみで "tokyo verdy" に誤爆するのを防ぐ
                        if dst_kws[0] == "fc tokyo" and "verdy" in jl:
                            continue
                        return jt
    return None


def download_jpn_if_needed(path: str, url: str) -> None:
    if os.path.exists(path):
        return
    import requests
    print(f"Downloading {path} from {url} ...")
    r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
    r.raise_for_status()
    with open(path, "wb") as f:
        f.write(r.content)


def load_jpn(cfg: dict) -> pd.DataFrame:
    download_jpn_if_needed(cfg["JPN_PATH"], cfg["JPN_URL"])
    raw = load_csv_safe(cfg["JPN_PATH"])
    for c in ("Home", "Away"):
        raw[c] = raw[c].astype(str).str.strip().replace(TEAM_ALIAS_MAP)
    raw["Date_parsed"] = robust_date_parse(raw["Date"])
    df = raw.dropna(subset=["Date_parsed", "HG", "AG", "Home", "Away"]).copy()
    df = df.sort_values("Date_parsed").reset_index(drop=True)
    df["HG"] = df["HG"].astype(int)
    df["AG"] = df["AG"].astype(int)
    df["act"] = np.where(df["HG"] > df["AG"], 0, np.where(df["HG"] == df["AG"], 1, 2))
    df["Year_int"] = df["Date_parsed"].dt.year
    if "Season" not in df.columns:
        df["Season"] = df["Year_int"].astype(str)
    return df


# ---------------------------------------------------------------------
# 2. 外部データ読み込み (xG / xGA / xGA_Diff / MV) & リークゼロ参照
# ---------------------------------------------------------------------
class ExternalStatsStore:
    def __init__(self, df_all: pd.DataFrame, cfg: dict):
        self.cfg = cfg
        self.jpn_teams = sorted(list(set(df_all["Home"]) | set(df_all["Away"])))
        self.decay = float(cfg["XG_DECAY"])
        self.team_yr_gf: Dict[Tuple[str, int], float] = {}
        self.team_yr_ga: Dict[Tuple[str, int], float] = {}
        self.xg_table: Dict[str, List[Tuple]] = {}
        self.xga_table: Dict[str, List[Tuple]] = {}
        self.mv_table: Dict[Tuple[str, int], Dict[str, float]] = {}
        self.mv_years: List[int] = []
        self.has_xg = False
        self.has_xga = False
        self.has_mv = False

        self._build_actual_yr_avgs(df_all)
        self._load_xg(cfg["XG_PATH"])
        self._load_xga(cfg["XGA_DETAIL_PATH"], cfg["XGA_WIDE_PATH"])
        self._load_mv(cfg["MV_PATH"])

    def _build_actual_yr_avgs(self, df_all: pd.DataFrame) -> None:
        for y_int in sorted(df_all["Year_int"].unique()):
            if y_int < 2019:
                continue
            sub = df_all[df_all["Year_int"] == y_int]
            hs = sub[["Home", "HG", "AG"]].rename(columns={"Home": "Team", "HG": "GF", "AG": "GA"})
            as_ = sub[["Away", "AG", "HG"]].rename(columns={"Away": "Team", "AG": "GF", "HG": "GA"})
            g = pd.concat([hs, as_], ignore_index=True).groupby("Team")[["GF", "GA"]].mean()
            for t, rr in g.iterrows():
                self.team_yr_gf[(str(t), int(y_int))] = float(rr["GF"])
                self.team_yr_ga[(str(t), int(y_int))] = float(rr["GA"])

    def _load_xg(self, path: str) -> None:
        if not os.path.exists(path):
            print(f"[INFO] {path} not found -> xG features will be NaN.")
            return
        df = load_csv_safe(path)
        unmatched = []
        for _, r in df.iterrows():
            raw_t = str(r["Team"]).strip()
            t = resolve_team_to_jpn(raw_t, self.jpn_teams)
            if t is None:
                unmatched.append(raw_t)
                continue
            items = []
            for col, yr_int, ord_v, av_dt in XG_SEASON_META:
                if col in df.columns:
                    val = pd.to_numeric(r[col], errors="coerce")
                    if pd.notna(val):
                        items.append((yr_int, ord_v, av_dt, float(val)))
            if items:
                self.xg_table[t] = items
        self.has_xg = len(self.xg_table) > 0
        print(f"[OK] xG loaded: {len(self.xg_table)} teams | unmatched: {len(unmatched)}"
              + (f" ({unmatched})" if unmatched else ""))

    def _load_xga(self, detail_path: str, wide_path: str) -> None:
        unmatched = []
        if os.path.exists(detail_path):
            df = load_csv_safe(detail_path)
            for _, r in df.iterrows():
                raw_t = str(r["Team"]).strip()
                t = resolve_team_to_jpn(raw_t, self.jpn_teams)
                if t is None:
                    unmatched.append(raw_t)
                    continue
                col = str(r["Season"]).strip()
                if col not in XG_META_BY_COL:
                    continue
                yi, ov, default_ad = XG_META_BY_COL[col]
                av_dt = pd.to_datetime(r["Available_From"]) if "Available_From" in df.columns else default_ad
                xga_v = pd.to_numeric(r["xGA"], errors="coerce")
                diff_v = pd.to_numeric(r["xGA_Diff"], errors="coerce") if "xGA_Diff" in df.columns else np.nan
                if pd.notna(xga_v):
                    self.xga_table.setdefault(t, []).append(
                        (yi, ov, av_dt, float(xga_v), float(diff_v) if pd.notna(diff_v) else np.nan)
                    )
            self.has_xga = len(self.xga_table) > 0
            u_uniq = sorted(set(unmatched))
            print(f"[OK] xGA(detail) loaded: {len(self.xga_table)} teams | unmatched: {len(u_uniq)}"
                  + (f" ({u_uniq})" if u_uniq else ""))
        elif os.path.exists(wide_path):
            df = load_csv_safe(wide_path)
            for _, r in df.iterrows():
                raw_t = str(r["Team"]).strip()
                t = resolve_team_to_jpn(raw_t, self.jpn_teams)
                if t is None:
                    unmatched.append(raw_t)
                    continue
                items = []
                for col, yr_int, ord_v, av_dt in XG_SEASON_META:
                    if col in df.columns:
                        val = pd.to_numeric(r[col], errors="coerce")
                        if pd.notna(val):
                            diff_v = np.nan
                            if yr_int is not None and (t, yr_int) in self.team_yr_ga:
                                diff_v = self.team_yr_ga[(t, yr_int)] - float(val)
                            items.append((yr_int, ord_v, av_dt, float(val), diff_v))
                if items:
                    self.xga_table[t] = items
            self.has_xga = len(self.xga_table) > 0
            print(f"[OK] xGA(wide) loaded: {len(self.xga_table)} teams | unmatched: {len(set(unmatched))}")
        else:
            print(f"[INFO] {detail_path} / {wide_path} not found -> xGA features will be NaN.")

    def _load_mv(self, path: str) -> None:
        if not os.path.exists(path):
            print(f"[INFO] {path} not found -> MV features will be NaN.")
            return
        df = load_csv_safe(path)
        unmatched = []
        years_set = set()
        for yr, g in df.groupby("Year"):
            yr_i = int(yr)
            years_set.add(yr_i)
            la = np.log(np.maximum(1e-4, pd.to_numeric(g["AvgMV_M"], errors="coerce").values))
            lt = np.log(np.maximum(1e-4, pd.to_numeric(g["TotMV_M"], errors="coerce").values))
            az_calc = (la - np.nanmean(la)) / (np.nanstd(la) + 1e-9)
            tz_calc = (lt - np.nanmean(lt)) / (np.nanstd(lt) + 1e-9)
            for i, (_, r) in enumerate(g.iterrows()):
                raw_t = str(r["Team"]).strip()
                t = resolve_team_to_jpn(raw_t, self.jpn_teams)
                if t is None:
                    unmatched.append(raw_t)
                    continue
                az = float(r["AvgMV_Z"]) if "AvgMV_Z" in g.columns and pd.notna(r["AvgMV_Z"]) else float(az_calc[i])
                tz = float(r["TotMV_Z"]) if "TotMV_Z" in g.columns and pd.notna(r["TotMV_Z"]) else float(tz_calc[i])
                self.mv_table[(t, yr_i)] = {
                    "avg_z": az,
                    "tot_z": tz,
                    "avg_m": float(r["AvgMV_M"]),
                    "tot_m": float(r["TotMV_M"]),
                }
        self.mv_years = sorted(years_set)
        self.has_mv = len(self.mv_table) > 0
        u_uniq = sorted(set(unmatched))
        print(f"[OK] MV loaded: {len(self.mv_table)} club-seasons ({self.mv_years[0]}-{self.mv_years[-1]})"
              f" | unmatched: {len(u_uniq)}" + (f" ({u_uniq})" if u_uniq else ""))

    def get_xg(self, team: str, match_dt: pd.Timestamp) -> Tuple[float, float]:
        items = self.xg_table.get(team)
        if not items:
            return np.nan, np.nan
        av = [(yi, o, v) for (yi, o, ad, v) in items if ad <= match_dt]
        if not av:
            return np.nan, np.nan
        mo = max(o for _, o, _ in av)
        wx = sx = wr = sr = 0.0
        for yi, o, v in av:
            w = self.decay ** (mo - o)
            wx += w
            sx += w * v
            if yi is not None and (team, yi) in self.team_yr_gf:
                wr += w
                sr += w * (self.team_yr_gf[(team, yi)] - v)
        return sx / wx, ((sr / wr) if wr > 0 else np.nan)

    def get_xga(self, team: str, match_dt: pd.Timestamp) -> Tuple[float, float, float]:
        """Returns (decayed_xGA, decayed_xGA_Diff, latest_xGA_Diff)."""
        items = self.xga_table.get(team)
        if not items:
            return np.nan, np.nan, np.nan
        av = [(yi, o, v, d) for (yi, o, ad, v, d) in items if ad <= match_dt]
        if not av:
            return np.nan, np.nan, np.nan
        mo = max(o for _, o, _, _ in av)
        wx = sx = wd = sd = 0.0
        latest_d = np.nan
        for yi, o, v, d in av:
            w = self.decay ** (mo - o)
            wx += w
            sx += w * v
            if np.isfinite(d):
                wd += w
                sd += w * d
            if o == mo:
                latest_d = d
        return sx / wx, ((sd / wd) if wd > 0 else np.nan), latest_d

    def get_mv_avg_z(self, team: str, year: int, mode: str = "lag_only") -> float:
        if mode == "none" or not self.has_mv:
            return np.nan
        if mode == "lag_only":
            d = self.mv_table.get((team, int(year) - 1))
            return d["avg_z"] if d else np.nan
        if mode in ("cur_avg", "live"):
            d = self.mv_table.get((team, int(year)))
            if d:
                return d["avg_z"]
            if mode == "live":
                # ライブ予測時: 最新登録年の値を参照
                for y_back in sorted([y for y in self.mv_years if y <= int(year)], reverse=True):
                    d2 = self.mv_table.get((team, y_back))
                    if d2:
                        return d2["avg_z"]
            return np.nan
        return np.nan


# ---------------------------------------------------------------------
# 3. 確率・スコア行列・評価指標ユーティリティ
# ---------------------------------------------------------------------
G_RANGE = np.arange(10)
HG_1D = G_RANGE[None, :, None]
AG_1D = G_RANGE[None, None, :]
H_MASK = (G_RANGE[:, None] > G_RANGE[None, :])
D_MASK = (G_RANGE[:, None] == G_RANGE[None, :])
A_MASK = (G_RANGE[:, None] < G_RANGE[None, :])


def dc_probs(lh: np.ndarray, la: np.ndarray, rho: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    lha = np.maximum(0.15, np.asarray(lh, dtype=float))
    laa = np.maximum(0.15, np.asarray(la, dtype=float))
    mat = poisson.pmf(HG_1D, lha[:, None, None]) * poisson.pmf(AG_1D, laa[:, None, None])
    if rho != 0.0:
        mat[:, 0, 0] *= np.maximum(0.0, 1.0 - lha * laa * rho)
        mat[:, 0, 1] *= np.maximum(0.0, 1.0 + lha * rho)
        mat[:, 1, 0] *= np.maximum(0.0, 1.0 + laa * rho)
        mat[:, 1, 1] *= np.maximum(0.0, 1.0 - rho)
    tot = mat.sum(axis=(1, 2), keepdims=True)
    mat = np.where((tot > 0) & np.isfinite(tot), mat / np.maximum(tot, 1e-12), 0.01)
    hda = np.column_stack([mat[:, H_MASK].sum(axis=1), mat[:, D_MASK].sum(axis=1), mat[:, A_MASK].sum(axis=1)])
    return hda, mat


def align_matrix_to_hda(mat: np.ndarray, P_target: np.ndarray) -> np.ndarray:
    """10x10スコア行列のH/D/A合計を最終キャリブレーション済み確率に厳密一致させる。"""
    out = np.empty_like(mat)
    for i in range(mat.shape[0]):
        m = mat[i].copy()
        for mask, c_idx in ((H_MASK, 0), (D_MASK, 1), (A_MASK, 2)):
            cur_s = m[mask].sum()
            if cur_s > 1e-9:
                m[mask] *= P_target[i, c_idx] / cur_s
            else:
                m[mask] = P_target[i, c_idx] / mask.sum()
        out[i] = m / np.maximum(m.sum(), 1e-12)
    return out


def top_k_scorelines(mat_row: np.ndarray, k: int = 3) -> List[Tuple[str, float]]:
    flat = mat_row.ravel()
    idx = np.argsort(flat)[::-1][:k]
    return [(f"{i // 10}-{i % 10}", float(flat[i] * 100.0)) for i in idx]


def calc_rps(P: np.ndarray, y: np.ndarray) -> float:
    Y = np.eye(3)[y]
    return float(np.mean(0.5 * ((P[:, 0] - Y[:, 0]) ** 2 + ((P[:, 0] + P[:, 1]) - (Y[:, 0] + Y[:, 1])) ** 2)))


def calc_ll(P: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(-np.log(np.clip(P[np.arange(len(y)), y], 1e-6, 1.0))))


def odds_to_probs(df_sub: pd.DataFrame, cols: Tuple[str, str, str] = ("AvgCH", "AvgCD", "AvgCA")) -> Optional[np.ndarray]:
    if not all(c in df_sub.columns for c in cols):
        return None
    vals = df_sub[list(cols)].apply(pd.to_numeric, errors="coerce").values
    ok = np.all(np.isfinite(vals) & (vals > 1.0), axis=1)
    if ok.sum() == 0:
        return None
    P = np.full((len(df_sub), 3), np.nan)
    inv = 1.0 / vals[ok]
    P[ok] = inv / inv.sum(axis=1, keepdims=True)
    return P


def confidence_tier(p_row: np.ndarray) -> str:
    sp = np.sort(p_row * 100.0)[::-1]
    tp, mg = sp[0], sp[0] - sp[1]
    if tp >= 54.0 and mg >= 24.0:
        return "S"
    if tp >= 44.0 and mg >= 13.0:
        return "A"
    if tp >= 39.0 and mg >= 6.0:
        return "B"
    return "C"


def summarize_metrics(P: np.ndarray, y: np.ndarray, mask: Optional[np.ndarray] = None) -> dict:
    if mask is not None:
        P, y = P[mask], y[mask]
    pred = np.argmax(P, axis=1)
    sp = np.sort(P * 100.0, axis=1)[:, ::-1]
    tp, mg = sp[:, 0], sp[:, 0] - sp[:, 1]
    sm = (tp >= 54.0) & (mg >= 24.0)
    am = (~sm) & (tp >= 44.0) & (mg >= 13.0)
    return {
        "n": int(len(y)),
        "acc": float(np.mean(pred == y) * 100.0),
        "rps": calc_rps(P, y),
        "ll": calc_ll(P, y),
        "draw_pct": float(P[:, 1].mean() * 100.0),
        "s_str": f"{(pred[sm]==y[sm]).mean()*100:.1f}%({(pred[sm]==y[sm]).sum()}/{sm.sum()})" if sm.sum() else "-",
        "a_str": f"{(pred[am]==y[am]).mean()*100:.1f}%({(pred[am]==y[am]).sum()}/{am.sum()})" if am.sum() else "-",
    }


# ---------------------------------------------------------------------
# 4. 忘却アルゴリズム付きオンライン特徴量構築 (履歴stateを返却して本番予測へ再利用)
# ---------------------------------------------------------------------
def pi_exp(r: float, c: float = 3.0) -> float:
    rc = max(-4.5, min(4.5, r))
    return float(np.sign(rc) * (10.0 ** (abs(rc) / c) - 1.0))


def _make_match_row(
    h: str, a: str, s_str: str, m_dt: pd.Timestamp,
    state: dict, ext: ExternalStatsStore, mv_mode: str,
    avg_hg: float, avg_ag: float, mu_log: float, hfa_log: float,
) -> Tuple[dict, float, float]:
    elo, elo_hist = state["elo"], state["elo_hist"]
    pi_h, pi_a = state["pi_h"], state["pi_a"]
    att_r, def_r = state["att_r"], state["def_r"]
    all_hist, home_hist, away_hist = state["all_hist"], state["home_hist"], state["away_hist"]
    oa_hist, date_hist = state["oa_hist"], state["date_hist"]
    cur_season, season_cnt = state["cur_season"], state["season_cnt"]

    h_sc = 1 if cur_season.get(h) != s_str else season_cnt.get(h, 0) + 1
    a_sc = 1 if cur_season.get(a) != s_str else season_cnt.get(a, 0) + 1

    he, ae = elo.get(h, 1500.0), elo.get(a, 1500.0)
    pi_dh, pi_da = pi_exp(pi_h.get(h, 0.0)), pi_exp(pi_a.get(a, 0.0))
    ha_r, hd_r = att_r.get(h, 0.0), def_r.get(h, 0.0)
    aa_r, ad_r = att_r.get(a, 0.0), def_r.get(a, 0.0)
    exp_hg = float(np.exp(np.clip(mu_log + hfa_log + ha_r + ad_r, -2.2, 2.0)))
    exp_ag = float(np.exp(np.clip(mu_log + aa_r + hd_r, -2.2, 2.0)))

    def swin(lst, k, dgf, dga):
        s = lst[-k:]
        if not s:
            return dgf, dga, 1.35, 0.0
        return (
            float(np.mean([x[0] for x in s])), float(np.mean([x[1] for x in s])),
            float(np.mean([x[2] for x in s])), float(np.mean([x[3] for x in s])),
        )

    def sema(lst, span, dgf, dga):
        s = lst[-24:]
        if not s:
            return dgf, dga, 1.35
        al = 2.0 / (span + 1.0)
        w = np.array([(1.0 - al) ** (len(s) - 1 - j) for j in range(len(s))], dtype=float)
        w /= w.sum()
        return (
            float(np.dot(w, [x[0] for x in s])),
            float(np.dot(w, [x[1] for x in s])),
            float(np.dot(w, [x[2] for x in s])),
        )

    def oa_m(lst, k):
        s = lst[-k:]
        return (0.0, 0.0) if not s else (float(np.mean([x[0] for x in s])), float(np.mean([x[1] for x in s])))

    hh, ah = all_hist.get(h, []), all_hist.get(a, [])
    h_gf5, h_ga5, h_p5, _ = swin(hh, 5, avg_hg, avg_ag)
    a_gf5, a_ga5, a_p5, _ = swin(ah, 5, avg_ag, avg_hg)
    h_gf10, h_ga10, h_p10, h_gd10 = swin(hh, 10, avg_hg, avg_ag)
    a_gf10, a_ga10, a_p10, a_gd10 = swin(ah, 10, avg_ag, avg_hg)
    h_egf, h_ega, h_ep = sema(hh, 10, avg_hg, avg_ag)
    a_egf, a_ega, a_ep = sema(ah, 10, avg_ag, avg_hg)
    _, _, h_hp10, h_hgd10 = swin(home_hist.get(h, []), 10, avg_hg, avg_ag)
    _, _, a_ap10, a_agd10 = swin(away_hist.get(a, []), 10, avg_ag, avg_hg)
    h_oaf10, h_oaa10 = oa_m(oa_hist.get(h, []), 10)
    a_oaf10, a_oaa10 = oa_m(oa_hist.get(a, []), 10)
    h_oaf20, h_oaa20 = oa_m(oa_hist.get(h, []), 20)
    a_oaf20, a_oaa20 = oa_m(oa_hist.get(a, []), 20)

    cutoff_365 = m_dt - pd.Timedelta(days=365)
    hd, ad = date_hist.get(h, []), date_hist.get(a, [])
    h_rest = float(min(30, max(1, (m_dt - hd[-1]).days))) if hd else 7.0
    a_rest = float(min(30, max(1, (m_dt - ad[-1]).days))) if ad else 7.0
    h_g365 = len(hd) - bisect.bisect_left(hd, cutoff_365)
    a_g365 = len(ad) - bisect.bisect_left(ad, cutoff_365)
    h_prom = 1.0 if (m_dt.year >= 2013 and h_g365 < 10) else 0.0
    a_prom = 1.0 if (m_dt.year >= 2013 and a_g365 < 10) else 0.0

    h_xg, h_xgres = ext.get_xg(h, m_dt)
    a_xg, a_xgres = ext.get_xg(a, m_dt)
    h_xga, h_xgad, h_xgad_lat = ext.get_xga(h, m_dt)
    a_xga, a_xgad, a_xgad_lat = ext.get_xga(a, m_dt)
    h_xgd = (h_xg - h_xga) if (np.isfinite(h_xg) and np.isfinite(h_xga)) else np.nan
    a_xgd = (a_xg - a_xga) if (np.isfinite(a_xg) and np.isfinite(a_xga)) else np.nan

    yr_cur = int(m_dt.year)
    hm_lag = ext.get_mv_avg_z(h, yr_cur, mode="lag_only")
    am_lag = ext.get_mv_avg_z(a, yr_cur, mode="lag_only")
    hm_cur = ext.get_mv_avg_z(h, yr_cur, mode="cur_avg")
    am_cur = ext.get_mv_avg_z(a, yr_cur, mode="cur_avg")
    hm_use = ext.get_mv_avg_z(h, yr_cur, mode=mv_mode)
    am_use = ext.get_mv_avg_z(a, yr_cur, mode=mv_mode)

    def safe_diff(v1, v2):
        return (v1 - v2) if (np.isfinite(v1) and np.isfinite(v2)) else np.nan

    row = {
        "Home_Elo": he, "Away_Elo": ae, "Elo_Diff": he - ae, "Elo_AbsDiff": abs(he - ae),
        "Home_EloTrend5": he - (elo_hist.get(h, [])[-5] if len(elo_hist.get(h, [])) >= 5 else 1500.0),
        "Away_EloTrend5": ae - (elo_hist.get(a, [])[-5] if len(elo_hist.get(a, [])) >= 5 else 1500.0),
        "Pi_H": pi_dh, "Pi_A": pi_da, "Pi_Diff": pi_dh - pi_da, "Pi_AbsDiff": abs(pi_dh - pi_da),
        "OA_ExpHG": exp_hg, "OA_ExpAG": exp_ag, "OA_LogHG": np.log(exp_hg), "OA_LogAG": np.log(exp_ag),
        "OA_Diff": exp_hg - exp_ag, "OA_Tot": exp_hg + exp_ag,
        "OA_HAtt": ha_r, "OA_HDef": hd_r, "OA_AAtt": aa_r, "OA_ADef": ad_r,
        "OA_H_ResF10": h_oaf10, "OA_H_ResA10": h_oaa10, "OA_A_ResF10": a_oaf10, "OA_A_ResA10": a_oaa10,
        "OA_H_ResF20": h_oaf20, "OA_H_ResA20": h_oaa20, "OA_A_ResF20": a_oaf20, "OA_A_ResA20": a_oaa20,
        "Home_GF5": h_gf5, "Home_GA5": h_ga5, "Home_Pts5": h_p5,
        "Away_GF5": a_gf5, "Away_GA5": a_ga5, "Away_Pts5": a_p5,
        "Home_GF10": h_gf10, "Home_GA10": h_ga10, "Home_Pts10": h_p10, "Home_GD10": h_gd10,
        "Away_GF10": a_gf10, "Away_GA10": a_ga10, "Away_Pts10": a_p10, "Away_GD10": a_gd10,
        "Home_EmaGF": h_egf, "Home_EmaGA": h_ega, "Home_EmaPts": h_ep,
        "Away_EmaGF": a_egf, "Away_EmaGA": a_ega, "Away_EmaPts": a_ep,
        "Home_HPts10": h_hp10, "Home_HGD10": h_hgd10, "Away_APts10": a_ap10, "Away_AGD10": a_agd10,
        "Home_Rest": h_rest, "Away_Rest": a_rest, "Rest_Diff": h_rest - a_rest,
        "Home_Midweek": 1.0 if h_rest <= 4 else 0.0, "Away_Midweek": 1.0 if a_rest <= 4 else 0.0,
        "Home_Prom": h_prom, "Away_Prom": a_prom, "Season_MatchNum": 0.5 * (h_sc + a_sc),
        # xG / xGA / xGD / xGA差分 (100%完全リークゼロ)
        "Home_xG": h_xg, "Away_xG": a_xg, "xG_Diff": safe_diff(h_xg, a_xg),
        "Home_xGRes": h_xgres, "Away_xGRes": a_xgres,
        "Home_xGA": h_xga, "Away_xGA": a_xga, "xGA_Diff_Match": safe_diff(a_xga, h_xga),
        "Home_xGADiff": h_xgad, "Away_xGADiff": a_xgad,
        "Home_xGADiff_Latest": h_xgad_lat, "Away_xGADiff_Latest": a_xgad_lat,
        "Home_xGD": h_xgd, "Away_xGD": a_xgd, "xGD_Diff": safe_diff(h_xgd, a_xgd),
        # MV相対値（ノイズの多かったSquad/AvgAge/ForeignRatioはコアから除外）
        "H_MVl_AvgZ": hm_lag, "A_MVl_AvgZ": am_lag, "MVl_AvgZ_Diff": safe_diff(hm_lag, am_lag),
        "H_MVc_AvgZ": hm_cur, "A_MVc_AvgZ": am_cur, "MVc_AvgZ_Diff": safe_diff(hm_cur, am_cur),
        "H_MV_AvgZ": hm_use, "A_MV_AvgZ": am_use, "MV_AvgZ_Diff": safe_diff(hm_use, am_use),
    }
    return row, exp_hg, exp_ag


def _apply_season_decay(state: dict, elo_keep: float) -> None:
    for t in state["elo"]:
        state["elo"][t] = elo_keep * state["elo"][t] + (1.0 - elo_keep) * 1500.0
    for t in state["pi_h"]:
        state["pi_h"][t] *= 0.88
        state["pi_a"][t] *= 0.88
    for t in state["att_r"]:
        state["att_r"][t] *= 0.82
        state["def_r"][t] *= 0.82


def build_features(
    df: pd.DataFrame, ext: ExternalStatsStore, mv_mode: str = "lag_only",
    elo_k: float = 24.0, elo_hfa: float = 55.0, elo_keep: float = 0.78,
    pi_lr: float = 0.035, pi_gam: float = 0.70, oa_lr: float = 0.045,
) -> Tuple[pd.DataFrame, dict, List[str]]:
    state = {
        "elo": {}, "elo_hist": {}, "pi_h": {}, "pi_a": {}, "att_r": {}, "def_r": {},
        "all_hist": {}, "home_hist": {}, "away_hist": {}, "oa_hist": {}, "date_hist": {},
        "cur_season": {}, "season_cnt": {}, "prev_dt": None, "cum_hg": 0.0, "cum_ag": 0.0, "cum_n": 0,
    }
    rows = [None] * len(df)
    for m_dt, day_df in df.groupby("Date_parsed", sort=True):
        if state["prev_dt"] is not None and (m_dt - state["prev_dt"]).days >= 30:
            _apply_season_decay(state, elo_keep)
        state["prev_dt"] = m_dt
        avg_hg = (state["cum_hg"] / state["cum_n"]) if state["cum_n"] >= 20 else 1.35
        avg_ag = (state["cum_ag"] / state["cum_n"]) if state["cum_n"] >= 20 else 1.15
        mu_log = np.log(max(0.5, avg_ag))
        hfa_log = np.log(max(0.5, avg_hg) / max(0.5, avg_ag))
        day_exps = {}

        for idx, r in day_df.iterrows():
            row, ehg, eag = _make_match_row(
                str(r["Home"]), str(r["Away"]), str(r["Season"]), m_dt,
                state, ext, mv_mode, avg_hg, avg_ag, mu_log, hfa_log,
            )
            rows[idx] = row
            day_exps[idx] = (ehg, eag)

        for idx, r in day_df.iterrows():
            h, a, s_str = str(r["Home"]), str(r["Away"]), str(r["Season"])
            hg, ag = float(r["HG"]), float(r["AG"])
            he, ae = state["elo"].get(h, 1500.0), state["elo"].get(a, 1500.0)
            exp_h = 1.0 / (1.0 + 10.0 ** ((ae - (he + elo_hfa)) / 400.0))
            act_h = 1.0 if hg > ag else (0.5 if hg == ag else 0.0)
            k = elo_k * (np.log(abs(hg - ag) + 1.0) * 0.7 + 1.0)
            nh, na = he + k * (act_h - exp_h), ae + k * ((1.0 - act_h) - (1.0 - exp_h))
            state["elo"][h], state["elo"][a] = nh, na
            state["elo_hist"].setdefault(h, []).append(nh)
            state["elo_hist"].setdefault(a, []).append(na)

            d_hat = pi_exp(state["pi_h"].get(h, 0.0)) - pi_exp(state["pi_a"].get(a, 0.0))
            err = (hg - ag) - d_hat
            dl = pi_lr * float(np.sign(err) * 3.0 * np.log10(1.0 + abs(err)))
            state["pi_h"][h] = state["pi_h"].get(h, 0.0) + dl
            state["pi_a"][h] = state["pi_a"].get(h, 0.0) + pi_gam * dl
            state["pi_a"][a] = state["pi_a"].get(a, 0.0) - dl
            state["pi_h"][a] = state["pi_h"].get(a, 0.0) - pi_gam * dl

            ehg, eag = day_exps[idx]
            rh = float(np.clip(hg - ehg, -3.5, 3.5))
            ra = float(np.clip(ag - eag, -3.5, 3.5))
            state["att_r"][h] = float(np.clip(state["att_r"].get(h, 0.0) * 0.997 + oa_lr * rh, -1.2, 1.2))
            state["def_r"][a] = float(np.clip(state["def_r"].get(a, 0.0) * 0.997 + oa_lr * rh, -1.2, 1.2))
            state["att_r"][a] = float(np.clip(state["att_r"].get(a, 0.0) * 0.997 + oa_lr * ra, -1.2, 1.2))
            state["def_r"][h] = float(np.clip(state["def_r"].get(h, 0.0) * 0.997 + oa_lr * ra, -1.2, 1.2))
            state["oa_hist"].setdefault(h, []).append((rh, ra))
            state["oa_hist"].setdefault(a, []).append((ra, rh))

            hp = 3.0 if hg > ag else (1.0 if hg == ag else 0.0)
            ap = 3.0 if ag > hg else (1.0 if hg == ag else 0.0)
            state["all_hist"].setdefault(h, []).append((hg, ag, hp, hg - ag))
            state["all_hist"].setdefault(a, []).append((ag, hg, ap, ag - hg))
            state["home_hist"].setdefault(h, []).append((hg, ag, hp, hg - ag))
            state["away_hist"].setdefault(a, []).append((ag, hg, ap, ag - hg))
            state["date_hist"].setdefault(h, []).append(m_dt)
            state["date_hist"].setdefault(a, []).append(m_dt)
            state["season_cnt"][h] = 1 if state["cur_season"].get(h) != s_str else state["season_cnt"].get(h, 0) + 1
            state["season_cnt"][a] = 1 if state["cur_season"].get(a) != s_str else state["season_cnt"].get(a, 0) + 1
            state["cur_season"][h], state["cur_season"][a] = s_str, s_str
            state["cum_hg"] += hg
            state["cum_ag"] += ag
            state["cum_n"] += 1

    all_cats = sorted(list(set(df["Home"]) | set(df["Away"])))
    out = pd.concat([df.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    out["Home_cat"] = pd.Categorical(out["Home"], categories=all_cats)
    out["Away_cat"] = pd.Categorical(out["Away"], categories=all_cats)
    return out, state, all_cats


def build_fixture_features(
    fixtures: pd.DataFrame, state: dict, ext: ExternalStatsStore, all_cats: List[str],
    elo_keep: float = 0.78, mv_mode: str = "live",
) -> pd.DataFrame:
    # コピーした状態でオフシーズン減衰を必要に応じて反映し、次回節特徴量を構築
    import copy
    st = copy.deepcopy(state)
    rows = []
    avg_hg = (st["cum_hg"] / st["cum_n"]) if st["cum_n"] >= 20 else 1.35
    avg_ag = (st["cum_ag"] / st["cum_n"]) if st["cum_n"] >= 20 else 1.15
    mu_log = np.log(max(0.5, avg_ag))
    hfa_log = np.log(max(0.5, avg_hg) / max(0.5, avg_ag))
    fx = fixtures.copy().reset_index(drop=True)
    fx["Date_parsed"] = robust_date_parse(fx["Date"])
    fx = fx.dropna(subset=["Date_parsed", "Home", "Away"]).sort_values("Date_parsed").reset_index(drop=True)
    first_dt = fx["Date_parsed"].min()
    if st["prev_dt"] is not None and (first_dt - st["prev_dt"]).days >= 30:
        _apply_season_decay(st, elo_keep)

    for _, r in fx.iterrows():
        h_raw, a_raw = str(r["Home"]).strip(), str(r["Away"]).strip()
        h = resolve_team_to_jpn(h_raw, all_cats) or h_raw
        a = resolve_team_to_jpn(a_raw, all_cats) or a_raw
        s_str = str(r["Season"]) if "Season" in fx.columns else str(r["Date_parsed"].year)
        row, _, _ = _make_match_row(
            h, a, s_str, r["Date_parsed"], st, ext, mv_mode, avg_hg, avg_ag, mu_log, hfa_log
        )
        row["Home"] = h
        row["Away"] = a
        row["Date_parsed"] = r["Date_parsed"]
        rows.append(row)

    out = pd.DataFrame(rows)
    out["Home_cat"] = pd.Categorical(out["Home"], categories=all_cats)
    out["Away_cat"] = pd.Categorical(out["Away"], categories=all_cats)
    return out


# ---------------------------------------------------------------------
# 5. モデル群 (DC_Smart / LGBM x3 / Rating_OrdLogit)
# ---------------------------------------------------------------------
def build_dc_priors(
    teams: List[str], ref_dt: pd.Timestamp, ext: ExternalStatsStore,
    mode: str = "xg_xga_mvprom", mv_mode: str = "lag_only",
    a_xg: float = 0.10, a_mv: float = 0.12,
) -> Dict[str, Tuple[float, float]]:
    pmap = {t: (0.0, 0.0) for t in teams}
    if mode == "none":
        return pmap
    xgs, xgas, mvs = [], [], []
    for t in teams:
        xg, _ = ext.get_xg(t, ref_dt)
        xga, _, _ = ext.get_xga(t, ref_dt)
        xgs.append(np.log(max(0.4, xg)) if np.isfinite(xg) else np.nan)
        xgas.append(np.log(max(0.4, xga)) if np.isfinite(xga) else np.nan)
        mvs.append(ext.get_mv_avg_z(t, int(ref_dt.year), mode=mv_mode))
    xgs, xgas, mvs = np.array(xgs), np.array(xgas), np.array(mvs)

    def zsafe(arr):
        ok = np.isfinite(arr)
        if ok.sum() < 3:
            return np.full_like(arr, np.nan)
        return np.where(ok, (arr - arr[ok].mean()) / (arr[ok].std() + 1e-9), np.nan)

    z_xg, z_xga = zsafe(xgs), zsafe(xgas)
    for i, t in enumerate(teams):
        pa = pd_ = 0.0
        if mode == "xg_xga":
            if np.isfinite(z_xg[i]):
                pa = +a_xg * z_xg[i]
            if np.isfinite(z_xga[i]):
                pd_ = +a_xg * z_xga[i]
        elif mode == "xg_xga_mvprom":
            if np.isfinite(z_xg[i]):
                pa = +a_xg * z_xg[i]
            elif np.isfinite(mvs[i]):
                pa = +a_mv * mvs[i]
            if np.isfinite(z_xga[i]):
                pd_ = +a_xg * z_xga[i]
            elif np.isfinite(mvs[i]):
                pd_ = -a_mv * mvs[i]
        elif mode == "mv_all":
            if np.isfinite(mvs[i]):
                pa = +a_mv * mvs[i]
                pd_ = -a_mv * mvs[i]
        pmap[t] = (float(pa), float(pd_))
    return pmap


def fit_dc_smart(
    df_tr: pd.DataFrame, ref_dt: pd.Timestamp, te_teams: set, ext: ExternalStatsStore,
    hl: float = 365.0, reg: float = 25.0, prior_mode: str = "xg_xga_mvprom",
    mv_mode: str = "lag_only", a_xg: float = 0.10, a_mv: float = 0.12, prev: Optional[dict] = None,
) -> dict:
    teams = sorted(list(set(df_tr["Home"]) | set(df_tr["Away"])))
    all_t = sorted(list(set(teams) | set(te_teams)))
    t_idx = {t: i for i, t in enumerate(teams)}
    nt = len(teams)
    pmap = build_dc_priors(all_t, ref_dt, ext, mode=prior_mode, mv_mode=mv_mode, a_xg=a_xg, a_mv=a_mv)
    prior_att = np.array([pmap.get(t, (0.0, 0.0))[0] for t in teams], dtype=float)
    prior_dfn = np.array([pmap.get(t, (0.0, 0.0))[1] for t in teams], dtype=float)

    h_i = df_tr["Home"].map(t_idx).values
    a_i = df_tr["Away"].map(t_idx).values
    hg = df_tr["HG"].values.astype(float)
    ag = df_tr["AG"].values.astype(float)
    days = np.maximum(0.0, (ref_dt - df_tr["Date_parsed"]).dt.days.values.astype(float))
    w = np.exp(-np.log(2.0) * days / hl)
    idx00 = np.where((hg == 0) & (ag == 0))[0]
    idx01 = np.where((hg == 0) & (ag == 1))[0]
    idx10 = np.where((hg == 1) & (ag == 0))[0]
    idx11 = np.where((hg == 1) & (ag == 1))[0]
    pen_sum = 20.0

    def fg(th):
        mu, hfa, rho = th[0], th[1], th[2]
        att, dfn = th[3:3 + nt], th[3 + nt:]
        ll = np.clip(mu + hfa + att[h_i] + dfn[a_i], -4.0, 3.0)
        lm = np.clip(mu + att[a_i] + dfn[h_i], -4.0, 3.0)
        lam, mua = np.exp(ll), np.exp(lm)
        nll = np.sum(w * (lam - hg * ll + mua - ag * lm))
        g_ll, g_lm, g_rho = w * (lam - hg), w * (mua - ag), 0.0
        if idx00.size:
            raw = 1.0 - lam[idx00] * mua[idx00] * rho
            tc = np.maximum(raw, 1e-6)
            nll -= np.sum(w[idx00] * np.log(tc))
            ok = raw > 1e-6
            if ok.any():
                ii = idx00[ok]
                inv = w[ii] / tc[ok]
                g_ll[ii] += inv * lam[ii] * mua[ii] * rho
                g_lm[ii] += inv * lam[ii] * mua[ii] * rho
                g_rho += np.sum(inv * lam[ii] * mua[ii])
        if idx01.size:
            raw = 1.0 + lam[idx01] * rho
            tc = np.maximum(raw, 1e-6)
            nll -= np.sum(w[idx01] * np.log(tc))
            ok = raw > 1e-6
            if ok.any():
                ii = idx01[ok]
                inv = w[ii] / tc[ok]
                g_ll[ii] -= inv * lam[ii] * rho
                g_rho -= np.sum(inv * lam[ii])
        if idx10.size:
            raw = 1.0 + mua[idx10] * rho
            tc = np.maximum(raw, 1e-6)
            nll -= np.sum(w[idx10] * np.log(tc))
            ok = raw > 1e-6
            if ok.any():
                ii = idx10[ok]
                inv = w[ii] / tc[ok]
                g_lm[ii] -= inv * mua[ii] * rho
                g_rho -= np.sum(inv * mua[ii])
        if idx11.size:
            raw = 1.0 - rho
            tc = max(raw, 1e-6)
            nll -= np.sum(w[idx11]) * np.log(tc)
            if raw > 1e-6:
                g_rho += np.sum(w[idx11]) / tc
        am = float(np.mean(att))
        da_p, dd_p = att - prior_att, dfn - prior_dfn
        nll += 0.5 * reg * (np.sum(da_p * da_p) + np.sum(dd_p * dd_p)) + 0.5 * pen_sum * (am * am)
        g = np.zeros_like(th)
        g[0], g[1], g[2] = np.sum(g_ll + g_lm), np.sum(g_ll), g_rho
        ga, gd = reg * da_p + (pen_sum * am / nt), reg * dd_p
        np.add.at(ga, h_i, g_ll)
        np.add.at(ga, a_i, g_lm)
        np.add.at(gd, a_i, g_ll)
        np.add.at(gd, h_i, g_lm)
        g[3:3 + nt], g[3 + nt:] = ga, gd
        return float(nll), g

    x0 = np.zeros(3 + 2 * nt)
    if prev is not None:
        x0[0], x0[1], x0[2] = prev["mu"], prev["hfa"], prev["rho"]
        pt = prev["t_idx"]
        for t, i in t_idx.items():
            if t in pt:
                x0[3 + i], x0[3 + nt + i] = prev["att"][pt[t]], prev["dfn"][pt[t]]
    else:
        x0[0], x0[1], x0[2] = 0.2, 0.15, -0.05
    bnds = [(-2.0, 2.0), (-0.5, 1.0), (-0.22, 0.22)] + [(-2.5, 2.5)] * (2 * nt)
    th = minimize(fg, x0, jac=True, method="L-BFGS-B", bounds=bnds).x
    return {
        "t_idx": t_idx, "pmap": pmap, "mu": float(th[0]), "hfa": float(th[1]),
        "rho": float(th[2]), "att": th[3:3 + nt], "dfn": th[3 + nt:],
    }


def pred_dc_smart(m: dict, te: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ti, pm = m["t_idx"], m["pmap"]
    ah = np.array([m["att"][ti[t]] if t in ti else pm.get(t, (0.0, 0.0))[0] for t in te["Home"]])
    da = np.array([m["dfn"][ti[t]] if t in ti else pm.get(t, (0.0, 0.0))[1] for t in te["Away"]])
    aa = np.array([m["att"][ti[t]] if t in ti else pm.get(t, (0.0, 0.0))[0] for t in te["Away"]])
    dh = np.array([m["dfn"][ti[t]] if t in ti else pm.get(t, (0.0, 0.0))[1] for t in te["Home"]])
    lh = np.exp(np.clip(m["mu"] + m["hfa"] + ah + da, -2.5, 2.2))
    la = np.exp(np.clip(m["mu"] + aa + dh, -2.5, 2.2))
    P, mat = dc_probs(lh, la, m["rho"])
    return P, mat, lh, la


def fit_predict_ord_logit(X_tr_df: pd.DataFrame, y_tr_act: np.ndarray, X_te_df: pd.DataFrame, reg: float = 8.0) -> np.ndarray:
    # NaN安全: 全NaN列は0埋め、部分NaNは学習中央値埋め（未来リークゼロ）
    Xtr_raw = X_tr_df.copy().astype(float)
    Xte_raw = X_te_df.copy().astype(float)
    meds = Xtr_raw.median().fillna(0.0)
    Xtr_np = Xtr_raw.fillna(meds).values
    Xte_np = Xte_raw.fillna(meds).values
    sc = StandardScaler()
    Xtr, Xte = sc.fit_transform(Xtr_np), sc.transform(Xte_np)
    y_ord = 2 - y_tr_act

    def nll(th):
        t1 = th[0]
        t2 = t1 + np.exp(np.clip(th[1], -4.0, 3.0))
        z = np.clip(Xtr @ th[2:], -12.0, 12.0)
        c1 = 1.0 / (1.0 + np.exp(-(t1 - z)))
        c2 = 1.0 / (1.0 + np.exp(-(t2 - z)))
        ps = np.where(
            y_ord == 0, np.clip(c1, 1e-7, 1.0),
            np.where(y_ord == 1, np.clip(c2 - c1, 1e-7, 1.0), np.clip(1.0 - c2, 1e-7, 1.0)),
        )
        return float(-np.mean(np.log(ps)) + 0.5 * (reg / len(y_ord)) * np.sum(th[2:] ** 2))

    x0 = np.zeros(2 + Xtr.shape[1])
    x0[0], x0[1] = -0.6, 0.1
    th = minimize(nll, x0, method="BFGS").x
    t1 = th[0]
    t2 = t1 + np.exp(np.clip(th[1], -4.0, 3.0))
    z = np.clip(Xte @ th[2:], -12.0, 12.0)
    c1 = 1.0 / (1.0 + np.exp(-(t1 - z)))
    c2 = 1.0 / (1.0 + np.exp(-(t2 - z)))
    P = np.clip(np.column_stack([1.0 - c2, c2 - c1, c1]), 1e-6, 1.0)
    return P / P.sum(axis=1, keepdims=True)


# ---------------------------------------------------------------------
# 6. 特徴量セット定義 (R4/R5で勝ち抜いた厳選構造 + xGA/xGD/AvgMV_Z)
# ---------------------------------------------------------------------
BASE_XG_COMPACT = [
    "Home_cat", "Away_cat", "Elo_Diff", "Pi_Diff", "OA_LogHG", "OA_LogAG", "OA_Diff",
    "Home_EmaPts", "Away_EmaPts", "Home_Rest", "Away_Rest", "Rest_Diff",
    "Home_Prom", "Away_Prom", "Home_xG", "Away_xG", "xG_Diff",
]
XGA_CORE = ["Home_xGA", "Away_xGA", "xGA_Diff_Match", "Home_xGADiff", "Away_xGADiff", "Home_xGD", "Away_xGD", "xGD_Diff"]
MV_LAG_COLS = ["H_MVl_AvgZ", "A_MVl_AvgZ", "MVl_AvgZ_Diff"]
MV_CUR_COLS = ["H_MVc_AvgZ", "A_MVc_AvgZ", "MVc_AvgZ_Diff"]
MV_USE_COLS = ["H_MV_AvgZ", "A_MV_AvgZ", "MV_AvgZ_Diff"]

COMPACT_V72 = BASE_XG_COMPACT + XGA_CORE + MV_USE_COLS

OPPADJ_V72 = [
    "Home_cat", "Away_cat", "Home_Elo", "Away_Elo", "Elo_Diff", "Elo_AbsDiff", "Home_EloTrend5", "Away_EloTrend5",
    "Pi_H", "Pi_A", "Pi_Diff", "Pi_AbsDiff", "OA_ExpHG", "OA_ExpAG", "OA_Diff", "OA_Tot",
    "OA_HAtt", "OA_HDef", "OA_AAtt", "OA_ADef",
    "OA_H_ResF10", "OA_H_ResA10", "OA_A_ResF10", "OA_A_ResA10",
    "OA_H_ResF20", "OA_H_ResA20", "OA_A_ResF20", "OA_A_ResA20",
    "Home_GF5", "Home_GA5", "Home_Pts5", "Away_GF5", "Away_GA5", "Away_Pts5",
    "Home_GF10", "Home_GA10", "Home_Pts10", "Home_GD10", "Away_GF10", "Away_GA10", "Away_Pts10", "Away_GD10",
    "Home_EmaGF", "Home_EmaGA", "Home_EmaPts", "Away_EmaGF", "Away_EmaGA", "Away_EmaPts",
    "Home_HPts10", "Home_HGD10", "Away_APts10", "Away_AGD10",
    "Home_Rest", "Away_Rest", "Rest_Diff", "Home_Midweek", "Away_Midweek", "Home_Prom", "Away_Prom", "Season_MatchNum",
    "Home_xG", "Away_xG", "xG_Diff", "Home_xGRes", "Away_xGRes",
] + XGA_CORE + MV_USE_COLS

RESID_V72 = [
    "Home_cat", "Away_cat", "Elo_Diff", "Pi_Diff", "Home_EloTrend5", "Away_EloTrend5",
    "Home_EmaGF", "Home_EmaGA", "Home_EmaPts", "Away_EmaGF", "Away_EmaGA", "Away_EmaPts",
    "Home_HPts10", "Away_APts10", "Home_Rest", "Away_Rest", "Rest_Diff",
    "Home_Prom", "Away_Prom", "Season_MatchNum", "Home_xG", "Away_xG", "xG_Diff",
] + XGA_CORE + MV_USE_COLS

RAT_V72 = [
    "Elo_Diff", "Elo_AbsDiff", "Pi_Diff", "Pi_AbsDiff", "OA_LogHG", "OA_LogAG", "OA_Diff", "OA_Tot",
    "Rest_Diff", "Home_Midweek", "Away_Midweek", "Home_Prom", "Away_Prom",
]

LGB_PARAMS = dict(
    objective="poisson", learning_rate=0.025, num_leaves=10, min_child_samples=45,
    colsample_bytree=0.72, subsample=0.8, subsample_freq=1,
    reg_alpha=2.0, reg_lambda=6.0, n_estimators=180, verbose=-1, n_jobs=-1,
)
LGB_RES_PARAMS = dict(
    objective="poisson", learning_rate=0.02, num_leaves=7, min_child_samples=60,
    feature_fraction=0.75, bagging_fraction=0.8, bagging_freq=1,
    lambda_l1=3.0, lambda_l2=10.0, verbose=-1, n_jobs=-1,
)

CORE_MODELS = ["DC_Smart", "LGBM_Compact_wCat", "LGBM_OppAdj_wCat", "LGBM_Resid_OA_wCat", "Rating_OrdLogit"]
MATRIX_MODELS = ["DC_Smart", "LGBM_Compact_wCat", "LGBM_OppAdj_wCat", "LGBM_Resid_OA_wCat"]


def fit_predict_lgb_pois(tr: pd.DataFrame, te: pd.DataFrame, cols: List[str], seeds: List[int]) -> Tuple[np.ndarray, np.ndarray]:
    ytr_h, ytr_a = tr["HG"].values, tr["AG"].values
    lhp = np.zeros(len(te))
    lap = np.zeros(len(te))
    for sd in seeds:
        mh = lgb.LGBMRegressor(**LGB_PARAMS, random_state=sd).fit(tr[cols], ytr_h)
        ma = lgb.LGBMRegressor(**LGB_PARAMS, random_state=sd).fit(tr[cols], ytr_a)
        lhp += mh.predict(te[cols]) / len(seeds)
        lap += ma.predict(te[cols]) / len(seeds)
    return lhp, lap


def fit_predict_lgb_resid(tr: pd.DataFrame, te: pd.DataFrame, cols: List[str], seeds: List[int]) -> Tuple[np.ndarray, np.ndarray]:
    ytr_h, ytr_a = tr["HG"].values, tr["AG"].values
    btr_h = np.log(np.clip(tr["OA_ExpHG"].values, 0.15, 5.0))
    btr_a = np.log(np.clip(tr["OA_ExpAG"].values, 0.15, 5.0))
    bte_h = np.log(np.clip(te["OA_ExpHG"].values, 0.15, 5.0))
    bte_a = np.log(np.clip(te["OA_ExpAG"].values, 0.15, 5.0))
    lhp = np.zeros(len(te))
    lap = np.zeros(len(te))
    for sd in seeds:
        p = dict(LGB_RES_PARAMS, seed=sd)
        bh = lgb.train(p, lgb.Dataset(tr[cols], label=ytr_h, init_score=btr_h), num_boost_round=80)
        ba = lgb.train(p, lgb.Dataset(tr[cols], label=ytr_a, init_score=btr_a), num_boost_round=80)
        lhp += np.exp(np.clip(bte_h + bh.predict(te[cols], raw_score=True), -2.5, 2.2)) / len(seeds)
        lap += np.exp(np.clip(bte_a + ba.predict(te[cols], raw_score=True), -2.5, 2.2)) / len(seeds)
    return lhp, lap


# ---------------------------------------------------------------------
# 7. 正則化アンサンブル & 温度/切片キャリブレーション
# ---------------------------------------------------------------------
def blend_probs(preds: Dict[str, np.ndarray], names: List[str], w: np.ndarray) -> np.ndarray:
    return sum(w[i] * preds[names[i]] for i in range(len(names)))


def apply_calibration(P: np.ndarray, th: np.ndarray) -> np.ndarray:
    inv_t = np.exp(np.clip(th[0], -0.5, 0.5))
    lg = inv_t * np.log(np.clip(P, 1e-6, 1.0))
    lg[:, 0] += float(np.clip(th[1], -0.4, 0.4))
    lg[:, 1] += float(np.clip(th[2], -0.4, 0.4))
    lg -= lg.max(axis=1, keepdims=True)
    ep = np.exp(lg)
    return ep / ep.sum(axis=1, keepdims=True)


def fit_ens_and_cal(
    preds: Dict[str, np.ndarray], names: List[str], y: np.ndarray,
    mask: np.ndarray, l2_w: float = 0.0020, l2_c: float = 0.0008,
) -> Tuple[np.ndarray, np.ndarray]:
    k = len(names)
    w0 = np.ones(k) / k

    def obj_w(w):
        return calc_rps(blend_probs(preds, names, w)[mask], y[mask]) + l2_w * float(np.sum((w - w0) ** 2))

    rw = minimize(
        obj_w, w0, method="SLSQP", bounds=[(0.0, 1.0)] * k,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
    )
    w_opt = rw.x
    P_tr = blend_probs(preds, names, w_opt)[mask]

    def obj_c(th):
        return calc_rps(apply_calibration(P_tr, th), y[mask]) + l2_c * float(np.sum(th ** 2))

    rc = minimize(obj_c, np.zeros(3), method="Nelder-Mead")
    return w_opt, rc.x


# ---------------------------------------------------------------------
# 8. ウォークフォワード検証 & 新データアブレーション
# ---------------------------------------------------------------------
def run_walk_forward(df_feat: pd.DataFrame, ext: ExternalStatsStore, cfg: dict) -> dict:
    eval_start = pd.Timestamp(cfg["EVAL_START"])
    max_dt = df_feat["Date_parsed"].max()
    edges = []
    cur = eval_start
    while cur <= max_dt:
        edges.append(cur)
        cur = cur + pd.Timedelta(days=int(cfg["WINDOW_DAYS"]))
    edges.append(max_dt + pd.Timedelta(days=1))

    eval_df = df_feat[df_feat["Date_parsed"] >= eval_start].copy().reset_index(drop=True)
    n_ev = len(eval_df)
    preds = {k: np.zeros((n_ev, 3)) for k in CORE_MODELS}
    mats = {k: np.zeros((n_ev, 10, 10)) for k in MATRIX_MODELS}
    scll = {k: np.zeros(n_ev) for k in MATRIX_MODELS}

    # アブレーション比較用 (任意)
    abl_names = []
    if cfg["RUN_ABLATION"]:
        abl_names = ["Abl_DC_Base", "Abl_M0_xG", "Abl_M1_xGA", "Abl_M2_xGA_MVlag", "Abl_M3_xGA_MVcur"]
        for k in abl_names:
            preds[k] = np.zeros((n_ev, 3))

    dc_prev = None
    dc_base_prev = None
    t0 = time.time()
    print(f"\n[RUN] Walk-forward validation: {len(edges) - 1} windows / {n_ev} matches ...")
    for wi in range(len(edges) - 1):
        if wi % 18 == 0:
            print(f"  progress: {wi}/{len(edges) - 1} ({time.time() - t0:.1f}s)")
        ws, we = edges[wi], edges[wi + 1]
        tr = df_feat[df_feat["Date_parsed"] < ws]
        tm = (eval_df["Date_parsed"] >= ws) & (eval_df["Date_parsed"] < we)
        if not tm.any() or len(tr) < 50:
            continue
        te = eval_df[tm]
        ti = np.where(tm.values)[0]
        te_teams = set(te["Home"]) | set(te["Away"])
        yte_h = np.minimum(te["HG"].values, 9)
        yte_a = np.minimum(te["AG"].values, 9)

        def rec_sc(name, mat):
            scll[name][ti] = -np.log(np.clip(mat[np.arange(len(te)), yte_h, yte_a], 1e-6, 1.0))

        # 1) DC_Smart
        dm = fit_dc_smart(
            tr, ws, te_teams, ext, hl=cfg["DC_HL"], reg=cfg["DC_REG"],
            prior_mode=cfg["DC_PRIOR_MODE"], mv_mode=cfg["MV_BACKTEST_MODE"],
            a_xg=cfg["DC_A_XG"], a_mv=cfg["DC_A_MV"], prev=dc_prev,
        )
        dc_prev = dm
        P_dc, m_dc, _, _ = pred_dc_smart(dm, te)
        preds["DC_Smart"][ti] = P_dc
        mats["DC_Smart"][ti] = m_dc
        rec_sc("DC_Smart", m_dc)

        # 2) LGBM Compact v7.2
        lh, la = fit_predict_lgb_pois(tr, te, COMPACT_V72, cfg["COMPACT_SEEDS"])
        P_c, m_c = dc_probs(lh, la, rho=dm["rho"])
        preds["LGBM_Compact_wCat"][ti] = P_c
        mats["LGBM_Compact_wCat"][ti] = m_c
        rec_sc("LGBM_Compact_wCat", m_c)

        # 3) LGBM OppAdj v7.2
        lh, la = fit_predict_lgb_pois(tr, te, OPPADJ_V72, cfg["FULL_SEEDS"])
        P_o, m_o = dc_probs(lh, la, rho=dm["rho"])
        preds["LGBM_OppAdj_wCat"][ti] = P_o
        mats["LGBM_OppAdj_wCat"][ti] = m_o
        rec_sc("LGBM_OppAdj_wCat", m_o)

        # 4) LGBM Residual OA v7.2
        lh, la = fit_predict_lgb_resid(tr, te, RESID_V72, cfg["FULL_SEEDS"])
        P_r, m_r = dc_probs(lh, la, rho=dm["rho"])
        preds["LGBM_Resid_OA_wCat"][ti] = P_r
        mats["LGBM_Resid_OA_wCat"][ti] = m_r
        rec_sc("LGBM_Resid_OA_wCat", m_r)

        # 5) Rating OrdLogit
        preds["Rating_OrdLogit"][ti] = fit_predict_ord_logit(tr[RAT_V72], tr["act"].values, te[RAT_V72], reg=8.0)

        # アブレーション比較
        if cfg["RUN_ABLATION"]:
            db = fit_dc_smart(tr, ws, te_teams, ext, hl=cfg["DC_HL"], reg=cfg["DC_REG"], prior_mode="none", prev=dc_base_prev)
            dc_base_prev = db
            preds["Abl_DC_Base"][ti] = pred_dc_smart(db, te)[0]
            for aname, acols in [
                ("Abl_M0_xG", BASE_XG_COMPACT),
                ("Abl_M1_xGA", BASE_XG_COMPACT + XGA_CORE),
                ("Abl_M2_xGA_MVlag", BASE_XG_COMPACT + XGA_CORE + MV_LAG_COLS),
                ("Abl_M3_xGA_MVcur", BASE_XG_COMPACT + XGA_CORE + MV_CUR_COLS),
            ]:
                alh, ala = fit_predict_lgb_pois(tr, te, acols, [42, 2026])
                preds[aname][ti] = dc_probs(alh, ala, rho=0.0)[0]

    return {"eval_df": eval_df, "preds": preds, "mats": mats, "scll": scll, "abl_names": abl_names}


def evaluate_and_report(wf: dict, cfg: dict) -> Tuple[np.ndarray, np.ndarray]:
    eval_df = wf["eval_df"]
    preds = wf["preds"]
    mats = wf["mats"]
    scll = wf["scll"]
    abl_names = wf["abl_names"]

    y_act = eval_df["act"].values
    edates = eval_df["Date_parsed"]
    holdout_dt = pd.Timestamp(cfg["HOLDOUT_START"])
    m_dev = (edates < holdout_dt).values
    m_hold = (edates >= holdout_dt).values
    P_mkt = odds_to_probs(eval_df, ("AvgCH", "AvgCD", "AvgCA"))

    # LOYO-CV (2021-2025) + 完全ブラインドホールドアウト (2026〜)
    oof_raw = np.zeros((len(eval_df), 3))
    oof_cal = np.zeros((len(eval_df), 3))
    dev_years = sorted(edates[m_dev].dt.year.unique())
    for yr in dev_years:
        my = (edates.dt.year == yr).values
        mt = m_dev & (~my)
        if mt.sum() < 50:
            Pr_u = blend_probs(preds, CORE_MODELS, np.ones(len(CORE_MODELS)) / len(CORE_MODELS))
            oof_raw[my] = Pr_u[my]
            oof_cal[my] = Pr_u[my]
            continue
        wy, cy = fit_ens_and_cal(preds, CORE_MODELS, y_act, mt, cfg["ENS_L2_REG"], cfg["CAL_L2_REG"])
        Pr = blend_probs(preds, CORE_MODELS, wy)
        oof_raw[my] = Pr[my]
        oof_cal[my] = apply_calibration(Pr[my], cy)

    w_final, c_final = fit_ens_and_cal(preds, CORE_MODELS, y_act, m_dev if m_dev.sum() >= 50 else np.ones(len(y_act), bool),
                                       cfg["ENS_L2_REG"], cfg["CAL_L2_REG"])
    if m_hold.any():
        Pr_h = blend_probs(preds, CORE_MODELS, w_final)
        oof_raw[m_hold] = Pr_h[m_hold]
        oof_cal[m_hold] = apply_calibration(Pr_h[m_hold], c_final)

    # スコア行列の重み付き統合（1X2はキャリブレーション後確率に整合）
    mw_raw = np.array([w_final[CORE_MODELS.index(mn)] for mn in MATRIX_MODELS])
    mw = mw_raw / np.maximum(mw_raw.sum(), 1e-9)
    oof_mat = sum(mw[i] * mats[MATRIX_MODELS[i]] for i in range(len(MATRIX_MODELS)))
    oof_mat = align_matrix_to_hda(oof_mat, oof_cal)
    yte_h, yte_a = np.minimum(eval_df["HG"].values, 9), np.minimum(eval_df["AG"].values, 9)
    oof_scll = -np.log(np.clip(oof_mat[np.arange(len(eval_df)), yte_h, yte_a], 1e-6, 1.0))

    # --- 表示レポート ---
    diag_rows = []
    print(f"\n=== 【ヤタガラスAI v7.2 総合スコアボード (全{len(eval_df)}試合 / MV_MODE={cfg['MV_BACKTEST_MODE']} / DC_PRIOR={cfg['DC_PRIOR_MODE']})】 ===")
    print(f"{'モデル名':22s} | {'正答率':>6s} | {'RPS':>6s} | {'LL':>6s} | {'ScLL':>6s} | {'引分%':>5s} | {'自信度S':>13s} | {'自信度A':>13s}")
    print("-" * 102)
    show = []
    if P_mkt is not None:
        show.append(("MARKET_AvgC(天井)", P_mkt, np.nan))
    for k in CORE_MODELS:
        show.append((k, preds[k], scll[k].mean() if k in scll else np.nan))
    show.append(("ENS_v72_raw(OOF)", oof_raw, np.nan))
    show.append(("ENS_v72_cal(OOF)", oof_cal, float(oof_scll.mean())))

    for lbl, P, scv in show:
        ok = np.all(np.isfinite(P), axis=1)
        st = summarize_metrics(P[ok], y_act[ok])
        sc_s = f"{scv:.4f}" if np.isfinite(scv) else "   -  "
        print(f"{lbl:22s} | {st['acc']:5.1f}% | {st['rps']:.4f} | {st['ll']:.4f} | {sc_s:>6s} | {st['draw_pct']:4.1f}% | {st['s_str']:>13s} | {st['a_str']:>13s}")
        diag_rows.append({"Section": "Overall", "Name": lbl, **st, "ScLL": scv})

    if m_dev.any() and m_hold.any():
        print("\n=== 【開発期間 LOYO-CV vs 完全ブラインド(2026〜)】 ===")
        print(f"{'モデル名':22s} | {'Dev RPS':>7s} {'LL':>6s} {'正答':>6s} | {'Hold RPS':>8s} {'LL':>6s} {'正答':>6s}")
        print("-" * 74)
        for lbl, P, _ in show:
            ok1 = m_dev & np.all(np.isfinite(P), axis=1)
            ok2 = m_hold & np.all(np.isfinite(P), axis=1)
            s1 = summarize_metrics(P[ok1], y_act[ok1]) if ok1.any() else None
            s2 = summarize_metrics(P[ok2], y_act[ok2]) if ok2.any() else None
            if s1 and s2:
                print(f"{lbl:22s} |  {s1['rps']:.4f} {s1['ll']:.4f} {s1['acc']:5.1f}% |   {s2['rps']:.4f} {s2['ll']:.4f} {s2['acc']:5.1f}%")

    if abl_names:
        print("\n=== 【新データ アブレーション比較 (xG → +xGA → +前年MV → +当年MV)】 ===")
        print(f"{'構成':22s} | {'全RPS':>6s} | {'Dev RPS':>7s} | {'Hold RPS':>8s} | {'昇格絡みRPS':>11s}")
        print("-" * 68)
        prom_any = (eval_df["Home_Prom"].values > 0) | (eval_df["Away_Prom"].values > 0)
        for k in abl_names + ["DC_Smart"]:
            r_all = calc_rps(preds[k], y_act)
            r_d = calc_rps(preds[k][m_dev], y_act[m_dev]) if m_dev.any() else np.nan
            r_h = calc_rps(preds[k][m_hold], y_act[m_hold]) if m_hold.any() else np.nan
            r_p = calc_rps(preds[k][prom_any], y_act[prom_any]) if prom_any.any() else np.nan
            print(f"{k:22s} | {r_all:.4f} |  {r_d:.4f} |   {r_h:.4f} |      {r_p:.4f}")
            diag_rows.append({"Section": "Ablation", "Name": k, "rps": r_all, "dev_rps": r_d, "hold_rps": r_h, "prom_rps": r_p})

    print("\n=== 【採用重み & 正則化キャリブレーション】 ===")
    for n, wv in sorted(zip(CORE_MODELS, w_final), key=lambda x: -x[1]):
        print(f"  {n:22s}: {wv:.3f}")
    print(f"  温度 T = {np.exp(-c_final[0]):.3f} | b_H = {c_final[1]:+.3f} | b_D = {c_final[2]:+.3f}")

    # 弱点解剖 & H/D/A校正チェック
    print(f"\n  H/D/A 平均確率 | 実測: H={(y_act==0).mean()*100:.1f}% D={(y_act==1).mean()*100:.1f}% A={(y_act==2).mean()*100:.1f}%")
    if P_mkt is not None:
        okm = np.all(np.isfinite(P_mkt), axis=1)
        print(f"                 | 市場: H={P_mkt[okm,0].mean()*100:.1f}% D={P_mkt[okm,1].mean()*100:.1f}% A={P_mkt[okm,2].mean()*100:.1f}%")
    print(f"                 | 新AI: H={oof_cal[:,0].mean()*100:.1f}% D={oof_cal[:,1].mean()*100:.1f}% A={oof_cal[:,2].mean()*100:.1f}%")

    if P_mkt is not None:
        print("\n=== 【弱点解剖：ENS_v72_cal(OOF) vs MARKET_AvgC】 ===")
        okm = np.all(np.isfinite(P_mkt), axis=1)
        mm = np.where(okm, P_mkt.max(axis=1), -1.0)
        prom_any = (eval_df["Home_Prom"].values > 0) | (eval_df["Away_Prom"].values > 0)
        early = eval_df["Season_MatchNum"].values <= 5
        late = eval_df["Season_MatchNum"].values >= 25
        for slbl, sm in [
            ("全体", okm),
            ("堅い試合 (市場1位>=55%)", okm & (mm >= 0.55)),
            ("やや有利 (市場1位45-55%)", okm & (mm >= 0.45) & (mm < 0.55)),
            ("超接戦 (市場1位<45%)", okm & (mm < 0.45)),
            ("昇格/新規チーム絡み", okm & prom_any),
            ("既存J1同士", okm & (~prom_any)),
            ("開幕〜5戦目", okm & early),
            ("中盤(6〜24戦目)", okm & (~early) & (~late)),
            ("終盤(25戦目以降)", okm & late),
        ]:
            if sm.sum() == 0:
                continue
            rm, ra = calc_rps(P_mkt[sm], y_act[sm]), calc_rps(oof_cal[sm], y_act[sm])
            am = (np.argmax(P_mkt[sm], axis=1) == y_act[sm]).mean() * 100.0
            aa = (np.argmax(oof_cal[sm], axis=1) == y_act[sm]).mean() * 100.0
            print(f"  {slbl:22s}(N={sm.sum():4d}) | 市場:{rm:.4f}({am:4.1f}%) | 新AI:{ra:.4f}({aa:4.1f}%) | ΔRPS:{ra-rm:+.4f}")

    # 年別スコア & OOF履歴保存
    print("\n=== 【年別 RPS】 ===")
    for yr in sorted(edates.dt.year.unique()):
        ym = (edates.dt.year == yr).values
        ra = calc_rps(oof_cal[ym], y_act[ym])
        aa = (np.argmax(oof_cal[ym], axis=1) == y_act[ym]).mean() * 100.0
        if P_mkt is not None and np.all(np.isfinite(P_mkt[ym])):
            rm = calc_rps(P_mkt[ym], y_act[ym])
            print(f"  {yr} (N={ym.sum():3d}) | 市場:{rm:.4f} | 新AI:{ra:.4f}({aa:4.1f}%) | ΔRPS:{ra-rm:+.4f}")
        else:
            print(f"  {yr} (N={ym.sum():3d}) | 新AI:{ra:.4f}({aa:4.1f}%)")

    # 診断CSV・OOF履歴CSV出力
    pd.DataFrame(diag_rows).to_csv(cfg["OUT_DIAG_CSV"], index=False, encoding="utf-8-sig")
    oof_out = eval_df[["Date_parsed", "Home", "Away", "HG", "AG", "act"]].copy()
    oof_out["P_H"] = np.round(oof_cal[:, 0] * 100, 2)
    oof_out["P_D"] = np.round(oof_cal[:, 1] * 100, 2)
    oof_out["P_A"] = np.round(oof_cal[:, 2] * 100, 2)
    oof_out["Rank"] = [confidence_tier(p) for p in oof_cal]
    oof_out["Top3_Scores"] = [", ".join(f"{s}({p:.1f}%)" for s, p in top_k_scorelines(oof_mat[i], 3)) for i in range(len(eval_df))]
    oof_out.to_csv(cfg["OUT_OOF_CSV"], index=False, encoding="utf-8-sig")
    print(f"\n[SAVED] {cfg['OUT_DIAG_CSV']} / {cfg['OUT_OOF_CSV']}")

    return w_final, c_final


# ---------------------------------------------------------------------
# 9. 本番全量学習 & クラブ総合力ランキング / 次回節予測エンジン
# ---------------------------------------------------------------------
class YatagarasuAI:
    def __init__(self, df_all: pd.DataFrame, ext: ExternalStatsStore, cfg: dict,
                 w_ens: np.ndarray, cal_th: np.ndarray):
        self.cfg = cfg
        self.ext = ext
        self.w_ens = w_ens
        self.cal_th = cal_th
        self.df_all = df_all
        self.last_dt = df_all["Date_parsed"].max()
        self.ref_dt = self.last_dt + pd.Timedelta(days=1)

        # 本番推論では最新利用可能MV("live")を使って特徴量構築 & 全量学習
        self.df_tr, self.state, self.all_cats = build_features(df_all, ext, mv_mode="live")
        self.dc_model = fit_dc_smart(
            self.df_tr, self.ref_dt, set(self.all_cats), ext,
            hl=cfg["DC_HL"], reg=cfg["DC_REG"], prior_mode=cfg["DC_PRIOR_MODE"],
            mv_mode="live", a_xg=cfg["DC_A_XG"], a_mv=cfg["DC_A_MV"],
        )
        # LGBM系は全量で再学習
        self.lgb_compact = [
            (lgb.LGBMRegressor(**LGB_PARAMS, random_state=sd).fit(self.df_tr[COMPACT_V72], self.df_tr["HG"].values),
             lgb.LGBMRegressor(**LGB_PARAMS, random_state=sd).fit(self.df_tr[COMPACT_V72], self.df_tr["AG"].values))
            for sd in cfg["COMPACT_SEEDS"]
        ]
        self.lgb_oppadj = [
            (lgb.LGBMRegressor(**LGB_PARAMS, random_state=sd).fit(self.df_tr[OPPADJ_V72], self.df_tr["HG"].values),
             lgb.LGBMRegressor(**LGB_PARAMS, random_state=sd).fit(self.df_tr[OPPADJ_V72], self.df_tr["AG"].values))
            for sd in cfg["FULL_SEEDS"]
        ]
        btr_h = np.log(np.clip(self.df_tr["OA_ExpHG"].values, 0.15, 5.0))
        btr_a = np.log(np.clip(self.df_tr["OA_ExpAG"].values, 0.15, 5.0))
        self.lgb_resid = [
            (lgb.train(dict(LGB_RES_PARAMS, seed=sd), lgb.Dataset(self.df_tr[RESID_V72], label=self.df_tr["HG"].values, init_score=btr_h), num_boost_round=80),
             lgb.train(dict(LGB_RES_PARAMS, seed=sd), lgb.Dataset(self.df_tr[RESID_V72], label=self.df_tr["AG"].values, init_score=btr_a), num_boost_round=80))
            for sd in cfg["FULL_SEEDS"]
        ]
        self._fit_ord_logit()

    def _fit_ord_logit(self) -> None:
        X = self.df_tr[RAT_V72].copy().astype(float)
        self.ord_meds = X.median().fillna(0.0)
        self.ord_sc = StandardScaler()
        Xtr = self.ord_sc.fit_transform(X.fillna(self.ord_meds).values)
        y_ord = 2 - self.df_tr["act"].values
        reg = 8.0

        def nll(th):
            t1 = th[0]
            t2 = t1 + np.exp(np.clip(th[1], -4.0, 3.0))
            z = np.clip(Xtr @ th[2:], -12.0, 12.0)
            c1 = 1.0 / (1.0 + np.exp(-(t1 - z)))
            c2 = 1.0 / (1.0 + np.exp(-(t2 - z)))
            ps = np.where(
                y_ord == 0, np.clip(c1, 1e-7, 1.0),
                np.where(y_ord == 1, np.clip(c2 - c1, 1e-7, 1.0), np.clip(1.0 - c2, 1e-7, 1.0)),
            )
            return float(-np.mean(np.log(ps)) + 0.5 * (reg / len(y_ord)) * np.sum(th[2:] ** 2))

        x0 = np.zeros(2 + Xtr.shape[1])
        x0[0], x0[1] = -0.6, 0.1
        self.ord_th = minimize(nll, x0, method="BFGS").x

    def _pred_ord_logit(self, X_te_df: pd.DataFrame) -> np.ndarray:
        Xte = self.ord_sc.transform(X_te_df.copy().astype(float).fillna(self.ord_meds).values)
        t1 = self.ord_th[0]
        t2 = t1 + np.exp(np.clip(self.ord_th[1], -4.0, 3.0))
        z = np.clip(Xte @ self.ord_th[2:], -12.0, 12.0)
        c1 = 1.0 / (1.0 + np.exp(-(t1 - z)))
        c2 = 1.0 / (1.0 + np.exp(-(t2 - z)))
        P = np.clip(np.column_stack([1.0 - c2, c2 - c1, c1]), 1e-6, 1.0)
        return P / P.sum(axis=1, keepdims=True)

    def export_team_power(self, out_path: str) -> pd.DataFrame:
        ti = self.dc_model["t_idx"]
        rows = []
        recent_dt = self.last_dt - pd.Timedelta(days=180)
        active = sorted(list(set(self.df_all[self.df_all["Date_parsed"] >= recent_dt]["Home"]) |
                             set(self.df_all[self.df_all["Date_parsed"] >= recent_dt]["Away"])))
        if not active:
            active = list(self.all_cats)
        for t in active:
            xg, _ = self.ext.get_xg(t, self.ref_dt)
            xga, _, xga_d_lat = self.ext.get_xga(t, self.ref_dt)
            mv_z = self.ext.get_mv_avg_z(t, int(self.ref_dt.year), mode="live")
            dc_a = float(self.dc_model["att"][ti[t]]) if t in ti else np.nan
            dc_d = float(self.dc_model["dfn"][ti[t]]) if t in ti else np.nan
            rows.append({
                "Team": t,
                "Elo": round(self.state["elo"].get(t, 1500.0), 1),
                "Pi_Mean": round(0.5 * (pi_exp(self.state["pi_h"].get(t, 0.0)) + pi_exp(self.state["pi_a"].get(t, 0.0))), 3),
                "DC_Att": round(dc_a, 3) if np.isfinite(dc_a) else np.nan,
                "DC_Def(負=堅守)": round(dc_d, 3) if np.isfinite(dc_d) else np.nan,
                "DC_Net": round(dc_a - dc_d, 3) if (np.isfinite(dc_a) and np.isfinite(dc_d)) else np.nan,
                "Past_xG": round(xg, 3) if np.isfinite(xg) else np.nan,
                "Past_xGA": round(xga, 3) if np.isfinite(xga) else np.nan,
                "Past_xGD": round(xg - xga, 3) if (np.isfinite(xg) and np.isfinite(xga)) else np.nan,
                "Latest_xGADiff": round(xga_d_lat, 3) if np.isfinite(xga_d_lat) else np.nan,
                "AvgMV_Z": round(mv_z, 3) if np.isfinite(mv_z) else np.nan,
            })
        df_pw = pd.DataFrame(rows).sort_values("DC_Net", ascending=False).reset_index(drop=True)
        df_pw.to_csv(out_path, index=False, encoding="utf-8-sig")
        print(f"[SAVED] {out_path} ({len(df_pw)} clubs)")
        return df_pw

    def _build_alerts(self, row: pd.Series) -> str:
        flags = []
        if np.isfinite(row.get("Home_xGADiff_Latest", np.nan)):
            if row["Home_xGADiff_Latest"] <= -0.25:
                flags.append(f"H守備上振れ反動注意({row['Home_xGADiff_Latest']:+.2f})")
            elif row["Home_xGADiff_Latest"] >= 0.25:
                flags.append(f"H守備不運/改善余地({row['Home_xGADiff_Latest']:+.2f})")
        if np.isfinite(row.get("Away_xGADiff_Latest", np.nan)):
            if row["Away_xGADiff_Latest"] <= -0.25:
                flags.append(f"A守備上振れ反動注意({row['Away_xGADiff_Latest']:+.2f})")
            elif row["Away_xGADiff_Latest"] >= 0.25:
                flags.append(f"A守備不運/改善余地({row['Away_xGADiff_Latest']:+.2f})")
        if row.get("Home_Midweek", 0) > 0:
            flags.append(f"H中{int(row['Home_Rest'])}日疲労")
        if row.get("Away_Midweek", 0) > 0:
            flags.append(f"A中{int(row['Away_Rest'])}日疲労")
        if np.isfinite(row.get("MV_AvgZ_Diff", np.nan)) and abs(row["MV_AvgZ_Diff"]) >= 1.2:
            side = "H" if row["MV_AvgZ_Diff"] > 0 else "A"
            flags.append(f"{side}戦力単価優位(Z差{abs(row['MV_AvgZ_Diff']):.2f})")
        return " / ".join(flags)

    def predict(self, fixtures: pd.DataFrame, out_path: Optional[str] = None) -> pd.DataFrame:
        te = build_fixture_features(fixtures, self.state, self.ext, self.all_cats, mv_mode="live")
        rho = self.dc_model["rho"]
        P_dc, m_dc, lh_dc, la_dc = pred_dc_smart(self.dc_model, te)

        lh_c = sum(mh.predict(te[COMPACT_V72]) for mh, _ in self.lgb_compact) / len(self.lgb_compact)
        la_c = sum(ma.predict(te[COMPACT_V72]) for _, ma in self.lgb_compact) / len(self.lgb_compact)
        P_c, m_c = dc_probs(lh_c, la_c, rho=rho)

        lh_o = sum(mh.predict(te[OPPADJ_V72]) for mh, _ in self.lgb_oppadj) / len(self.lgb_oppadj)
        la_o = sum(ma.predict(te[OPPADJ_V72]) for _, ma in self.lgb_oppadj) / len(self.lgb_oppadj)
        P_o, m_o = dc_probs(lh_o, la_o, rho=rho)

        bte_h = np.log(np.clip(te["OA_ExpHG"].values, 0.15, 5.0))
        bte_a = np.log(np.clip(te["OA_ExpAG"].values, 0.15, 5.0))
        lh_r = sum(np.exp(np.clip(bte_h + bh.predict(te[RESID_V72], raw_score=True), -2.5, 2.2)) for bh, _ in self.lgb_resid) / len(self.lgb_resid)
        la_r = sum(np.exp(np.clip(bte_a + ba.predict(te[RESID_V72], raw_score=True), -2.5, 2.2)) for _, ba in self.lgb_resid) / len(self.lgb_resid)
        P_r, m_r = dc_probs(lh_r, la_r, rho=rho)

        P_ord = self._pred_ord_logit(te[RAT_V72])

        p_dict = {
            "DC_Smart": P_dc, "LGBM_Compact_wCat": P_c, "LGBM_OppAdj_wCat": P_o,
            "LGBM_Resid_OA_wCat": P_r, "Rating_OrdLogit": P_ord,
        }
        P_raw = blend_probs(p_dict, CORE_MODELS, self.w_ens)
        P_cal = apply_calibration(P_raw, self.cal_th)

        m_dict = {"DC_Smart": m_dc, "LGBM_Compact_wCat": m_c, "LGBM_OppAdj_wCat": m_o, "LGBM_Resid_OA_wCat": m_r}
        mw_raw = np.array([self.w_ens[CORE_MODELS.index(mn)] for mn in MATRIX_MODELS])
        mw = mw_raw / np.maximum(mw_raw.sum(), 1e-9)
        mat_ens = sum(mw[i] * m_dict[MATRIX_MODELS[i]] for i in range(len(MATRIX_MODELS)))
        mat_ens = align_matrix_to_hda(mat_ens, P_cal)

        exp_hg = mw[0] * lh_dc + mw[1] * lh_c + mw[2] * lh_o + mw[3] * lh_r
        exp_ag = mw[0] * la_dc + mw[1] * la_c + mw[2] * la_o + mw[3] * la_r

        out_rows = []
        for i in range(len(te)):
            t3 = top_k_scorelines(mat_ens[i], 3)
            pred_idx = int(np.argmax(P_cal[i]))
            out_rows.append({
                "Date": te.loc[i, "Date_parsed"].strftime("%Y-%m-%d"),
                "Home": te.loc[i, "Home"],
                "Away": te.loc[i, "Away"],
                "H%": round(float(P_cal[i, 0] * 100), 1),
                "D%": round(float(P_cal[i, 1] * 100), 1),
                "A%": round(float(P_cal[i, 2] * 100), 1),
                "Pred": ["H", "D", "A"][pred_idx],
                "Rank": confidence_tier(P_cal[i]),
                "Exp_HG": round(float(exp_hg[i]), 2),
                "Exp_AG": round(float(exp_ag[i]), 2),
                "Score1": f"{t3[0][0]} ({t3[0][1]:.1f}%)",
                "Score2": f"{t3[1][0]} ({t3[1][1]:.1f}%)",
                "Score3": f"{t3[2][0]} ({t3[2][1]:.1f}%)",
                "Signals": self._build_alerts(te.loc[i]),
            })
        df_pred = pd.DataFrame(out_rows)
        if out_path:
            df_pred.to_csv(out_path, index=False, encoding="utf-8-sig")
            print(f"[SAVED] {out_path} ({len(df_pred)} matches)")
        return df_pred


# ---------------------------------------------------------------------
# 10. メイン実行
# ---------------------------------------------------------------------
def main(cfg: dict) -> Optional[YatagarasuAI]:
    t0 = time.time()
    print("=== ヤタガラスAI v7.2 起動 ===")
    df_all = load_jpn(cfg)
    print(f"[OK] JPN.csv loaded: {len(df_all)} matches ({df_all['Date_parsed'].min().date()} ~ {df_all['Date_parsed'].max().date()})")

    ext = ExternalStatsStore(df_all, cfg)

    w_ens = np.array([0.22, 0.28, 0.22, 0.16, 0.12])
    cal_th = np.zeros(3)

    if cfg["RUN_BACKTEST"]:
        df_feat, _, _ = build_features(df_all, ext, mv_mode=cfg["MV_BACKTEST_MODE"])
        wf = run_walk_forward(df_feat, ext, cfg)
        w_ens, cal_th = evaluate_and_report(wf, cfg)

    engine = YatagarasuAI(df_all, ext, cfg, w_ens, cal_th)
    df_pw = engine.export_team_power(cfg["OUT_POWER_CSV"])
    print("\n=== 【最新クラブ総合力 TOP 8 (DC_Net順)】 ===")
    print(df_pw.head(8).to_string(index=False))

    if os.path.exists(cfg["FIXTURES_PATH"]):
        fx = load_csv_safe(cfg["FIXTURES_PATH"])
        df_pred = engine.predict(fx, out_path=cfg["OUT_PRED_CSV"])
        print("\n=== 【次回節 予測結果】 ===")
        print(df_pred.to_string(index=False))
    else:
        print(f"\n[NOTE] {cfg['FIXTURES_PATH']} が見つからないため、次回節予測はスキップしました。")
        print("       Date,Home,Away 列を持つ fixtures.csv を置けば自動で予測CSVを出力します。")

    print(f"\n[DONE] Total time: {time.time() - t0:.1f}s")
    return engine


if __name__ == "__main__":
    # Colab / Jupyter の -f 引数を安全に回避
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--no-backtest", action="store_true")
    parser.add_argument("--no-ablation", action="store_true")
    parser.add_argument("--mv-mode", type=str, default=None, choices=["lag_only", "cur_avg", "none"])
    parser.add_argument("--dc-prior", type=str, default=None, choices=["xg_xga_mvprom", "xg_xga", "mv_all", "none"])
    parser.add_argument("--fixtures", type=str, default=None)
    args, _ = parser.parse_known_args()
    if args.no_backtest:
        CONFIG["RUN_BACKTEST"] = False
    if args.no_ablation:
        CONFIG["RUN_ABLATION"] = False
    if args.mv_mode:
        CONFIG["MV_BACKTEST_MODE"] = args.mv_mode
    if args.dc_prior:
        CONFIG["DC_PRIOR_MODE"] = args.dc_prior
    if args.fixtures:
        CONFIG["FIXTURES_PATH"] = args.fixtures
    main(CONFIG)
    #Adding zero-row validation fallback and market value clipping guards
