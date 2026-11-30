"""
Step 2: 尋找合法 OA PDF URL（Semantic Scholar Batch + Unpaywall）
- 支援相關性預篩（跳過 Step 3 會濾除的無關論文）
- 先以極快的 Semantic Scholar Batch API（200 DOI/次）補齊 OA PDF
- 預設跳過 OpenAlex / S2 已有 PDF URL 的論文，大幅減少冗餘 Unpaywall 查詢
- 支援連線池複用與中途原子存檔（Checkpoint），中斷後可透過 --append 無痛續跑
"""

import json
import os
import re
import time

import pandas as pd
import requests
from tqdm import tqdm

import config
from record_keys import (
    as_bool_flag,
    clean_str,
    is_title_abstract_relevant,
    make_record_key,
    normalize_doi_key,
    normalize_pmcid,
    parse_url_list,
    save_csv_atomic,
)

UNPAYWALL_BASE = "https://api.unpaywall.org/v2"
_SESSION = requests.Session()
_UNPAYWALL_COLS = (
    "unpaywall_pdf_url",
    "unpaywall_alt_pdf_urls",
    "unpaywall_landing_url",
    "license",
    "is_oa_unpaywall",
)
_PMCID_RE = re.compile(r"\b(PMC\d+)\b", re.IGNORECASE)
_VERSION_RANK = {
    "publishedVersion": 0,
    "acceptedVersion": 1,
    "submittedVersion": 2,
}


def _has_http_url(val) -> bool:
    return pd.notna(val) and str(val).strip().startswith("http")


def _extract_pmcid_from_location(loc: dict) -> str | None:
    """從 Unpaywall location 的 URL 或 pmh_id 中擷取合法 PMCID。"""
    for field in ("url_for_pdf", "url_for_landing_page", "pmh_id", "endpoint_id"):
        val = loc.get(field)
        if not val:
            continue
        m = _PMCID_RE.search(str(val))
        if m:
            norm = normalize_pmcid(m.group(1))
            if norm:
                return norm
    return None


def extract_unpaywall_locations(data: dict) -> dict:
    """
    從 Unpaywall 回應解析 best_oa_location 與全部 oa_locations：
    - 依 host_type == 'repository' 優先於 publisher、version 優先順序排序
    - 收集全部去重後的備援 PDF URL（unpaywall_alt_pdf_urls JSON 字串）
    - 擷取可用的 Europe PMC / PMC PMCID（unpaywall_pmcid）
    """
    if not isinstance(data, dict):
        return {
            "unpaywall_pdf_url": None,
            "unpaywall_alt_pdf_urls": None,
            "unpaywall_landing_url": None,
            "license": None,
            "is_oa_unpaywall": None,
            "unpaywall_pmcid": None,
        }

    best_oa = data.get("best_oa_location") or {}
    best_pdf = clean_str(best_oa.get("url_for_pdf"))
    best_pdf = best_pdf if best_pdf.startswith("http") else None

    raw_locs: list[dict] = []
    for loc in (data.get("oa_locations") or []):
        if isinstance(loc, dict):
            raw_locs.append(loc)
    if isinstance(best_oa, dict) and best_oa:
        raw_locs.append(best_oa)

    def _loc_sort_key(loc: dict) -> tuple[int, int]:
        host_type = str(loc.get("host_type") or "").lower()
        is_not_repo = 0 if host_type == "repository" else 1
        ver = str(loc.get("version") or "")
        ver_rank = _VERSION_RANK.get(ver, 3)
        return (is_not_repo, ver_rank)

    sorted_locs = sorted(raw_locs, key=_loc_sort_key)

    alt_urls: list[str] = []
    found_pmcid: str | None = None
    for loc in sorted_locs:
        pdf_u = clean_str(loc.get("url_for_pdf"))
        if pdf_u.startswith("http") and pdf_u not in alt_urls:
            alt_urls.append(pdf_u)
        if not found_pmcid:
            found_pmcid = _extract_pmcid_from_location(loc)

    if best_pdf and best_pdf not in alt_urls:
        alt_urls.append(best_pdf)

    primary_pdf = best_pdf or (alt_urls[0] if alt_urls else None)
    return {
        "unpaywall_pdf_url": primary_pdf,
        "unpaywall_alt_pdf_urls": json.dumps(alt_urls, ensure_ascii=False) if alt_urls else None,
        "unpaywall_landing_url": best_oa.get("url_for_landing_page"),
        "license": best_oa.get("license"),
        "is_oa_unpaywall": data.get("is_oa"),
        "unpaywall_pmcid": found_pmcid,
    }


def find_pdf_url(
    doi: str,
    *,
    mailto: str | None = None,
    timeout: int | None = None,
    ctx: config.MetalRunContext | None = None,
) -> dict:
    settings = ctx.settings if ctx is not None else (
        config.load_settings() if (mailto is None or timeout is None) else None
    )
    effective_mailto = mailto if mailto is not None else settings.mailto
    effective_timeout = timeout if timeout is not None else settings.request_timeout

    doi_clean = str(doi).replace("https://doi.org/", "").replace("http://doi.org/", "").strip()
    url = f"{UNPAYWALL_BASE}/{doi_clean}"
    params = {"email": effective_mailto}

    try:
        resp = _SESSION.get(url, params=params, timeout=effective_timeout)
        if resp.status_code == 404:
            return {
                "unpaywall_pdf_url": None,
                "unpaywall_alt_pdf_urls": None,
                "license": None,
                "unpaywall_pmcid": None,
            }
        if resp.status_code == 429:
            time.sleep(30)
            resp = _SESSION.get(url, params=params, timeout=effective_timeout)
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        return {"unpaywall_pdf_url": None, "license": None, "error": str(e)}

    return extract_unpaywall_locations(data)


def _bootstrap_state_from_prev_step2(
    prev_df: pd.DataFrame,
    state_path: str | None = None,
    pdf_dir: str | None = None,
    text_dir: str | None = None,
    *,
    ctx: config.MetalRunContext | None = None,
) -> None:
    """
    在 --append 覆寫舊 Step 2 CSV 之前，若尚未建立下載狀態表，
    先以「舊 Step 2 CSV」執行離線初始化，避免本次新增論文在 Step 3 被誤標為 failed_legacy。
    """
    resolved_ctx = ctx
    if resolved_ctx is None and (state_path is None or pdf_dir is None or text_dir is None):
        resolved_ctx = config.default_metal_context()

    resolved_state = state_path or resolved_ctx.download_state_path
    resolved_pdf = pdf_dir or resolved_ctx.pdf_dir
    resolved_text = text_dir or resolved_ctx.text_dir

    if os.path.exists(resolved_state):
        return
    from step3_download_pdfs import load_or_bootstrap_download_state

    load_or_bootstrap_download_state(resolved_state, prev_df, resolved_pdf, resolved_text)


def _pick_best_pdf(row):
    for col in ("unpaywall_pdf_url", "s2_pdf_url", "best_pdf_url", "primary_pdf_url"):
        val = row.get(col)
        if _has_http_url(val):
            return val
    return None


def _compute_relevance_mask(
    df: pd.DataFrame,
    *,
    ctx: config.MetalRunContext | None = None,
) -> pd.Series:
    resolved_ctx = ctx or config.default_metal_context()
    if not resolved_ctx.settings.require_target_in_title_abstract or df.empty:
        return pd.Series(True, index=df.index)
    pat = resolved_ctx.target_regex
    titles = df.get("title", pd.Series("", index=df.index))
    abstracts = df.get("abstract", pd.Series("", index=df.index))
    return pd.Series(
        [is_title_abstract_relevant(t, a, pat, require_both_present=False) for t, a in zip(titles, abstracts)],
        index=df.index,
    )


def run_find_pdfs(
    append: bool = False,
    *,
    rescue_failed: bool = False,
    ctx: config.MetalRunContext | None = None,
):
    ctx = ctx or config.default_metal_context()
    ctx.ensure_dirs()
    settings = ctx.settings

    df = pd.read_csv(ctx.step1_output)
    print(f"Loaded {len(df)} papers from {ctx.step1_output}")

    prev_unpaywall: dict[str, dict] = {}
    prev_s2_pdf: dict[str, str] = {}
    prev_pmcid: dict[str, str] = {}
    prev_seen_dois: set[str] = set()
    if append and os.path.exists(ctx.step2_output):
        try:
            prev_df = pd.read_csv(ctx.step2_output)
            # 先以舊 Step 2 清單鎖定既有下載狀態，避免覆寫後 Step 3 把本次新增論文誤標為 failed_legacy
            _bootstrap_state_from_prev_step2(prev_df, ctx=ctx)
            has_checked_col = "step2_checked" in prev_df.columns
            for _, prow in prev_df.iterrows():
                dk = normalize_doi_key(prow.get("doi"))
                if not dk:
                    continue
                if _has_http_url(prow.get("s2_pdf_url")):
                    prev_s2_pdf[dk] = str(prow.get("s2_pdf_url"))
                old_pmcid = normalize_pmcid(prow.get("pmcid"))
                if old_pmcid:
                    prev_pmcid[dk] = old_pmcid
                all_checked = (
                    as_bool_flag(prow.get("unpaywall_all_checked"))
                    if "unpaywall_all_checked" in prow
                    else False
                )
                has_unp_info = (
                    all_checked
                    or ("is_oa_unpaywall" in prow and pd.notna(prow.get("is_oa_unpaywall")))
                    or pd.notna(prow.get("unpaywall_pdf_url"))
                    or pd.notna(prow.get("unpaywall_alt_pdf_urls"))
                )
                if has_unp_info:
                    prev_unpaywall[dk] = {
                        "unpaywall_pdf_url": prow.get("unpaywall_pdf_url") if pd.notna(prow.get("unpaywall_pdf_url")) else None,
                        "unpaywall_alt_pdf_urls": prow.get("unpaywall_alt_pdf_urls") if pd.notna(prow.get("unpaywall_alt_pdf_urls")) else None,
                        "unpaywall_landing_url": prow.get("unpaywall_landing_url") if pd.notna(prow.get("unpaywall_landing_url")) else None,
                        "license": prow.get("license") if pd.notna(prow.get("license")) else None,
                        "is_oa_unpaywall": prow.get("is_oa_unpaywall") if pd.notna(prow.get("is_oa_unpaywall")) else None,
                        "unpaywall_all_checked": all_checked,
                    }
                # 僅將「確實已處理完畢」的 DOI 加入 prev_seen_dois；舊版 CSV 無此欄時相容視為全部已查
                if (not has_checked_col) or as_bool_flag(prow.get("step2_checked")):
                    prev_seen_dois.add(dk)
            if prev_seen_dois:
                print(
                    f"[Step 2 Append] 從既有 Step 2 檔案載入 {len(prev_seen_dois)} 筆已查過的 DOI，"
                    "僅對新論文查詢 Semantic Scholar / Unpaywall"
                )
        except Exception as e:
            print(f"  ⚠️ 無法讀取既有 Step 2 檔案快取 ({e})，將重新查詢全部 DOI。")

    # 避免若 STEP1_OUTPUT 意外帶有舊 Step 2 欄位造成重複欄名
    for col in (*_UNPAYWALL_COLS, "s2_pdf_url", "final_pdf_url", "step2_checked", "unpaywall_all_checked"):
        if col in df.columns:
            df = df.drop(columns=[col], errors="ignore")

    df = df.reset_index(drop=True)
    for col in _UNPAYWALL_COLS:
        df[col] = pd.Series(None, index=df.index, dtype="object")
    df["step2_checked"] = False
    df["unpaywall_all_checked"] = False
    if "pmcid" in df.columns and df["pmcid"].dtype != "object":
        df["pmcid"] = df["pmcid"].astype("object")

    # 預先還原舊 Unpaywall、PMCID 與 S2 快取
    if prev_unpaywall or prev_pmcid:
        if "pmcid" not in df.columns:
            df["pmcid"] = pd.Series(None, index=df.index, dtype="object")
        elif df["pmcid"].dtype != "object":
            df["pmcid"] = df["pmcid"].astype("object")
        for idx, doi_val in df["doi"].items():
            dk = normalize_doi_key(doi_val)
            if dk in prev_unpaywall:
                info = prev_unpaywall[dk]
                for col in (*_UNPAYWALL_COLS, "unpaywall_all_checked"):
                    df.at[idx, col] = info.get(col)
            if dk in prev_pmcid and not normalize_pmcid(df.at[idx, "pmcid"]):
                df.at[idx, "pmcid"] = prev_pmcid[dk]

    df["s2_pdf_url"] = (
        df["doi"].apply(lambda d: prev_s2_pdf.get(normalize_doi_key(d)))
        if prev_s2_pdf
        else None
    )

    relevant_mask = _compute_relevance_mask(df, ctx=ctx)
    skipped_irrel = int((~relevant_mask).sum())
    if skipped_irrel:
        print(
            f"[Step 2] 相關性預篩：保留 {int(relevant_mask.sum())} / {len(df)} 篇進入外部查詢"
            f"（略過 {skipped_irrel} 篇標題與摘要未提目標金屬者）"
        )

    # 1. 優先執行極快的 Semantic Scholar Batch API（200 DOI/次），先補齊無 PDF URL 者
    if settings.enable_semantic_scholar and not df.empty:
        def _needs_s2_lookup(idx_row) -> bool:
            idx, row = idx_row
            if not bool(relevant_mask.loc[idx]):
                return False
            if bool(normalize_pmcid(row.get("pmcid"))):
                return False
            dk = normalize_doi_key(row.get("doi"))
            if not dk or dk in prev_seen_dois:
                return False
            for col in ("unpaywall_pdf_url", "s2_pdf_url", "best_pdf_url", "primary_pdf_url"):
                if _has_http_url(row.get(col)):
                    return False
            return True

        missing_mask = pd.Series(
            [_needs_s2_lookup((i, r)) for i, r in df.iterrows()],
            index=df.index,
        )
        missing_dois = df.loc[missing_mask, "doi"].dropna().astype(str).tolist()
        if missing_dois:
            from semantic_scholar_fetcher import batch_lookup_pdf_urls

            s2_map = batch_lookup_pdf_urls(missing_dois, ctx=ctx)
            if s2_map:
                def _lookup_s2_pdf(doi_val):
                    dk = normalize_doi_key(doi_val)
                    if not dk:
                        return None
                    info = s2_map.get(dk)
                    return info["s2_pdf_url"] if info else None

                df.loc[missing_mask, "s2_pdf_url"] = df.loc[missing_mask, "doi"].apply(_lookup_s2_pdf)

    # 2. Unpaywall 查詢：跳過已有 PMCID、無關論文、舊已查 DOI，以及（預設）已有 PDF URL 者
    skipped_pmcid = 0
    skipped_has_pdf = 0
    queried_new = 0
    unpaywall_indices: list[int] = []

    for idx, row in df.iterrows():
        doi = row.get("doi")
        if pd.isna(doi):
            df.at[idx, "step2_checked"] = True
            continue
        dk = normalize_doi_key(doi)
        if not dk or dk in prev_unpaywall or dk in prev_seen_dois:
            df.at[idx, "step2_checked"] = True
            continue
        if not bool(relevant_mask.loc[idx]):
            df.at[idx, "step2_checked"] = True
            continue
        if bool(normalize_pmcid(row.get("pmcid"))):
            skipped_pmcid += 1
            df.at[idx, "step2_checked"] = True
            continue
        if settings.step2_skip_unpaywall_if_has_pdf and any(
            _has_http_url(row.get(c)) for c in ("s2_pdf_url", "best_pdf_url", "primary_pdf_url")
        ):
            skipped_has_pdf += 1
            df.at[idx, "step2_checked"] = True
            continue
        unpaywall_indices.append(idx)

    if skipped_pmcid or skipped_has_pdf:
        print(
            f"[Step 2] Unpaywall 智慧跳過 — 已有 PDF URL: {skipped_has_pdf} 篇 | "
            f"已有 Europe PMC PMCID: {skipped_pmcid} 篇 | 實際待查: {len(unpaywall_indices)} 篇"
        )

    checkpoint_every = max(0, int(settings.step2_checkpoint_every))
    try:
        for idx in tqdm(unpaywall_indices, total=len(unpaywall_indices), desc="Unpaywall lookup"):
            doi = df.at[idx, "doi"]
            info = find_pdf_url(
                doi,
                mailto=settings.mailto,
                timeout=settings.request_timeout,
                ctx=ctx,
            )
            for col in _UNPAYWALL_COLS:
                if col in info:
                    df.at[idx, col] = info.get(col)
            if "error" not in info:
                if not normalize_pmcid(df.at[idx, "pmcid"] if "pmcid" in df.columns else None):
                    found_pmcid = info.get("unpaywall_pmcid")
                    if found_pmcid:
                        if "pmcid" not in df.columns:
                            df["pmcid"] = pd.Series(None, index=df.index, dtype="object")
                        df.at[idx, "pmcid"] = found_pmcid
                df.at[idx, "unpaywall_all_checked"] = True
            df.at[idx, "step2_checked"] = True
            queried_new += 1

            if checkpoint_every > 0 and queried_new % checkpoint_every == 0:
                df["final_pdf_url"] = df.apply(_pick_best_pdf, axis=1)
                save_csv_atomic(df, ctx.step2_output)

            if settings.step2_unpaywall_delay > 0:
                time.sleep(settings.step2_unpaywall_delay)
    finally:
        df["final_pdf_url"] = df.apply(_pick_best_pdf, axis=1)
        save_csv_atomic(df, ctx.step2_output)

    n_pdf = int(df["final_pdf_url"].notna().sum())
    n_pmcid = (
        int(df["pmcid"].apply(lambda v: bool(normalize_pmcid(v))).sum())
        if "pmcid" in df.columns
        else 0
    )
    print(
        f"Papers with PDF URL: {n_pdf} / {len(df)} | With Europe PMC PMCID: {n_pmcid} "
        f"| Unpaywall queried: {queried_new}"
    )
    print(f"✅ Saved to {ctx.step2_output}")
    if rescue_failed:
        rescued_df = rescue_failed_pdfs_via_unpaywall(ctx=ctx)
        if rescued_df is not None:
            df = rescued_df
    return df


def rescue_failed_pdfs_via_unpaywall(
    *,
    ctx: config.MetalRunContext | None = None,
) -> pd.DataFrame | None:
    """
    針對 Step 3 下載狀態檔中標記為失敗（failed / failed_legacy）的論文，
    忽略 settings.step2_skip_unpaywall_if_has_pdf，重新查詢 Unpaywall 全 oa_locations
    以取得機構典藏庫（repository）備援 PDF URL 與缺漏 PMCID。
    """
    from step3_download_pdfs import PDF_URL_COLUMNS, load_failed_download_keys

    ctx = ctx or config.default_metal_context()
    settings = ctx.settings

    if not os.path.exists(ctx.step2_output):
        print(f"⚠️  [Step 2 Rescue] 找不到 Step 2 輸出檔：{ctx.step2_output}")
        return None
    failed_keys = load_failed_download_keys(ctx.download_state_path)
    if failed_keys is None:
        print(f"⚠️  [Step 2 Rescue] 找不到或無法讀取下載狀態檔：{ctx.download_state_path}，略過失敗補救。")
        return None
    if not failed_keys:
        print("✨ [Step 2 Rescue] 沒有需要補查的失敗論文。")
        return None

    df = pd.read_csv(ctx.step2_output, low_memory=False)
    for col in (*_UNPAYWALL_COLS, "unpaywall_all_checked", "pmcid"):
        if col not in df.columns:
            df[col] = False if col == "unpaywall_all_checked" else pd.Series(None, index=df.index, dtype="object")
        elif col != "unpaywall_all_checked" and df[col].dtype != "object":
            df[col] = df[col].astype("object")

    relevant_mask = _compute_relevance_mask(df, ctx=ctx)
    target_indices: list[int] = []
    skipped_checked = 0

    for idx, row in df.iterrows():
        if not bool(relevant_mask.loc[idx]):
            continue
        doi = row.get("doi")
        dk = normalize_doi_key(doi)
        rec_key = make_record_key(doi)
        if not dk or (rec_key not in failed_keys and dk not in failed_keys):
            continue
        if as_bool_flag(row.get("unpaywall_all_checked")):
            skipped_checked += 1
            continue
        target_indices.append(idx)

    print(
        f"[Step 2 Rescue] 失敗狀態論文: {len(failed_keys)} 篇 | "
        f"已查過全 oa_locations 略過: {skipped_checked} 篇 | 本次待補查: {len(target_indices)} 篇"
    )
    if not target_indices:
        return df

    checkpoint_every = max(0, int(settings.step2_checkpoint_every))
    queried = 0
    found_new_alt = 0
    found_new_pmcid = 0

    try:
        for idx in tqdm(target_indices, total=len(target_indices), desc="Unpaywall rescue"):
            doi = df.at[idx, "doi"]
            existing_urls = set(parse_url_list(df.at[idx, "unpaywall_alt_pdf_urls"]))
            for c in PDF_URL_COLUMNS:
                if c in df.columns and _has_http_url(df.at[idx, c]):
                    existing_urls.add(str(df.at[idx, c]).strip())

            info = find_pdf_url(
                doi,
                mailto=settings.mailto,
                timeout=settings.request_timeout,
                ctx=ctx,
            )
            if "error" not in info:
                for col in _UNPAYWALL_COLS:
                    if col in info and info.get(col) is not None:
                        df.at[idx, col] = info.get(col)
                new_alts = parse_url_list(info.get("unpaywall_alt_pdf_urls"))
                if any(u not in existing_urls for u in new_alts):
                    found_new_alt += 1

                cur_pmcid = normalize_pmcid(df.at[idx, "pmcid"])
                new_pmcid = info.get("unpaywall_pmcid")
                if (not cur_pmcid) and new_pmcid:
                    df.at[idx, "pmcid"] = new_pmcid
                    found_new_pmcid += 1

                df.at[idx, "unpaywall_all_checked"] = True
                df.at[idx, "step2_checked"] = True

            queried += 1
            if checkpoint_every > 0 and queried % checkpoint_every == 0:
                df["final_pdf_url"] = df.apply(_pick_best_pdf, axis=1)
                save_csv_atomic(df, ctx.step2_output)

            if settings.step2_unpaywall_delay > 0:
                time.sleep(settings.step2_unpaywall_delay)
    finally:
        df["final_pdf_url"] = df.apply(_pick_best_pdf, axis=1)
        save_csv_atomic(df, ctx.step2_output)

    print(
        f"✅ [Step 2 Rescue] 補查完成：查詢 {queried} 篇 | "
        f"新增備援 PDF: {found_new_alt} 篇 | 回補 PMCID: {found_new_pmcid} 篇"
    )
    return df


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Step 2: 尋找合法 OA PDF URL")
    parser.add_argument(
        "--rescue-failed",
        action="store_true",
        help="針對下載失敗的 DOI 補查 Unpaywall 全 oa_locations 備援連結與 PMCID",
    )
    cli_args = parser.parse_args()
    _cli_ctx = config.default_metal_context()
    _cli_ctx.print_summary()
    append_mode = os.environ.get("TAFEL_APPEND") == "1"
    if cli_args.rescue_failed and os.path.exists(_cli_ctx.step2_output) and not append_mode:
        rescue_failed_pdfs_via_unpaywall(ctx=_cli_ctx)
    else:
        run_find_pdfs(
            append=append_mode,
            rescue_failed=cli_args.rescue_failed,
            ctx=_cli_ctx,
        )
