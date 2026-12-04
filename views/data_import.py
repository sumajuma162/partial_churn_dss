import pandas as pd
import streamlit as st

from dss import ui
from dss.core import FIELDS, REFERENCE_YEAR, auto_map, build_from_upload, read_upload, template_csv

NOT_IN_FILE = "(not in file)"


def _read(name: str, data: bytes) -> pd.DataFrame:
    class _F:
        def __init__(self):
            self.name = name

        def getvalue(self):
            return data
    return read_upload(_F())


def _build(name: str, raw_key: str, mapping: tuple, ref_year: int, only_tigo: bool, raw: pd.DataFrame):
    """Build once per file and settings, kept in this user's session only."""
    key = (raw_key, mapping, ref_year, only_tigo)
    cache = st.session_state.setdefault("imp_cache", {})
    if key not in cache:
        cache.clear()
        cache[key] = build_from_upload(raw, name, dict(mapping), ref_year, only_tigo)
    return cache[key]


def render():
    d = ui.ds()
    st.title("Data import")
    st.caption("Upload a CSV or Excel file of questionnaire responses. Check how its columns match, review the data quality report, "
               "then the whole system recalculates from your file. Files are held only in your session's memory, never written to disk, and are gone when the session ends.")

    left, right = st.columns([1.3, 1])
    with right:
        with st.container(border=True):
            st.markdown("**File format**")
            st.caption("Column names are matched automatically, ignoring case and spaces. Required: GENDER, a tenure column (REGISTRATION year, "
                       "TENURE in years or TENURE_CLASS_LABEL) and the twelve service items. Optional: a customer ID, the operator (MTANDAO) and the "
                       "seven behaviour items; with these the system also checks predictions against observed status.")
            st.caption("Answers can be SA, A, F or N, D, SD, written in English or Swahili (nakubali, sikubali, sijui), or numbers from "
                       "1 (strongly disagree) to 5 (strongly agree). Unreadable or blank answers are filled with the study's most common answer.")
            ref_year = st.number_input("Reference year for tenure", 2000, 2100, REFERENCE_YEAR, key="imp_ref")
            st.download_button("Download template (CSV)", template_csv(), "retention-dss-template.csv", width="stretch")
        with st.container(border=True):
            st.markdown("**Active data**")
            st.write(d.label + (f", loaded {d.loaded}" if d.loaded else "") + ".")
            if d.source != "study" and st.button("Switch to study data", width="stretch"):
                ui.set_ds(ui.study())
                st.rerun()

    with left:
        up = st.file_uploader("CSV or Excel file", type=["csv", "txt", "xlsx", "xls"], key="imp_file")
        if up is None:
            st.info("Choose a file to start. The data quality of the active data is shown below.")
        else:
            try:
                rk = ("raw", up.file_id)
                if st.session_state.get("imp_raw_key") != rk:
                    st.session_state.imp_raw = _read(up.name, up.getvalue())
                    st.session_state.imp_raw_key = rk
                raw = st.session_state.imp_raw
            except Exception as e:  # noqa: BLE001
                st.error(f"That file could not be read: {e}")
                raw = None
            if raw is not None and len(raw) == 0:
                st.error(f"{up.name} has no data rows under the header.")
            elif raw is not None:
                st.success(f"{up.name}: {len(raw):,} rows, {raw.shape[1]} columns.")
                auto = auto_map(list(raw.columns))
                cols = [NOT_IN_FILE] + list(raw.columns)
                mapping = {}
                st.subheader("Match columns")
                st.caption(f"{sum(v is not None for v in auto.values())} of {len(FIELDS)} fields matched automatically. Change any match that is wrong. "
                           "Fields marked * are required for an accurate score.")
                for group in dict.fromkeys(f[4] for f in FIELDS):
                    with st.expander(group, expanded=group != "Behaviour (optional, for observed status)"):
                        for key, label, _, req, g in FIELDS:
                            if g != group:
                                continue
                            default = auto[key]
                            c1, c2 = st.columns([1.2, 1])
                            pick = c1.selectbox(label + (" *" if req else ""), cols, index=cols.index(default) if default else 0,
                                                key=f"map_{up.file_id}_{key}")
                            mapping[key] = None if pick == NOT_IN_FILE else pick
                            if mapping[key]:
                                ex = raw[mapping[key]].dropna().astype(str).unique()[:4]
                                c2.caption("Examples: " + ", ".join(ex))
                ops = raw[mapping["OP"]].dropna().astype(str).str.strip().str.upper().unique() if mapping.get("OP") else []
                mixed = any("TIGO" in o for o in ops) and any("TIGO" not in o for o in ops)
                only_tigo = st.checkbox(f"Score only Tigo customers ({len(ops)} operators found in the file)", True) if mixed else False

                st.subheader("Check and confirm")
                missing = [lab for k, lab, _, req, _ in FIELDS if req and not mapping.get(k)]
                if not any(mapping.get(k) for k in ("REG", "TENY", "TENC")):
                    missing.append("a tenure column")
                if missing:
                    st.warning("**Missing columns:** " + ", ".join(missing) + ". These values will be filled with the study's most common "
                               "answer for every row, which weakens the scores.")
                else:
                    st.success("All required columns are matched.")
                items_found = sum(bool(mapping.get(k)) for k, *_ in FIELDS[6:18])
                if items_found == 0:
                    st.error("None of the twelve service items were found, so the file cannot be scored. Check the column matching.")
                else:
                    with st.spinner("Checking the data…"):
                        new = _build(up.name, up.file_id, tuple(sorted(mapping.items(), key=lambda kv: kv[0])), int(ref_year), only_tigo, raw)
                    ui.quality_report(new)
                    if len(new.df) == 0:
                        st.error("No rows are left to score.")
                    elif st.button("Use this data for the whole system", type="primary"):
                        ui.set_ds(new)
                        st.switch_page(ui.PAGES["dashboard"])

    st.divider()
    st.subheader("Data quality of the active data")
    ui.quality_report(d)
