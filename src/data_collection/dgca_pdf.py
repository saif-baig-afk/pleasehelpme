"""Extract DGCA Monthly Air Traffic Report PDFs into canonical performance and delay-reason tables.

Original PDFs in `data/raw/dgca_pdfs/` are never modified. Every extracted row retains
`source_file` and `page` provenance; ambiguous duplicates in source charts are flagged and excluded.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from ..utils.config import INTERIM, RAW, get_logger

log = get_logger(__name__)

KNOWN_OTP_AIRPORTS = {"BLR", "DEL", "HYD", "BOM", "MAA", "CCU", "AMD", "COK", "GAU", "LKO"}
AIRLINE_HEADER_PAT = re.compile(
    r"^(Air India Group|Air India \(Domestic\)|Air India \(Dom\)|Air India\*?|AIX Connect|Air India Express|"
    r"Air Asia|Alliance Air|Akasa Air|IndiGo|Indigo|Spicejet|Spice Jet|SpiceJet|Vistara\*?|"
    r"Go Air|Go First|GoFirst|Jet Airways\s*\+\s*JetLite|Jet Airways|Trujet|Tru Jet|Star Air|Fly Big|Fly91|Indiaone Air)$",
    re.I,
)


def _norm_airline(s: str) -> str:
    k = re.sub(r"\*+", "", s).strip()
    kl = k.lower()
    mapping = {
        "indigo": "IndiGo",
        "ai": "Air India",
        "air india": "Air India",
        "air india (domestic)": "Air India",
        "air india (dom)": "Air India",
        "air india group": "Air India Group",
        "air india express": "Air India Express",
        "aix connect": "AIX Connect",
        "air asia": "AirAsia India",
        "alliance air": "Alliance Air",
        "akasa air": "Akasa Air",
        "spicejet": "SpiceJet",
        "spice jet": "SpiceJet",
        "vistara": "Vistara",
        "go air": "Go First",
        "go first": "Go First",
        "gofirst": "Go First",
        "jet airways + jetlite": "Jet Airways",
        "jet airways+jetlite": "Jet Airways",
        "jet airways": "Jet Airways",
        "trujet": "TruJet",
        "tru jet": "TruJet",
        "star air": "Star Air",
        "fly big": "Fly Big",
        "fly91": "Fly91",
        "indiaone air": "IndiaOne Air",
    }
    return mapping.get(kl, k.title())


def _page_y_lines(page, y_tol: float = 6.0, clean_dollar: bool = False) -> list[str]:
    """Group characters into words and visual top-to-bottom lines using pypdfium2 coordinates."""
    tp = page.get_textpage()
    n_chars = tp.count_chars()
    words, cur_chars, cur_boxes = [], [], []
    for idx in range(n_chars):
        ch = tp.get_text_range(idx, 1)
        if clean_dollar and ch in ("$", "(", '"'):
            ch = " "
        if ch in (" ", "\t", "\r", "\n", "\x00") or not ch:
            if cur_chars:
                words.append((-max(b[1] for b in cur_boxes), min(b[0] for b in cur_boxes), "".join(cur_chars)))
                cur_chars, cur_boxes = [], []
        else:
            cur_chars.append(ch)
            cur_boxes.append(tp.get_charbox(idx))
    if cur_chars:
        words.append((-max(b[1] for b in cur_boxes), min(b[0] for b in cur_boxes), "".join(cur_chars)))
    tp.close()
    if not words:
        return []
    words.sort(key=lambda w: (w[0], w[1]))
    lines, cur = [], [words[0]]
    for w in words[1:]:
        if abs(w[0] - cur[0][0]) <= y_tol:
            cur.append(w)
        else:
            cur.sort(key=lambda z: z[1])
            lines.append(" ".join(z[2] for z in cur))
            cur = [w]
    cur.sort(key=lambda z: z[1])
    lines.append(" ".join(z[2] for z in cur))
    return lines


def extract_pdf_tables(pdf_dir: Path = RAW / "dgca_pdfs") -> pd.DataFrame:
    """Extract airport x airline x month OTP, airline cancellations, and monthly delay reasons."""
    import pypdfium2 as pdfium

    pdfs = sorted(Path(pdf_dir).glob("dgca_traffic_*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"No dgca_traffic_YYYY_MM.pdf files found in {pdf_dir}")

    otp_rows, cancel_rows, reason_rows, anomalies = [], [], [], []
    for pdf_path in pdfs:
        m = re.match(r"dgca_traffic_(\d{4})_(\d{2})\.pdf", pdf_path.name)
        if not m:
            continue
        yr, mo = int(m.group(1)), int(m.group(2))
        doc = pdfium.PdfDocument(str(pdf_path))
        n_pages = len(doc)
        clean_dollar = (yr == 2020 and mo == 3)

        overall_cancel = None
        in_airport_otp = False
        cur_airline = None
        month_otp = []
        found_cancel = False
        found_reasons = False

        for pno in range(min(n_pages, 15)):
            pg = doc[pno]
            tp = pg.get_textpage()
            raw_txt = tp.get_text_bounded()
            tp.close()
            if clean_dollar:
                raw_txt = raw_txt.replace("$", " ").replace('"', " ")
            low = raw_txt.lower()

            if not found_cancel and ("details of cancellations" in low or ("cancellations" in low and "cancellation rate" in low)):
                found_cancel = True
                mo_ov = re.search(r"has been\s+([\d.]+)\s*%", raw_txt, re.I)
                if mo_ov:
                    overall_cancel = float(mo_ov.group(1))
                lines = _page_y_lines(pg, y_tol=5.0, clean_dollar=clean_dollar)
                in_c = False
                for ln in lines:
                    if "details of cancellations" in ln.lower():
                        in_c = True
                        continue
                    if in_c:
                        if "cancellation rate" in ln.lower() or "various reasons" in ln.lower() or ln.startswith("0.00"):
                            break
                        mc = re.match(r"^([A-Za-z][A-Za-z0-9\s&+().*-]+?)\s+([\d.]+)$", ln.strip())
                        if mc:
                            al_raw, val = mc.group(1).strip(), float(mc.group(2))
                            if 0 <= val <= 100:
                                cancel_rows.append({
                                    "year": yr, "month": mo, "airline": _norm_airline(al_raw),
                                    "airline_raw": al_raw, "cancellation_rate_pct": val,
                                    "cancel_page": pno + 1, "cancel_file": pdf_path.name,
                                })

            if ("airport-wise on-time performance" in low or "airport wise on-time performance" in low
                    or "airportawise onatime performance" in low):
                in_airport_otp = True

            if in_airport_otp:
                lines = _page_y_lines(pg, y_tol=6.0, clean_dollar=clean_dollar)
                for ln in lines:
                    ll = ln.lower()
                    if "reasons for delay" in ll:
                        in_airport_otp = False
                        break
                    clean_ln = re.sub(r"\s+", " ", ln).strip()
                    if AIRLINE_HEADER_PAT.match(clean_ln):
                        cur_airline = clean_ln
                        continue
                    pairs = re.findall(r"\b(" + "|".join(KNOWN_OTP_AIRPORTS) + r")\b\s+([\d]{1,3}\.[\d]+)", clean_ln)
                    for ap, val in pairs:
                        v = float(val)
                        if cur_airline and 0 <= v <= 100:
                            month_otp.append({
                                "year": yr, "month": mo, "airport_iata": ap,
                                "airline": _norm_airline(cur_airline), "airline_raw": cur_airline,
                                "otp_pct": v, "source_file": pdf_path.name, "page": pno + 1,
                                "source_note": f"{pdf_path.name} p.{pno + 1}",
                            })

            if not found_reasons and "reasons for delay" in low:
                found_reasons = True
                rec = {"year": yr, "month": mo, "overall_cancellation_rate_pct": overall_cancel,
                       "source_file": pdf_path.name, "page": pno + 1}
                pats = {
                    "pax_pct": r"\bPax\s*([\d.]+)\s*%", "ramp_pct": r"\bRamp\s*([\d.]+)\s*%",
                    "tech_pct": r"\bTech\s*([\d.]+)\s*%", "ops_pct": r"\bOps\s*([\d.]+)\s*%",
                    "reactionary_pct": r"\bReactionary\s*([\d.]+)\s*%", "airport_pct": r"\bAirport\s*([\d.]+)\s*%",
                    "weather_pct": r"\bWx\s*([\d.]+)\s*%", "atc_pct": r"\bATC\s*([\d.]+)\s*%",
                    "misc_pct": r"\bMisc\s*([\d.]+)\s*%",
                }
                found = 0
                for k, pat in pats.items():
                    mm = re.search(pat, raw_txt, re.I)
                    if mm:
                        rec[k] = float(mm.group(1))
                        found += 1
                if found >= 5:
                    reason_rows.append(rec)
                else:
                    anomalies.append({"file": pdf_path.name, "issue": f"only {found} delay reasons parsed on p.{pno + 1}"})

        doc.close()
        if not month_otp:
            anomalies.append({"file": pdf_path.name, "issue": "0 OTP rows extracted"})
        else:
            mdf = pd.DataFrame(month_otp)
            dup_mask = mdf.duplicated(subset=["year", "month", "airport_iata", "airline"], keep=False)
            if dup_mask.any():
                for _, dr in mdf[dup_mask].iterrows():
                    anomalies.append({
                        "file": pdf_path.name,
                        "issue": f"ambiguous duplicate label in source PDF: ({dr['airline']}, {dr['airport_iata']})={dr['otp_pct']} p.{dr['page']}",
                    })
                mdf = mdf[~dup_mask]
            otp_rows.extend(mdf.to_dict("records"))

    df_otp = pd.DataFrame(otp_rows)
    df_can = pd.DataFrame(cancel_rows).drop_duplicates(subset=["year", "month", "airline"])
    df_rsn = pd.DataFrame(reason_rows)
    df_out = df_otp.merge(df_can[["year", "month", "airline", "cancellation_rate_pct"]], on=["year", "month", "airline"], how="left")

    (RAW / "dgca_extracted").mkdir(parents=True, exist_ok=True)
    (RAW / "manual").mkdir(parents=True, exist_ok=True)
    INTERIM.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(RAW / "dgca_extracted" / "dgca_monthly_otp.csv", index=False)
    df_rsn.to_csv(RAW / "manual" / "monthly_delay_reasons_dgca.csv", index=False)
    pd.DataFrame(anomalies).to_csv(INTERIM / "dgca_pdf_anomalies.csv", index=False)
    log.info("extracted %d OTP rows (%d anomalies) -> data/raw/dgca_extracted/dgca_monthly_otp.csv", len(df_out), len(anomalies))
    return df_out
