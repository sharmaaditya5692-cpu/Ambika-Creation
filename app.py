import asyncio
import io
import json
import logging
import os
import threading
import time
import uuid
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Set

import gspread
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from google import genai
from google.genai import types
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field

# =========================================================
# 1. CONFIGURATION & LOGGING
# =========================================================
load_dotenv()

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger("meurix.dahao_sync")


class Settings:
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "").strip()
    GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
    GOOGLE_SHEET_ID: str = os.getenv("GOOGLE_SHEET_ID", "").strip()
    GOOGLE_CREDS_FILE: str = os.getenv("GOOGLE_CREDS_FILE", "credentials.json").strip()
    MAX_IMAGE_MB: int = int(os.getenv("MAX_IMAGE_MB", "10"))
    ALLOWED_ORIGINS: List[str] = [
        o.strip() for o in os.getenv("ALLOWED_ORIGINS", "*").split(",") if o.strip()
    ]
    JSON_BACKUP_DIR: Path = Path(os.getenv("JSON_BACKUP_DIR", "data/json_monthly"))

    @classmethod
    def validate(cls) -> None:
        if not cls.GEMINI_API_KEY:
            raise RuntimeError("Missing required environment variable: GEMINI_API_KEY")
        if not cls.GOOGLE_SHEET_ID:
            raise RuntimeError("Missing required environment variable: GOOGLE_SHEET_ID")
        if not Path(cls.GOOGLE_CREDS_FILE).is_file():
            raise RuntimeError(f"Google service account file not found: {cls.GOOGLE_CREDS_FILE}")
        cls.JSON_BACKUP_DIR.mkdir(parents=True, exist_ok=True)


Settings.validate()

# Initialize Gemini Client
genai_client = genai.Client(
    api_key=Settings.GEMINI_API_KEY,
    http_options=types.HttpOptions(api_version="v1beta"),
)

# Exact 7 columns for Manager's Google Sheet
SHEET_HEADERS = [
    "operator_name",
    "Data",
    "Machine_no",
    "overall_works",
    "overall_tb",
    "stitch_num",
    "total_stitch",
]

ALLOWED_MIME_TYPES = {"image/jpeg", "image/png", "image/webp"}
MAX_IMAGE_BYTES = Settings.MAX_IMAGE_MB * 1024 * 1024


# =========================================================
# 2. PYDANTIC SCHEMAS (All 4 DAHAO Screens)
# =========================================================
class ScreenType(str, Enum):
    BECS_528A_RUNNING = "BECS_528A_RUNNING"
    GREEN_LCD_EMBROIDERY = "GREEN_LCD_EMBROIDERY"
    GREEN_LCD_DESIGN = "GREEN_LCD_DESIGN"
    VIEW_STATISTICS_INFO = "VIEW_STATISTICS_INFO"


class Becs528ARunningScreen(BaseModel):
    controller_model: str = Field(description="Top header e.g. BECS-528A")
    screen_datetime: str = Field(description="Top right date time e.g. 2026-7-11 12:5")
    rpm: int = Field(description="Large yellow hollow digital number near RPM e.g. 620")
    design_name: str = Field(description="Exact design name preserving _ and ~ e.g. 1579_A~1")
    total_sti: int
    repeat_x: int
    repeat_y: int
    scale_x: int
    scale_y: int
    x_plus: float
    y_plus: float
    x_minus: float
    y_minus: float
    ex: float
    ey: float
    current_sti: int
    current_x: float
    current_y: float
    works: int
    all_works: int
    overall: int
    elapsed_time: str = Field(description="Bottom left timer e.g. 0:24")
    progress_percent: int = Field(description="Bottom bar percentage e.g. 63")
    bottom_code: int = Field(description="Bottom button number e.g. 162")


class GreenEmbroiderySummary(BaseModel):
    total_time: str
    emb_time: str
    stop_time: str
    tb_num: int
    tb_time: str
    total_works: int
    power_num: int


class GreenDesignRow(BaseModel):
    number: int
    count: int
    stitches: int
    time: str
    works: int


class GreenDesignScreen(BaseModel):
    active_rows: List[GreenDesignRow] = Field(
        description="Only rows where NUMBER > 0 or STITCHES > 0"
    )


class StatisticsTableRow(BaseModel):
    row_no: int
    design_no: int
    design_id: int
    name: str
    stitch_num: int
    works: int
    total_time: str
    minimum_time: str
    maximum_time: str


class ViewStatisticsInfoScreen(BaseModel):
    power_on_counter: int
    start_time: str
    stop_time: str
    emb_time: str
    overall_works: int
    overall_tb: int
    mean_time_of_tb: str
    estimate_finish_time: str
    populated_rows: List[StatisticsTableRow]


class DahaoExtractionResult(BaseModel):
    screen_type: ScreenType
    becs_528a_data: Optional[Becs528ARunningScreen] = None
    green_embroidery_data: Optional[GreenEmbroiderySummary] = None
    green_design_data: Optional[GreenDesignScreen] = None
    statistics_info_data: Optional[ViewStatisticsInfoScreen] = None


# =========================================================
# 3. OCR SYSTEM PROMPT & MATH CHECKSUM VERIFICATION
# =========================================================
DAHAO_SYSTEM_PROMPT = """
You are a high-precision OCR extractor for DAHAO industrial embroidery machine screens.
Rules for 100% accuracy:
1. SLASHED ZERO (Ø): On green LCD screens, '0' has a diagonal slash inside it. Never confuse '0' with '8', 'B', or 'Q'.
2. DESIGN NAMES: Preserve exact '_', '~', and '-' characters (e.g., '1579_A~1', '1590_A~1', '1590-POC').
3. HOLLOW 7-SEGMENT RPM: On BECS-528A screens, read the large yellow hollow digital numbers near RPM (e.g., '0620' -> 620).
4. PLASTIC GLARE: Ignore white plastic reflections over letters and read exact values using row alignment.
5. Populate ONLY the sub-object matching `screen_type`.
""".strip()


def time_to_seconds(t_str: str) -> int:
    parts = [int(p.strip()) for p in t_str.split(":") if p.strip().isdigit()]
    if len(parts) == 3:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    return 0


def verify_math_checksums(result: DahaoExtractionResult) -> List[str]:
    errors: List[str] = []

    if result.screen_type == ScreenType.GREEN_LCD_EMBROIDERY and result.green_embroidery_data:
        d = result.green_embroidery_data
        if (time_to_seconds(d.emb_time) + time_to_seconds(d.stop_time)) != time_to_seconds(d.total_time):
            errors.append(f"Time mismatch: {d.emb_time} + {d.stop_time} != {d.total_time}")

    elif result.screen_type == ScreenType.VIEW_STATISTICS_INFO and result.statistics_info_data:
        d = result.statistics_info_data
        row_works_sum = sum(r.works for r in d.populated_rows)
        if row_works_sum != d.overall_works:
            errors.append(f"Works mismatch: row sum ({row_works_sum}) != overall_works ({d.overall_works})")
        for r in d.populated_rows:
            if r.works == 1 and not (r.total_time == r.minimum_time == r.maximum_time):
                errors.append(f"Row {r.row_no} has works=1 but min/max/total times differ.")

    elif result.screen_type == ScreenType.BECS_528A_RUNNING and result.becs_528a_data:
        d = result.becs_528a_data
        if d.total_sti > 0:
            calc_pct = int((d.current_sti / d.total_sti) * 100)
            if abs(calc_pct - d.progress_percent) > 1:
                errors.append(
                    f"Progress mismatch: {d.current_sti}/{d.total_sti} ({calc_pct}%) != {d.progress_percent}%"
                )

    return errors


# =========================================================
# 4. DATA MAPPING & RESILIENT GOOGLE SHEETS SYNC SERVICE
# =========================================================
def map_to_sheet_row(
    parsed: DahaoExtractionResult,
    operator_name: str,
    data_date: str,
    machine_no: str,
) -> Dict[str, object]:
    """Maps any of the 4 DAHAO screens into the exact 7 Google Sheet columns."""
    overall_works: object = ""
    overall_tb: object = ""
    stitch_num: object = ""
    total_stitch: object = ""

    if parsed.screen_type == ScreenType.VIEW_STATISTICS_INFO and parsed.statistics_info_data:
        d = parsed.statistics_info_data
        overall_works = d.overall_works
        overall_tb = d.overall_tb
        if d.populated_rows:
            stitch_num = ", ".join(str(r.stitch_num) for r in d.populated_rows)
            total_stitch = sum(r.stitch_num * r.works for r in d.populated_rows)

    elif parsed.screen_type == ScreenType.BECS_528A_RUNNING and parsed.becs_528a_data:
        d = parsed.becs_528a_data
        overall_works = d.all_works if d.all_works else d.works
        stitch_num = d.total_sti
        total_stitch = d.overall

    elif parsed.screen_type == ScreenType.GREEN_LCD_EMBROIDERY and parsed.green_embroidery_data:
        d = parsed.green_embroidery_data
        overall_works = d.total_works
        overall_tb = d.tb_num

    elif parsed.screen_type == ScreenType.GREEN_LCD_DESIGN and parsed.green_design_data:
        rows = parsed.green_design_data.active_rows
        if rows:
            overall_works = sum(r.works for r in rows)
            stitch_num = ", ".join(str(r.stitches) for r in rows)
            total_stitch = sum(r.stitches * r.works for r in rows)

    return {
        "operator_name": operator_name.strip(),
        "Data": data_date.strip(),
        "Machine_no": machine_no.strip().upper(),
        "overall_works": overall_works,
        "overall_tb": overall_tb,
        "stitch_num": stitch_num,
        "total_stitch": total_stitch,
    }


def get_month_tab_name(date_str: str) -> str:
    """Converts 'YYYY-MM-DD' to 'Mon_YYYY' (e.g., '2026-12-31' -> 'Dec_2026')."""
    try:
        dt = datetime.strptime(date_str.strip(), "%Y-%m-%d")
    except ValueError:
        dt = datetime.now()
    return dt.strftime("%b_%Y")


class SheetSyncManager:
    """Thread-safe Google Sheets writer with handle caching, auto-reconnect, and atomic JSON backup."""

    def __init__(self, creds_file: str, sheet_id: str, backup_dir: Path) -> None:
        self._creds_file = creds_file
        self._sheet_id = sheet_id
        self._backup_dir = backup_dir
        self._lock = threading.Lock()
        self._client = gspread.service_account(filename=creds_file)
        self._spreadsheet: Optional[gspread.Spreadsheet] = None
        self._verified_tabs: Set[str] = set()

    def _get_spreadsheet(self, force_refresh: bool = False) -> gspread.Spreadsheet:
        if force_refresh or self._spreadsheet is None:
            self._client = gspread.service_account(filename=self._creds_file)
            self._spreadsheet = self._client.open_by_key(self._sheet_id)
            self._verified_tabs.clear()
        return self._spreadsheet

    def _get_or_create_worksheet(self, month_tab: str, force_refresh: bool = False) -> gspread.Worksheet:
        spreadsheet = self._get_spreadsheet(force_refresh=force_refresh)
        try:
            worksheet = spreadsheet.worksheet(month_tab)
        except gspread.WorksheetNotFound:
            worksheet = spreadsheet.add_worksheet(
                title=month_tab, rows=1000, cols=len(SHEET_HEADERS)
            )
            worksheet.append_row(SHEET_HEADERS, value_input_option="USER_ENTERED")
            worksheet.freeze(rows=1)
            self._verified_tabs.add(month_tab)
            return worksheet

        if month_tab not in self._verified_tabs:
            if not worksheet.row_values(1):
                worksheet.append_row(SHEET_HEADERS, value_input_option="USER_ENTERED")
                worksheet.freeze(rows=1)
            self._verified_tabs.add(month_tab)

        return worksheet

    def _append_local_backup(self, month_tab: str, record: dict) -> None:
        json_file = self._backup_dir / f"{month_tab}.json"
        records = []
        if json_file.exists():
            try:
                records = json.loads(json_file.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                logger.warning("Corrupt backup file %s detected; rotating backup.", json_file.name)
                json_file.rename(json_file.with_suffix(".corrupt.json"))

        records.append(record)
        tmp_file = json_file.with_suffix(".tmp")
        tmp_file.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_file, json_file)

    def sync(self, sheet_row: dict, full_payload: dict, request_id: str) -> str:
        month_tab = get_month_tab_name(str(sheet_row["Data"]))
        row_values = [sheet_row[col] for col in SHEET_HEADERS]
        backup_record = {
            "request_id": request_id,
            "synced_at": datetime.now().isoformat(timespec="seconds"),
            "sheet_row": sheet_row,
            "raw_ocr": full_payload,
        }

        with self._lock:
            self._append_local_backup(month_tab, backup_record)

            # Retry once with fresh spreadsheet handle on transient API/auth errors
            for attempt in range(2):
                try:
                    ws = self._get_or_create_worksheet(month_tab, force_refresh=(attempt == 1))
                    ws.append_row(row_values, value_input_option="USER_ENTERED")
                    break
                except Exception as exc:
                    if attempt == 0:
                        logger.warning("[%s] Sheets write retry after error: %s", request_id, exc)
                        continue
                    raise

        return month_tab


sync_manager = SheetSyncManager(
    creds_file=Settings.GOOGLE_CREDS_FILE,
    sheet_id=Settings.GOOGLE_SHEET_ID,
    backup_dir=Settings.JSON_BACKUP_DIR,
)


# =========================================================
# 5. FASTAPI APP & ENDPOINTS
# =========================================================
app = FastAPI(
    title="Meurix.ai — DAHAO Production Sync API",
    version="2.0.0",
    description="High-precision industrial embroidery screen OCR with real-time Google Sheets sync.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=Settings.ALLOWED_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


async def run_ocr_extraction(img: Image.Image, prompt: str) -> DahaoExtractionResult:
    try:
        response = await genai_client.aio.models.generate_content(
            model=Settings.GEMINI_MODEL,
            contents=[img, prompt],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=DahaoExtractionResult,
                temperature=0.0,
            ),
        )
    except Exception as exc:
        logger.exception("Gemini OCR API call failed")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Vision AI service error: {str(exc)}",
        ) from exc

    if not response.parsed:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Could not extract structured data from the screen image. Please capture a clearer photo.",
        )
    return response.parsed


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "meurix-dahao-sync",
        "model": Settings.GEMINI_MODEL,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }


@app.post("/api/v1/extract")
async def extract_image_to_sheet(
    file: UploadFile = File(...),
    operator_name: str = Form(...),
    machine_no: str = Form(...),
    data_date: Optional[str] = Form(None),
):
    """Extracts DAHAO machine metrics from 1 screen image, verifies math checksums, and syncs live."""
    request_id = uuid.uuid4().hex[:8]
    start_ts = time.perf_counter()

    clean_operator = operator_name.strip()
    clean_machine = machine_no.strip().upper()
    if not clean_operator or not clean_machine:
        raise HTTPException(status_code=400, detail="Operator name and Machine number are required.")

    if file.content_type not in ALLOWED_MIME_TYPES:
        raise HTTPException(status_code=400, detail="Unsupported format. Upload JPG, PNG, or WEBP.")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")
    if len(content) > MAX_IMAGE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Image exceeds {Settings.MAX_IMAGE_MB} MB limit.",
        )

    try:
        img = Image.open(io.BytesIO(content))
        img = ImageOps.exif_transpose(img)
        if img.mode not in ("RGB", "L"):
            img = img.convert("RGB")
        img.thumbnail((1600, 1600))
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="Invalid or corrupted image file.")

    effective_date = data_date.strip() if data_date and data_date.strip() else datetime.now().strftime("%Y-%m-%d")

    logger.info("[%s] Processing machine=%s operator=%s", request_id, clean_machine, clean_operator)

    # Pass 1: Primary Structured Extraction
    parsed = await run_ocr_extraction(img, DAHAO_SYSTEM_PROMPT)
    errors = verify_math_checksums(parsed)
    retried = False

    # Pass 2: Targeted Auto-Correction if math checksums fail
    if errors:
        retried = True
        logger.warning("[%s] Checksum failed (%s); running Pass 2 auto-correction.", request_id, errors)
        retry_prompt = (
            f"{DAHAO_SYSTEM_PROMPT}\n\n"
            f"CORRECTION REQUIRED: Previous extraction failed math verification: {errors}. "
            "Re-inspect dot-matrix/slashed-zero digits and plastic glare carefully to resolve the mismatch."
        )
        parsed = await run_ocr_extraction(img, retry_prompt)
        errors = verify_math_checksums(parsed)

    extracted_dict = parsed.model_dump(exclude_none=True)
    sheet_row = map_to_sheet_row(parsed, clean_operator, effective_date, clean_machine)

    try:
        month_tab = await asyncio.to_thread(sync_manager.sync, sheet_row, extracted_dict, request_id)
    except Exception as exc:
        logger.exception("[%s] Google Sheets sync failed", request_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Google Sheets sync failed: {str(exc)}",
        ) from exc

    elapsed_ms = int((time.perf_counter() - start_ts) * 1000)
    logger.info(
        "[%s] Synced tab=%s screen=%s verified=%s retried=%s latency=%dms",
        request_id,
        month_tab,
        parsed.screen_type.value,
        len(errors) == 0,
        retried,
        elapsed_ms,
    )

    return {
        "status": "success",
        "request_id": request_id,
        "processing_time_ms": elapsed_ms,
        "auto_corrected": retried,
        "saved_to_google_sheet_tab": month_tab,
        "google_sheet_row": sheet_row,
        "filename": file.filename,
        "verified_100_percent": len(errors) == 0,
        "validation_warnings": errors,
        "screen_type": parsed.screen_type.value,
        "extracted_data": extracted_dict,
    }


# =========================================================
# 6. OPERATOR PORTAL UI (Meurix.ai Industrial SaaS Theme)
# =========================================================
@app.get("/", response_class=HTMLResponse)
def operator_ui():
    return r"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no" />
    <title>Production Sync • Meurix.ai</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <link rel="preconnect" href="https://fonts.googleapis.com" />
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;600&display=swap" rel="stylesheet" />
    <style>
        body {
            font-family: 'Inter', system-ui, -apple-system, sans-serif;
            background:
                radial-gradient(ellipse 80% 50% at 50% -20%, rgba(16, 185, 129, 0.14), transparent),
                linear-gradient(180deg, #060b16 0%, #020617 100%);
        }
        .mono { font-family: 'JetBrains Mono', monospace; }
        .glass-card {
            background: rgba(15, 23, 42, 0.72);
            backdrop-filter: blur(20px);
            -webkit-backdrop-filter: blur(20px);
        }
        @keyframes pulse-ring {
            0% { transform: scale(0.9); opacity: 0.85; }
            75%, 100% { transform: scale(2.1); opacity: 0; }
        }
        .live-dot::before {
            content: '';
            position: absolute;
            inset: 0;
            border-radius: 9999px;
            background: #10b981;
            animation: pulse-ring 2.2s cubic-bezier(0.215, 0.61, 0.355, 1) infinite;
        }
        @keyframes slideIn {
            from { transform: translateY(-8px); opacity: 0; }
            to { transform: translateY(0); opacity: 1; }
        }
        .animate-slide { animation: slideIn 0.22s ease-out forwards; }
    </style>
</head>
<body class="text-slate-100 min-h-screen antialiased selection:bg-emerald-500/30">

    <!-- Toast Notification Stack -->
    <div id="toastContainer" class="fixed top-4 right-4 left-4 sm:left-auto sm:w-96 z-50 flex flex-col gap-2 pointer-events-none"></div>

    <!-- Image Lightbox Modal -->
    <div id="zoomModal" onclick="closeZoom()" class="hidden fixed inset-0 z-50 bg-black/92 backdrop-blur-md flex flex-col items-center justify-center p-4 cursor-zoom-out">
        <img id="zoomImg" class="max-w-full max-h-[86vh] rounded-xl shadow-2xl border border-slate-700" alt="Zoomed screen preview" />
        <span class="mt-3 text-xs text-slate-400">Click anywhere or press ESC to close</span>
    </div>

    <div class="max-w-2xl mx-auto px-4 py-6 sm:py-10">

        <!-- Header -->
        <header class="flex items-center justify-between gap-3 mb-6">
            <div class="flex items-center gap-3">
                <div class="w-11 h-11 rounded-2xl bg-gradient-to-br from-emerald-400 to-teal-600 p-[1px] shadow-lg shadow-emerald-500/20 shrink-0">
                    <div class="w-full h-full rounded-[15px] bg-slate-950/85 flex items-center justify-center">
                        <svg class="w-5 h-5 text-emerald-400" fill="none" stroke="currentColor" stroke-width="2.2" viewBox="0 0 24 24">
                            <path stroke-linecap="round" stroke-linejoin="round" d="M4 7v10c0 1.1.9 2 2 2h12a2 2 0 002-2V7M4 7l8-4 8 4M4 7l8 4 8-4m-8 4v8" />
                        </svg>
                    </div>
                </div>
                <div>
                    <h1 class="text-lg sm:text-xl font-bold tracking-tight text-white leading-tight">
                        Ambika Creation - The Embroidery Factory
                    </h1>
                    <p class="text-xs text-slate-400">
                        Powered By • <span class="text-emerald-400 font-semibold">Meurix.ai</span>
                    </p>
                </div>
            </div>

            <div class="flex items-center gap-2 px-3 py-1.5 rounded-full bg-emerald-500/10 border border-emerald-500/25 shrink-0">
                <span class="relative flex h-2 w-2 live-dot">
                    <span class="relative inline-flex rounded-full h-2 w-2 bg-emerald-400"></span>
                </span>
                <span class="text-[11px] font-semibold text-emerald-300 tracking-wide uppercase">Sheets Live</span>
            </div>
        </header>

        <!-- Main Workspace Card -->
        <main class="glass-card rounded-2xl border border-slate-800/90 shadow-2xl overflow-hidden">
            <div class="p-5 sm:p-6 space-y-6">

                <!-- Step 1: Shift Details -->
                <section>
                    <div class="flex items-center justify-between mb-3">
                        <h2 class="text-xs font-semibold uppercase tracking-wider text-slate-400">01 / Shift Metadata</h2>
                        <span class="text-[11px] text-slate-500">All fields required</span>
                    </div>

                    <div class="grid grid-cols-1 sm:grid-cols-3 gap-3.5">
                        <div>
                            <label for="operator_name" class="block text-xs font-medium text-slate-300 mb-1.5">Operator Name</label>
                            <div class="relative">
                                <span class="absolute inset-y-0 left-3 flex items-center text-slate-500 pointer-events-none">
                                    <svg class="w-4 h-4" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24">
                                        <path stroke-linecap="round" stroke-linejoin="round" d="M16 7a4 4 0 11-8 0 4 4 0 018 0zM12 14a7 7 0 00-7 7h14a7 7 0 00-7-7z" />
                                    </svg>
                                </span>
                                <input id="operator_name" type="text" autocomplete="name" placeholder="e.g. Ramesh"
                                    class="w-full bg-slate-900/90 border border-slate-700/80 focus:border-emerald-500 focus:ring-2 focus:ring-emerald-500/20 rounded-xl pl-9 pr-3 py-2.5 text-sm text-white placeholder-slate-500 outline-none transition" />
                            </div>
                        </div>

                        <div>
                            <label for="machine_no" class="block text-xs font-medium text-slate-300 mb-1.5">Machine No</label>
                            <div class="relative">
                                <span class="absolute inset-y-0 left-3 flex items-center text-slate-500 pointer-events-none">
                                    <svg class="w-4 h-4" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24">
                                        <path stroke-linecap="round" stroke-linejoin="round" d="M9 3v2m6-2v2M9 19v2m6-2v2M5 9H3m2 6H3m18-6h-2m2 6h-2M7 19h10a2 2 0 002-2V7a2 2 0 00-2-2H7a2 2 0 00-2 2v10a2 2 0 002 2z" />
                                    </svg>
                                </span>
                                <input id="machine_no" type="text" placeholder="e.g. M-01"
                                    class="mono w-full bg-slate-900/90 border border-slate-700/80 focus:border-emerald-500 focus:ring-2 focus:ring-emerald-500/20 rounded-xl pl-9 pr-3 py-2.5 text-sm text-white placeholder-slate-500 uppercase outline-none transition" />
                            </div>
                        </div>

                        <div>
                            <label for="data_date" class="block text-xs font-medium text-slate-300 mb-1.5">Production Date</label>
                            <input id="data_date" type="date"
                                class="w-full bg-slate-900/90 border border-slate-700/80 focus:border-emerald-500 focus:ring-2 focus:ring-emerald-500/20 rounded-xl px-3 py-2.5 text-sm text-white outline-none transition" />
                        </div>
                    </div>
                </section>

                <!-- Step 2: Screen Capture -->
                <section>
                    <div class="flex items-center justify-between mb-3">
                        <h2 class="text-xs font-semibold uppercase tracking-wider text-slate-400">02 / Controller Screen Capture</h2>
                        <span class="text-[11px] text-slate-500">JPG, PNG, WEBP • Max 10 MB</span>
                    </div>

                    <input id="galleryInput" type="file" accept="image/jpeg,image/png,image/webp" class="hidden" onchange="handleFileSelect(this.files[0])" />
                    <input id="nativeCameraInput" type="file" accept="image/*" capture="environment" class="hidden" onchange="handleFileSelect(this.files[0])" />

                    <div id="dropZone" class="rounded-xl border border-dashed border-slate-700 bg-slate-900/40 p-3.5 transition">
                        <div class="grid grid-cols-2 gap-3">
                            <button type="button" onclick="openLiveCamera()"
                                class="group flex flex-col items-center justify-center gap-1.5 py-4 px-3 rounded-xl bg-emerald-500/10 hover:bg-emerald-500/20 border border-emerald-500/30 text-emerald-300 transition active:scale-[0.98]">
                                <div class="w-10 h-10 rounded-full bg-emerald-500/20 flex items-center justify-center group-hover:scale-105 transition">
                                    <svg class="w-5 h-5 text-emerald-400" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24">
                                        <path stroke-linecap="round" stroke-linejoin="round" d="M3 9a2 2 0 012-2h.93a2 2 0 001.664-.89l.812-1.22A2 2 0 0110.07 4h3.86a2 2 0 011.664.89l.812 1.22A2 2 0 0018.07 7H19a2 2 0 012 2v9a2 2 0 01-2 2H5a2 2 0 01-2-2V9z" />
                                        <path stroke-linecap="round" stroke-linejoin="round" d="M15 13a3 3 0 11-6 0 3 3 0 016 0z" />
                                    </svg>
                                </div>
                                <span class="text-sm font-semibold text-white">Live Camera</span>
                                <span class="text-[11px] text-emerald-300/75">Capture screen directly</span>
                            </button>

                            <button type="button" onclick="document.getElementById('galleryInput').click()"
                                class="group flex flex-col items-center justify-center gap-1.5 py-4 px-3 rounded-xl bg-slate-800/60 hover:bg-slate-800 border border-slate-700/80 text-slate-200 transition active:scale-[0.98]">
                                <div class="w-10 h-10 rounded-full bg-slate-700/70 flex items-center justify-center group-hover:scale-105 transition">
                                    <svg class="w-5 h-5 text-sky-400" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24">
                                        <path stroke-linecap="round" stroke-linejoin="round" d="M4 16v1a3 3 0 003 3h10a3 3 0 003-3v-1m-4-8l-4-4m0 0L8 8m4-4v12" />
                                    </svg>
                                </div>
                                <span class="text-sm font-semibold text-white">Upload Image</span>
                                <span class="text-[11px] text-slate-400">Gallery or drag &amp; drop</span>
                            </button>
                        </div>
                    </div>

                    <!-- Live Camera Viewfinder -->
                    <div id="cameraBox" class="hidden mt-4 bg-black rounded-2xl overflow-hidden border border-slate-700 shadow-xl animate-slide">
                        <div class="relative">
                            <video id="cameraVideo" autoplay playsinline muted class="w-full max-h-80 object-cover"></video>
                            <div class="pointer-events-none absolute inset-4 border border-white/20 rounded-lg">
                                <span class="absolute -top-0.5 -left-0.5 w-5 h-5 border-t-2 border-l-2 border-emerald-400 rounded-tl"></span>
                                <span class="absolute -top-0.5 -right-0.5 w-5 h-5 border-t-2 border-r-2 border-emerald-400 rounded-tr"></span>
                                <span class="absolute -bottom-0.5 -left-0.5 w-5 h-5 border-b-2 border-l-2 border-emerald-400 rounded-bl"></span>
                                <span class="absolute -bottom-0.5 -right-0.5 w-5 h-5 border-b-2 border-r-2 border-emerald-400 rounded-br"></span>
                            </div>
                            <div class="absolute bottom-2.5 left-1/2 -translate-x-1/2 bg-black/70 px-3 py-1 rounded-full text-[11px] text-slate-200 backdrop-blur-sm">
                                Align DAHAO LCD cleanly inside frame
                            </div>
                        </div>
                        <div class="grid grid-cols-2 gap-2.5 p-3 bg-slate-900 border-t border-slate-800">
                            <button type="button" onclick="captureLivePhoto()"
                                class="flex items-center justify-center gap-2 bg-emerald-500 hover:bg-emerald-400 text-slate-950 font-semibold py-2.5 rounded-xl text-sm transition active:scale-[0.98]">
                                <svg class="w-4 h-4" fill="currentColor" viewBox="0 0 20 20"><circle cx="10" cy="10" r="6" /></svg>
                                Capture Photo
                            </button>
                            <button type="button" onclick="stopCamera()"
                                class="bg-slate-800 hover:bg-rose-600/90 text-slate-200 hover:text-white font-semibold py-2.5 rounded-xl text-sm border border-slate-700 transition">
                                Cancel
                            </button>
                        </div>
                    </div>
                    <canvas id="captureCanvas" class="hidden"></canvas>

                    <!-- Preview Container -->
                    <div id="previewBox" class="hidden mt-4 bg-slate-950/90 rounded-2xl border border-slate-700/80 overflow-hidden animate-slide">
                        <div class="flex items-center justify-between px-4 py-2.5 bg-slate-900/90 border-b border-slate-800">
                            <div class="flex items-center gap-2 min-w-0">
                                <span class="w-2 h-2 rounded-full bg-emerald-400 shrink-0"></span>
                                <span id="previewName" class="text-xs font-medium text-slate-200 truncate"></span>
                                <span id="previewSize" class="text-[11px] text-slate-500 shrink-0"></span>
                            </div>
                            <div class="flex items-center gap-3 shrink-0">
                                <button type="button" onclick="openZoom()" class="text-xs text-sky-400 hover:text-sky-300 font-medium">Zoom</button>
                                <button type="button" onclick="clearImage()" class="text-xs text-rose-400 hover:text-rose-300 font-medium">Remove</button>
                            </div>
                        </div>
                        <div class="p-3 flex justify-center bg-black/40">
                            <img id="previewImg" onclick="openZoom()" title="Click to inspect" alt="Selected screen"
                                class="max-h-64 w-auto object-contain rounded-lg cursor-zoom-in border border-slate-800" />
                        </div>
                    </div>
                </section>

                <!-- Step 3: Action Button -->
                <button id="submitBtn" onclick="extractAndSync()"
                    class="w-full flex items-center justify-center gap-2.5 bg-gradient-to-r from-emerald-500 to-teal-500 hover:from-emerald-400 hover:to-teal-400 disabled:from-slate-800 disabled:to-slate-800 disabled:text-slate-400 text-slate-950 font-bold py-3.5 px-5 rounded-xl shadow-lg shadow-emerald-500/20 transition active:scale-[0.99] cursor-pointer disabled:cursor-not-allowed">
                    <svg id="btnIcon" class="w-5 h-5" fill="none" stroke="currentColor" stroke-width="2.2" viewBox="0 0 24 24">
                        <path stroke-linecap="round" stroke-linejoin="round" d="M13 10V3L4 14h7v7l9-11h-7z" />
                    </svg>
                    <svg id="btnSpinner" class="hidden w-5 h-5 animate-spin" fill="none" viewBox="0 0 24 24">
                        <circle class="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" stroke-width="4"></circle>
                        <path class="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8v4a4 4 0 00-4 4H4z"></path>
                    </svg>
                    <span id="btnLabel">Extract &amp; Sync to Google Sheet</span>
                </button>

                <!-- Result Summary Card -->
                <div id="resultCard" class="hidden rounded-2xl bg-slate-900/90 border border-emerald-500/35 overflow-hidden animate-slide">
                    <div class="flex flex-wrap items-center justify-between gap-2 px-4 py-3 bg-emerald-500/10 border-b border-emerald-500/20">
                        <div class="flex items-center gap-2">
                            <svg class="w-4 h-4 text-emerald-400 shrink-0" fill="none" stroke="currentColor" stroke-width="2.5" viewBox="0 0 24 24">
                                <path stroke-linecap="round" stroke-linejoin="round" d="M5 13l4 4L19 7" />
                            </svg>
                            <span class="text-xs font-semibold text-emerald-300">
                                Tab: <span id="resTab" class="mono text-white"></span>
                            </span>
                            <span id="resScreenType" class="hidden sm:inline-block text-[10px] mono px-2 py-0.5 rounded bg-slate-800 text-slate-300 border border-slate-700"></span>
                        </div>
                        <div class="flex items-center gap-2">
                            <span id="resLatency" class="text-[11px] mono text-slate-400"></span>
                            <span id="resVerifyBadge" class="text-[11px] font-semibold px-2.5 py-0.5 rounded-full"></span>
                        </div>
                    </div>

                    <!-- Checksum Warnings Banner (only shown if warnings exist) -->
                    <div id="warningBanner" class="hidden px-4 py-2.5 bg-amber-500/10 border-b border-amber-500/25 text-xs text-amber-200 space-y-1"></div>

                    <div id="kpiGrid" class="grid grid-cols-2 sm:grid-cols-4 gap-3 p-4"></div>

                    <details class="border-t border-slate-800">
                        <summary class="flex items-center justify-between px-4 py-2.5 text-xs text-slate-400 hover:text-slate-200 cursor-pointer select-none">
                            <span>Inspect Raw OCR Payload</span>
                            <button type="button" onclick="copyJson(event)" class="text-emerald-400 hover:text-emerald-300 font-medium">Copy JSON</button>
                        </summary>
                        <pre id="jsonOutput" class="mono bg-slate-950 text-emerald-300 p-4 text-[11px] leading-relaxed overflow-x-auto max-h-72 border-t border-slate-800"></pre>
                    </details>
                </div>

            </div>
        </main>

        <!-- Session Activity Log -->
        <section id="historySection" class="hidden mt-6 glass-card rounded-2xl border border-slate-800/90 p-4 sm:p-5">
            <div class="flex flex-wrap items-center justify-between gap-2 mb-3">
                <div class="flex items-center gap-2.5">
                    <h3 class="text-xs font-semibold uppercase tracking-wider text-slate-400">Recent Syncs</h3>
                    <span id="sessionStats" class="text-[11px] mono px-2 py-0.5 rounded-md bg-slate-800 text-emerald-300 border border-slate-700"></span>
                </div>
                <button type="button" onclick="clearHistory()" class="text-[11px] text-slate-500 hover:text-rose-400 transition">Clear Log</button>
            </div>
            <div id="historyList" class="space-y-2"></div>
        </section>

        <footer class="mt-7 text-center text-[11px] text-slate-500">
            Powered by Meurix Vision OCR &amp; Google Sheets API • <span class="text-slate-400 font-medium">Meurix.ai</span>
        </footer>
    </div>

    <script>
        const operatorInput = document.getElementById('operator_name');
        const machineInput = document.getElementById('machine_no');
        const dateInput = document.getElementById('data_date');
        const dropZone = document.getElementById('dropZone');

        let selectedFile = null;
        let previewObjectUrl = null;
        let cameraStream = null;
        let lastJsonText = "";
        let stageTimer = null;

        // Safe HTML escaper to prevent XSS
        function escapeHtml(str) {
            return String(str ?? '').replace(/[&<>"']/g, ch => ({
                '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
            }[ch]));
        }

        // Init defaults
        dateInput.value = new Date().toISOString().split('T')[0];
        const savedOperator = localStorage.getItem('dahao_operator_name');
        if (savedOperator) operatorInput.value = savedOperator;
        operatorInput.addEventListener('change', () => {
            localStorage.setItem('dahao_operator_name', operatorInput.value.trim());
        });

        // Keyboard & Lifecycle Hygiene
        document.addEventListener('keydown', (e) => {
            if (e.key === 'Escape') closeZoom();
        });
        window.addEventListener('beforeunload', stopCamera);

        function showToast(message, type = 'info') {
            const styles = {
                success: 'bg-emerald-950/95 border-emerald-500/40 text-emerald-200',
                error: 'bg-rose-950/95 border-rose-500/40 text-rose-200',
                info: 'bg-slate-900/95 border-slate-600 text-slate-200'
            };
            const el = document.createElement('div');
            el.className = `pointer-events-auto px-4 py-3 rounded-xl border shadow-xl text-xs font-medium backdrop-blur-md animate-slide ${styles[type]}`;
            el.textContent = message;
            document.getElementById('toastContainer').appendChild(el);
            setTimeout(() => {
                el.style.opacity = '0';
                el.style.transition = 'opacity 0.25s ease';
                setTimeout(() => el.remove(), 250);
            }, 3600);
        }

        // Drag & Drop
        ['dragenter', 'dragover'].forEach(evt => {
            dropZone.addEventListener(evt, (e) => {
                e.preventDefault();
                dropZone.classList.add('border-emerald-400', 'bg-emerald-500/5');
            });
        });
        ['dragleave', 'drop'].forEach(evt => {
            dropZone.addEventListener(evt, (e) => {
                e.preventDefault();
                dropZone.classList.remove('border-emerald-400', 'bg-emerald-500/5');
            });
        });
        dropZone.addEventListener('drop', (e) => {
            const file = e.dataTransfer.files?.[0];
            if (file && file.type.startsWith('image/')) handleFileSelect(file);
            else showToast('Please drop a valid JPG, PNG, or WEBP image.', 'error');
        });

        // Camera Controls
        async function openLiveCamera() {
            const cameraBox = document.getElementById('cameraBox');
            const video = document.getElementById('cameraVideo');

            if (!navigator.mediaDevices?.getUserMedia) {
                document.getElementById('nativeCameraInput').click();
                return;
            }
            try {
                cameraStream = await navigator.mediaDevices.getUserMedia({
                    video: { facingMode: { ideal: "environment" }, width: { ideal: 1920 }, height: { ideal: 1080 } },
                    audio: false
                });
                video.srcObject = cameraStream;
                cameraBox.classList.remove('hidden');
            } catch {
                document.getElementById('nativeCameraInput').click();
            }
        }

        function captureLivePhoto() {
            const video = document.getElementById('cameraVideo');
            const canvas = document.getElementById('captureCanvas');
            canvas.width = video.videoWidth;
            canvas.height = video.videoHeight;
            canvas.getContext('2d').drawImage(video, 0, 0, canvas.width, canvas.height);

            canvas.toBlob((blob) => {
                const ts = new Date().toISOString().replace(/[:.]/g, '-');
                const file = new File([blob], `dahao_${ts}.jpg`, { type: 'image/jpeg' });
                handleFileSelect(file);
                stopCamera();
                showToast('Photo captured. Verify preview and sync.', 'info');
            }, 'image/jpeg', 0.92);
        }

        function stopCamera() {
            if (cameraStream) {
                cameraStream.getTracks().forEach(track => track.stop());
                cameraStream = null;
            }
            document.getElementById('cameraBox')?.classList.add('hidden');
        }

        // File Handling & Zoom
        function handleFileSelect(file) {
            if (!file) return;
            if (file.size > 10 * 1024 * 1024) {
                showToast('Image is larger than 10 MB. Please choose a smaller photo.', 'error');
                return;
            }
            if (previewObjectUrl) URL.revokeObjectURL(previewObjectUrl);
            selectedFile = file;
            previewObjectUrl = URL.createObjectURL(file);

            document.getElementById('previewImg').src = previewObjectUrl;
            document.getElementById('zoomImg').src = previewObjectUrl;
            document.getElementById('previewName').textContent = file.name;
            document.getElementById('previewSize').textContent = `(${(file.size / 1024).toFixed(0)} KB)`;
            document.getElementById('previewBox').classList.remove('hidden');
        }

        function clearImage() {
            if (previewObjectUrl) {
                URL.revokeObjectURL(previewObjectUrl);
                previewObjectUrl = null;
            }
            selectedFile = null;
            document.getElementById('galleryInput').value = "";
            document.getElementById('nativeCameraInput').value = "";
            document.getElementById('previewBox').classList.add('hidden');
        }

        function openZoom() {
            if (previewObjectUrl) document.getElementById('zoomModal').classList.remove('hidden');
        }
        function closeZoom() {
            document.getElementById('zoomModal').classList.add('hidden');
        }

        // Result Rendering
        function renderResult(data) {
            const row = data.google_sheet_row || {};
            document.getElementById('resTab').textContent = data.saved_to_google_sheet_tab || '-';
            document.getElementById('resScreenType').textContent = (data.screen_type || '').replaceAll('_', ' ');
            document.getElementById('resLatency').textContent = data.processing_time_ms ? `${(data.processing_time_ms / 1000).toFixed(1)}s` : '';

            const badge = document.getElementById('resVerifyBadge');
            const warningBanner = document.getElementById('warningBanner');
            const warnings = data.validation_warnings || [];

            if (data.verified_100_percent) {
                badge.className = 'text-[11px] font-semibold px-2.5 py-0.5 rounded-full bg-emerald-500/20 text-emerald-300 border border-emerald-500/30';
                badge.textContent = data.auto_corrected ? 'Auto-Verified' : '100% Math Verified';
                warningBanner.classList.add('hidden');
            } else {
                badge.className = 'text-[11px] font-semibold px-2.5 py-0.5 rounded-full bg-amber-500/20 text-amber-300 border border-amber-500/30';
                badge.textContent = 'Review Warnings';
                warningBanner.innerHTML = `<div class="font-semibold text-amber-300">Math Verification Alert:</div>` +
                    warnings.map(w => `<div>• ${escapeHtml(w)}</div>`).join('');
                warningBanner.classList.remove('hidden');
            }

            const formatVal = (v, isNum = false) => {
                if (v === '' || v === null || v === undefined) return '-';
                return isNum && !isNaN(Number(v)) ? Number(v).toLocaleString() : escapeHtml(v);
            };

            const metrics = [
                { label: 'Machine', value: formatVal(row.Machine_no) },
                { label: 'Overall Works', value: formatVal(row.overall_works, true) },
                { label: 'Overall T.B.', value: formatVal(row.overall_tb, true) },
                { label: 'Total Stitches', value: formatVal(row.total_stitch, true) },
            ];

            document.getElementById('kpiGrid').innerHTML = metrics.map(m => `
                <div class="bg-slate-950/75 border border-slate-800 rounded-xl p-3">
                    <div class="text-[11px] text-slate-400 mb-1">${m.label}</div>
                    <div class="mono text-base font-bold text-white truncate">${m.value}</div>
                </div>
            `).join('');

            lastJsonText = JSON.stringify(data, null, 2);
            document.getElementById('jsonOutput').textContent = lastJsonText;
            document.getElementById('resultCard').classList.remove('hidden');
        }

        function copyJson(e) {
            e.preventDefault();
            e.stopPropagation();
            navigator.clipboard.writeText(lastJsonText);
            showToast('JSON copied to clipboard.', 'success');
        }

        // Local Session Log
        function saveHistoryItem(data) {
            const row = data.google_sheet_row || {};
            const list = JSON.parse(localStorage.getItem('dahao_recent_syncs') || '[]');
            list.unshift({
                time: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
                machine: row.Machine_no || '-',
                operator: row.operator_name || '-',
                stitches: Number(row.total_stitch) || 0,
                verified: Boolean(data.verified_100_percent),
                tab: data.saved_to_google_sheet_tab || '-'
            });
            localStorage.setItem('dahao_recent_syncs', JSON.stringify(list.slice(0, 10)));
            renderHistory();
        }

        function renderHistory() {
            const list = JSON.parse(localStorage.getItem('dahao_recent_syncs') || '[]');
            const section = document.getElementById('historySection');
            if (!list.length) {
                section.classList.add('hidden');
                return;
            }
            section.classList.remove('hidden');

            const totalStitches = list.reduce((acc, item) => acc + (Number(item.stitches) || 0), 0);
            document.getElementById('sessionStats').textContent =
                `${list.length} entries • ${totalStitches.toLocaleString()} stitches`;

            document.getElementById('historyList').innerHTML = list.map(item => `
                <div class="flex items-center justify-between gap-2 bg-slate-900/70 border border-slate-800/90 rounded-xl px-3.5 py-2.5 text-xs">
                    <div class="flex items-center gap-2.5 min-w-0">
                        <span class="mono px-2 py-0.5 rounded-md bg-emerald-500/15 text-emerald-300 font-semibold shrink-0">${escapeHtml(item.machine)}</span>
                        <span class="text-slate-300 truncate">${escapeHtml(item.operator)}</span>
                    </div>
                    <div class="flex items-center gap-3 text-slate-400 shrink-0">
                        <span>Stitches: <strong class="mono text-white">${item.stitches ? Number(item.stitches).toLocaleString() : '-'}</strong></span>
                        <span class="mono text-[11px] text-slate-500">${escapeHtml(item.time)}</span>
                    </div>
                </div>
            `).join('');
        }

        function clearHistory() {
            localStorage.removeItem('dahao_recent_syncs');
            renderHistory();
        }

        // Submit Flow
        function setLoadingState(loading) {
            const submitBtn = document.getElementById('submitBtn');
            const btnIcon = document.getElementById('btnIcon');
            const btnSpinner = document.getElementById('btnSpinner');
            const btnLabel = document.getElementById('btnLabel');

            submitBtn.disabled = loading;
            btnIcon.classList.toggle('hidden', loading);
            btnSpinner.classList.toggle('hidden', !loading);

            clearInterval(stageTimer);
            if (loading) {
                const stages = [
                    'Uploading screen photo...',
                    'Running AI Vision OCR...',
                    'Verifying math checksums...',
                    'Syncing live to Google Sheet...'
                ];
                let idx = 0;
                btnLabel.textContent = stages[0];
                stageTimer = setInterval(() => {
                    idx = Math.min(idx + 1, stages.length - 1);
                    btnLabel.textContent = stages[idx];
                }, 1400);
            } else {
                btnLabel.textContent = 'Extract & Sync to Google Sheet';
            }
        }

        async function extractAndSync() {
            const operatorName = operatorInput.value.trim();
            const machineNo = machineInput.value.trim().toUpperCase();
            const dataDate = dateInput.value;

            if (!operatorName) {
                operatorInput.focus();
                showToast('Please enter the Operator Name.', 'error');
                return;
            }
            if (!machineNo) {
                machineInput.focus();
                showToast('Please enter the Machine Number.', 'error');
                return;
            }
            if (!selectedFile) {
                showToast('Please capture or upload a machine screen photo first.', 'error');
                return;
            }

            localStorage.setItem('dahao_operator_name', operatorName);
            setLoadingState(true);

            const formData = new FormData();
            formData.append('file', selectedFile);
            formData.append('operator_name', operatorName);
            formData.append('machine_no', machineNo);
            formData.append('data_date', dataDate);

            try {
                const res = await fetch('/api/v1/extract', { method: 'POST', body: formData });
                const data = await res.json();
                if (!res.ok) throw new Error(data.detail || 'Extraction failed');

                renderResult(data);
                saveHistoryItem(data);
                showToast(`Synced to Google Sheet tab "${data.saved_to_google_sheet_tab}".`, 'success');
                clearImage();
                machineInput.value = "";
                machineInput.focus();
            } catch (err) {
                showToast(err.message || 'Network error while syncing.', 'error');
            } finally {
                setLoadingState(false);
            }
        }

        renderHistory();
    </script>
</body>
</html>
"""
