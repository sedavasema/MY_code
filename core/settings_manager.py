# -*- coding: utf-8 -*-
"""
core/settings_manager.py
مدیریت تنظیمات سیستم - نسخه بهینه شده با dataclasses و کاهش تکرار کد.
ویژگی‌های کلیدی: ایمنی، اتمیک، هم‌ساختار، و سازگاری با dataclasses.
"""
import json
import logging
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional
from datetime import datetime

logger = logging.getLogger(__name__)

# مسیر فایل تنظیمات با استفاده از pathlib
SETTINGS_DIR = Path("config")
SETTINGS_FILE = SETTINGS_DIR / "settings.json"

# ایجاد پوشه تنظیمات اگر وجود ندارد
SETTINGS_DIR.mkdir(parents=True, exist_ok=True)

# قفل فایل برای ایمنی در برابر دسترسی همزمان
_settings_lock = threading.Lock()


# ---------- تعریف ساختار داده‌های تنظیمات با dataclasses ----------
@dataclass
class SystemSettings:
    pm_count: int = 8
    vm_count: int = 20
    file_count: int = 500

@dataclass
class AlgorithmSettings:
    max_iterations: int = 20
    population_size: int = 30

@dataclass
class UISettings:
    theme: str = "dark"
    language: str = "fa"

@dataclass
class Settings:
    """کلاس اصلی برای نگهداری تمام تنظیمات کاربر."""
    system: SystemSettings = field(default_factory=SystemSettings)
    algorithm: AlgorithmSettings = field(default_factory=AlgorithmSettings)
    ui: UISettings = field(default_factory=UISettings)

    def to_dict(self) -> Dict[str, Any]:
        """تبدیل dataclass به دیکشنری برای ذخیره‌سازی در JSON."""
        return asdict(self)


# ---------- توابع کمکی ----------
def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """ادغام عمیق دو دیکشنری."""
    result = dict(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(result.get(k), dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = v
    return result

def _normalize_and_validate(settings_dict: Dict[str, Any]) -> Settings:
    """
    ادغام دیکشنری ورودی با مقادیر پیش‌فرض، اعتبارسنجی و تبدیل به dataclass.
    """
    # مقادیر پیش‌فرض را به عنوان دیکشنری می‌گیریم
    default_dict = Settings().to_dict()
    
    # ادغام با تنظیمات ورودی کاربر
    merged_dict = _deep_merge(default_dict, settings_dict or {})
    
    try:
        # تبدیل مقادیر به نوع صحیح و اعتبارسنجی
        merged_dict['system']['pm_count'] = int(merged_dict['system'].get("pm_count", 8))
        merged_dict['system']['vm_count'] = int(merged_dict['system'].get("vm_count", 20))
        merged_dict['system']['file_count'] = int(merged_dict['system'].get("file_count", 500))
        
        merged_dict['algorithm']['max_iterations'] = int(merged_dict['algorithm'].get("max_iterations", 20))
        merged_dict['algorithm']['population_size'] = int(merged_dict['algorithm'].get("population_size", 30))

        merged_dict['ui']['theme'] = str(merged_dict['ui'].get("theme", "dark"))
        merged_dict['ui']['language'] = str(merged_dict['ui'].get("language", "fa"))

        # اعتبارسنجی مقادیر نهایی
        merged_dict['system']['pm_count'] = max(1, merged_dict['system']['pm_count'])
        merged_dict['system']['vm_count'] = max(1, merged_dict['system']['vm_count'])
        merged_dict['system']['file_count'] = max(1, merged_dict['system']['file_count'])
        merged_dict['algorithm']['max_iterations'] = max(1, merged_dict['algorithm']['max_iterations'])
        merged_dict['algorithm']['population_size'] = max(1, merged_dict['algorithm']['population_size'])

    except (ValueError, TypeError) as e:
        logger.error(f"Validation failed, falling back to defaults. Error: {e}")
        return Settings() # بازگشت به مقادیر پیش‌فرض در صورت خطا

    # ساخت نمونه Settings از دیکشنری نهایی
    return Settings(
        system=SystemSettings(**merged_dict['system']),
        algorithm=AlgorithmSettings(**merged_dict['algorithm']),
        ui=UISettings(**merged_dict['ui'])
    )

def _backup_corrupted_file(path: Path) -> None:
    """ایجاد نسخه پشتیبان از فایل خراب."""
    if path.exists():
        ts = datetime.now().strftime("%Y%m%d-%H%M%S")
        backup_path = path.with_suffix(f".bak-{ts}")
        try:
            path.replace(backup_path)
            logger.warning(f"Corrupted settings backed up to: {backup_path}")
        except Exception as e:
            logger.error(f"Failed to backup corrupted settings: {e}")

def _atomic_write_json(path: Path, data: Dict[str, Any]) -> None:
    """
    نوشتن اتمیک JSON با فایل موقت و Retry برای حل مشکل AccessDenied در ویندوز.
    """
    import tempfile
    import platform
    import time

    try:
        # استفاده از pathlib برای ایجاد فایل موقت در همان پوشه
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as tmp_file:
            json.dump(data, tmp_file, ensure_ascii=False, indent=2)
            tmp_path = Path(tmp_file.name)

        attempts = 5 if platform.system().lower().startswith("win") else 1
        last_err = None
        for i in range(attempts):
            try:
                # os.replace یک عملیات اتمیک است
                tmp_path.replace(path)
                last_err = None
                break
            except PermissionError as e:
                last_err = e
                time.sleep(0.15 * (i + 1))  # backoff کوتاه
        
        if last_err:
            # اگر تمام تلاش‌ها ناموفق بود، به روش عادی بنویس
            logger.warning(f"Atomic write failed after retries, falling back to direct write. Error: {last_err}")
            path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    finally:
        # پاک کردن فایل موقت در صورت باقی ماندن
        if 'tmp_path' in locals() and tmp_path.exists():
            try:
                tmp_path.unlink()
            except Exception:
                pass


# ---------- API عمومی ----------
def load_settings() -> Settings:
    """خواندن تنظیمات از دیسک، نرمال‌سازی و بازگرداندن یک نمونه Settings."""
    if not SETTINGS_FILE.exists():
        logger.info("Settings file not found, using defaults and creating a new one.")
        default_settings = Settings()
        save_settings(default_settings)
        return default_settings

    try:
        with SETTINGS_FILE.open("r", encoding="utf-8") as f:
            raw_data = json.load(f)
        
        normalized_settings = _normalize_and_validate(raw_data)
        logger.info("Settings loaded and validated successfully.")
        return normalized_settings

    except json.JSONDecodeError as e:
        logger.error(f"Settings JSON is corrupted: {e}")
        _backup_corrupted_file(SETTINGS_FILE)
        default_settings = Settings()
        save_settings(default_settings)
        return default_settings
    except Exception as e:
        logger.error(f"An unexpected error occurred while loading settings: {e}")
        return Settings()

def save_settings(settings_obj: Settings) -> bool:
    """ذخیره یک نمونه Settings به صورت اتمیک در دیسک."""
    try:
        settings_dict = settings_obj.to_dict()
        with _settings_lock:
            _atomic_write_json(SETTINGS_FILE, settings_dict)
        logger.info("Settings saved successfully.")
        return True
    except Exception as e:
        logger.error(f"Error saving settings: {e}")
        return False

def _update_section(section_name: str, new_data: Dict[str, Any]) -> bool:
    """یک تابع کمکی برای به‌روزرسانی یک بخش خاص از تنظیمات."""
    try:
        current_settings = load_settings()
        current_dict = current_settings.to_dict()
        
        if section_name not in current_dict:
            logger.error(f"Unknown settings section: {section_name}")
            return False
            
        # ادغام داده‌های جدید با بخش موجود
        updated_section = _deep_merge(current_dict[section_name], new_data)
        current_dict[section_name] = updated_section
        
        # ساخت نمونه جدید از دیکشنری به‌روز شده
        new_settings_obj = _normalize_and_validate(current_dict)
        
        logger.info(f"Updating '{section_name}' settings with: {new_data}")
        return save_settings(new_settings_obj)
    except Exception as e:
        logger.error(f"Error updating '{section_name}' settings: {e}")
        return False

def update_system_settings(system_settings: Dict[str, Any]) -> bool:
    """به‌روزرسانی بخش تنظیمات سیستم."""
    return _update_section("system", system_settings)

def update_algorithm_settings(algorithm_settings: Dict[str, Any]) -> bool:
    """به‌روزرسانی بخش تنظیمات الگوریتم."""
    return _update_section("algorithm", algorithm_settings)

def get_system_settings() -> SystemSettings:
    """دریافت بخش تنظیمات سیستم."""
    return load_settings().system

def get_algorithm_settings() -> AlgorithmSettings:
    """دریافت بخش تنظیمات الگوریتم."""
    return load_settings().algorithm

def reset_settings() -> bool:
    """بازگرداندن تمام تنظیمات به مقادیر پیش‌فرض کارخانه."""
    logger.info("Resetting settings to factory defaults.")
    default_settings = Settings()
    return save_settings(default_settings)
