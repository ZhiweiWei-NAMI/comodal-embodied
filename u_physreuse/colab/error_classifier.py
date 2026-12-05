"""Structured error classification & alert formatting for Google Colab provisioning.

Explicitly detects and reports HTTP status codes (502, 503, 504, 500, 429, 411,
403, 401, 400), proxy/TLS/DNS failures, accelerator pool exhaustion, GPU downgrades
below A100 40GB, OAuth login URLs, and Google Drive mount authorization prompts.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

URL_RE = re.compile(r"https://[^\s\"'<>)\]]+")
HTTP_CODE_RE = re.compile(
    r"(?:HTTP(?:/[0-9.]+)?\s+|status(?:\s+code)?[:=\s]+|Error\s+|code[:=\s]+)([45][0-9]{2})\b",
    re.IGNORECASE,
)

# Strictly >= A100 40GB eligible GPUs (including Colab G4 = RTX PRO 6000 96GB)
ELIGIBLE_GPU_KEYWORDS = ("A100", "H100", "H200", "B100", "B200", "RTX PRO 6000", "G4")
FORBIDDEN_GPU_KEYWORDS = ("T4", "L4", "V100", "P100", "K80", "P4", "CPU")


@dataclass
class ClassifiedEvent:
    code: str
    http_status: Optional[int]
    severity: str  # "INFO" | "WARN" | "ACTION_REQUIRED" | "ERROR"
    summary_zh: str
    raw_excerpt: str
    auth_url: Optional[str] = None
    recommended_backoff_s: int = 30


def extract_auth_url(text: str) -> Optional[str]:
    for match in URL_RE.findall(text or ""):
        if any(dom in match for dom in ("accounts.google.com", "colab.research.google.com", "oauth2", "googleusercontent")):
            return match.rstrip(".,;:")
    return None


def is_gpu_a100_or_stronger(gpu_name: str, vram_mib: int, min_vram_mib: int = 38000) -> bool:
    """Strictly verify the allocated GPU is at least A100 40GB (reject T4/L4/V100/etc.)."""
    upper = (gpu_name or "").upper()
    if any(bad in upper for bad in FORBIDDEN_GPU_KEYWORDS):
        return False
    if vram_mib < min_vram_mib:
        return False
    return any(good in upper for good in ELIGIBLE_GPU_KEYWORDS)


def classify_colab_error(output_text: str, return_code: int) -> ClassifiedEvent:
    """Classify CLI / HTTP / proxy / auth / capacity output into an actionable alert."""
    text = (output_text or "").strip()
    lower = text.lower()
    excerpt = text[-600:] if len(text) > 600 else text
    auth_url = extract_auth_url(text)

    http_match = HTTP_CODE_RE.search(text)
    http_status = int(http_match.group(1)) if http_match else None

    # Special check for bare 502/503/504/429/411 mentions without "HTTP " prefix
    if http_status is None:
        for code_int in (502, 503, 504, 500, 429, 411, 403, 401):
            if re.search(rf"\b{code_int}\b", text) and any(
                k in lower for k in ("bad gateway", "service unavailable", "gateway timeout", "too many", "length required", "unauthorized", "forbidden", "error", "status", "tun/m/assign")
            ):
                http_status = code_int
                break

    if auth_url and any(k in lower for k in ("oauth", "authorize", "login", "sign in", "verification code", "browser", "consent")):
        return ClassifiedEvent(
            code="OAUTH_LOGIN_REQUIRED",
            http_status=http_status,
            severity="ACTION_REQUIRED",
            summary_zh="需要用户打开 Google OAuth 链接完成账号登陆并回传授权码。",
            raw_excerpt=excerpt,
            auth_url=auth_url,
            recommended_backoff_s=15,
        )

    if http_status == 502 or "bad gateway" in lower:
        return ClassifiedEvent(
            code="HTTP_502_BAD_GATEWAY",
            http_status=502,
            severity="WARN",
            summary_zh="捕获 HTTP 502 Bad Gateway（Colab 网关/上游隧道临时异常或代理抖动），将自动退避重试。",
            raw_excerpt=excerpt,
            recommended_backoff_s=30,
        )

    if http_status == 503 or "service unavailable" in lower or "allacceleratorsunavailable" in lower:
        return ClassifiedEvent(
            code="HTTP_503_GPU_POOL_UNAVAILABLE",
            http_status=503,
            severity="WARN",
            summary_zh="捕获 HTTP 503 Service Unavailable（A100+/H100 算力池暂时无空闲配额或服务繁忙），持续轮询申请。",
            raw_excerpt=excerpt,
            recommended_backoff_s=45,
        )

    if http_status == 504 or "gateway timeout" in lower:
        return ClassifiedEvent(
            code="HTTP_504_GATEWAY_TIMEOUT",
            http_status=504,
            severity="WARN",
            summary_zh="捕获 HTTP 504 Gateway Timeout（后端分配超时），将退避重试。",
            raw_excerpt=excerpt,
            recommended_backoff_s=35,
        )

    if http_status == 429 or "too many requests" in lower or "rate limit" in lower:
        return ClassifiedEvent(
            code="HTTP_429_RATE_LIMITED",
            http_status=429,
            severity="WARN",
            summary_zh="捕获 HTTP 429 Too Many Requests（请求频次触发限流），加大退避间隔后继续申请。",
            raw_excerpt=excerpt,
            recommended_backoff_s=120,
        )

    if http_status == 411 or "length required" in lower:
        return ClassifiedEvent(
            code="HTTP_411_LENGTH_REQUIRED",
            http_status=411,
            severity="ERROR",
            summary_zh="捕获 HTTP 411 Length Required（代理对无 Content-Length 的 POST /tun/m/assign 拒收，需检查代理节点或切换直连/不同节点）。",
            raw_excerpt=excerpt,
            recommended_backoff_s=45,
        )

    if http_status == 401 or "unauthorized" in lower or "invalid_grant" in lower or "token expired" in lower or "not authenticated" in lower:
        return ClassifiedEvent(
            code="HTTP_401_AUTH_EXPIRED",
            http_status=401,
            severity="ACTION_REQUIRED",
            summary_zh="捕获 HTTP 401 / OAuth 凭证失效或未登陆，需要重新完成 Google 账号登陆授权。",
            raw_excerpt=excerpt,
            auth_url=auth_url,
            recommended_backoff_s=30,
        )

    if http_status == 403 or "forbidden" in lower or "compute units" in lower or "quota" in lower or "insufficient" in lower or "subscription" in lower:
        return ClassifiedEvent(
            code="HTTP_403_QUOTA_OR_TIER",
            http_status=403,
            severity="ERROR",
            summary_zh="捕获 HTTP 403 / 配额受限（可能是 Compute Units 不足、账号等级不支持 H100/A100 或区域限制），将持续监控并通报。",
            raw_excerpt=excerpt,
            recommended_backoff_s=90,
        )

    if http_status == 500 or "internal server error" in lower:
        return ClassifiedEvent(
            code="HTTP_500_INTERNAL_ERROR",
            http_status=500,
            severity="WARN",
            summary_zh="捕获 HTTP 500 Internal Server Error（Colab 服务端内部错误），将退避重试。",
            raw_excerpt=excerpt,
            recommended_backoff_s=45,
        )

    if any(k in lower for k in ("timed out", "timeout", "readtimeout", "connecttimeout")):
        return ClassifiedEvent(
            code="NETWORK_TIMEOUT",
            http_status=http_status,
            severity="WARN",
            summary_zh="捕获网络/分配超时（可能代理延迟或 /tun/m/assign 排队超时），将继续重试。",
            raw_excerpt=excerpt,
            recommended_backoff_s=30,
        )

    if any(k in lower for k in ("proxyerror", "connectionerror", "connection refused", "ssl", "eof occurred", "name or service not known")):
        return ClassifiedEvent(
            code="PROXY_OR_NETWORK_ERROR",
            http_status=http_status,
            severity="ERROR",
            summary_zh="捕获代理或网络连接异常（Proxy/TLS/DNS 错误），请检查本机 mihomo 代理状态；守护进程将自动重试。",
            raw_excerpt=excerpt,
            recommended_backoff_s=30,
        )

    if any(k in lower for k in ("unavailable", "cannot assign", "no backend", "out of capacity", "exhausted")):
        return ClassifiedEvent(
            code="GPU_CAPACITY_UNAVAILABLE",
            http_status=http_status,
            severity="WARN",
            summary_zh="目标高阶 GPU（A100 40GB+ / H100）当前暂无可用库存，拒绝降级并持续轮询。",
            raw_excerpt=excerpt,
            recommended_backoff_s=45,
        )

    return ClassifiedEvent(
        code=f"UNKNOWN_RC_{return_code}" if http_status is None else f"HTTP_{http_status}",
        http_status=http_status,
        severity="ERROR",
        summary_zh=f"捕获未分类异常（rc={return_code}, http={http_status}），已记录完整输出并将自动重试。",
        raw_excerpt=excerpt,
        auth_url=auth_url,
        recommended_backoff_s=45,
    )
