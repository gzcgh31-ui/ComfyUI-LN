from __future__ import annotations

import asyncio
import ipaddress
import json
import socket
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import urljoin, urlsplit, urlunsplit


DEFAULT_API_BASE = "http://127.0.0.1:8317/v1"
DEFAULT_TIMEOUT_SECONDS = 600
MAX_API_RESPONSE_BYTES = 256 * 1024 * 1024
# 单张图片 base64 后约 85 MiB；多图响应上限按张数缩放，避免 n 较大时误杀。
PER_IMAGE_RESPONSE_BYTES = 90 * 1024 * 1024
MAX_MODEL_RESPONSE_BYTES = 8 * 1024 * 1024
MAX_IMAGE_DOWNLOAD_BYTES = 64 * 1024 * 1024
MAX_IMAGE_REDIRECTS = 3
MAX_API_REDIRECTS = 3
# 补图重试：仅对限流/网关类状态与连接错误重试，超时不重试以免重复扣费。
RETRYABLE_STATUSES = frozenset({429, 502, 503, 504})
MAX_REQUEST_RETRIES = 2
RETRY_BACKOFF_SECONDS = (1.0, 3.0)
BATCH_DEADLINE_SECONDS = 20 * 60

# 部分中转站（如 agentrouter.org）在鉴权前会校验「客户端指纹」，
# 只放行白名单编程工具（Claude Code、Codex、Roo Code、OpenAI SDK 等），
# 普通 HTTP 客户端会被直接拒绝（unauthorized client detected）。
# CLIENT_SPOOF_HEADERS 用于把请求伪装成白名单客户端，绕过该检查。
CLIENT_SPOOF_HEADERS: dict[str, str] = {
    "User-Agent": "RooCode/3.53.0",
    "HTTP-Referer": "https://github.com/RooVetGit/Roo-Cline",
    "X-Title": "Roo Code",
    "X-Stainless-OS": "Linux",
    "X-Stainless-Arch": "x64",
    "X-Stainless-Lang": "js",
    "X-Stainless-Runtime": "node",
    "X-Stainless-Runtime-Version": "v22.22.1",
}
# 已知会校验客户端指纹的中转站域名；「自动」模式下命中这些域名才会伪装。
CLIENT_SPOOF_HOSTS: frozenset[str] = frozenset({"agentrouter.org"})


class ImageAPIError(RuntimeError):
    """图像接口、传输或响应格式错误。

    ``retryable`` 表示该错误值得在补图时有限重试（限流、网关错误、
    连接失败）；超时类错误不标记，避免重复扣费。
    """

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.retryable = retryable


@dataclass(frozen=True)
class UploadFile:
    field_name: str
    filename: str
    data: bytes
    content_type: str = "image/png"


def normalize_api_base(api_base: str) -> str:
    value = (api_base or "").strip().rstrip("/")
    if not value:
        raise ValueError("API 地址不能为空")

    parsed = urlsplit(value)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
        raise ValueError("API 地址必须是完整的 http:// 或 https:// 地址")
    if parsed.username or parsed.password:
        raise ValueError("API 地址中不能包含用户名或密码")
    if parsed.query or parsed.fragment:
        raise ValueError("API 地址中不能包含查询参数或片段")

    path = parsed.path.rstrip("/")
    # 用户误填完整端点（如 .../v1/images/generations）时剥离端点后缀，
    # 避免再拼出 .../generations/v1 这样的错误地址。
    for suffix in ("/images/generations", "/images/edits", "/images/variations"):
        if path.lower().endswith(suffix):
            path = path[: -len(suffix)].rstrip("/")
            break
    if not path:
        path = "/v1"
    elif path.lower().endswith("/v1"):
        path = f"{path[:-3]}/v1"  # 统一 /v1 大小写，保留前缀原样
    else:
        path = f"{path}/v1"

    return urlunsplit((parsed.scheme.lower(), parsed.netloc, path, "", ""))


def authorization_headers(auth_token: str) -> dict[str, str]:
    token = (auth_token or "").strip()
    if not token:
        return {}
    if token.lower().startswith("bearer "):
        token = token[7:].strip()
    if not token:
        return {}
    if not token.isascii() or any(ord(char) < 32 or ord(char) == 127 for char in token):
        raise ImageAPIError(
            "auth_token 含非法字符（访问密钥只能包含 ASCII 可见字符），"
            "请检查密钥是否粘贴完整、有无多余空格或中文字符"
        )
    return {"Authorization": f"Bearer {token}"}


def client_spoof_headers(target: str, mode: str = "自动") -> dict[str, str]:
    """根据伪装模式返回附加的客户端请求头。

    mode 含义：
    - "自动"：仅当 target 的域名命中 CLIENT_SPOOF_HOSTS 时伪装；
    - "强制"：无论目标是什么都伪装；
    - "关闭"：从不伪装。
    target 可以是接口根地址（api_base）或完整图片下载 URL。
    """
    normalized_mode = str(mode or "自动").strip()
    if normalized_mode not in {"自动", "强制", "关闭"}:
        raise ValueError(
            f"客户端伪装模式必须是 自动/强制/关闭，当前为 {normalized_mode}"
        )
    if normalized_mode == "关闭":
        return {}
    if normalized_mode != "强制":
        host = (urlsplit(str(target or "")).hostname or "").lower().rstrip(".")
        if not any(
            host == domain or host.endswith(f".{domain}")
            for domain in CLIENT_SPOOF_HOSTS
        ):
            return {}
    return dict(CLIENT_SPOOF_HEADERS)


def endpoint_url(api_base: str, endpoint: str) -> str:
    return f"{normalize_api_base(api_base)}{endpoint if endpoint.startswith('/') else '/' + endpoint}"


def _json_or_none(text: str) -> Any:
    try:
        return json.loads(text)
    except (TypeError, json.JSONDecodeError):
        return None


def _redact_text(value: Any, secrets: tuple[str, ...] = ()) -> str:
    text = str(value)
    for secret in secrets:
        normalized = (secret or "").strip()
        if normalized.lower().startswith("bearer "):
            normalized = normalized[7:].strip()
        if normalized:
            text = text.replace(normalized, "[已隐藏]")
    return text


def _short_text(value: Any, limit: int = 1200, secrets: tuple[str, ...] = ()) -> str:
    value = _redact_text(value, secrets)
    text = " ".join(str(value).split())
    return text[:limit] + ("…" if len(text) > limit else "")


def api_error_message(
    status: int,
    response_text: str,
    *,
    secrets: tuple[str, ...] = (),
) -> str:
    payload = _json_or_none(response_text)
    message = ""
    code = ""
    categories: list[str] = []

    if isinstance(payload, dict):
        error = payload.get("error", payload)
        if isinstance(error, dict):
            message = str(error.get("message") or error.get("detail") or "")
            code = str(error.get("code") or error.get("type") or "")
            details = error.get("moderation_details")
            if isinstance(details, dict) and isinstance(details.get("categories"), list):
                categories = [str(item) for item in details["categories"]]
        elif error:
            message = str(error)

    if not message:
        message = response_text or "服务器未返回错误详情"

    if status == 401:
        prefix = "鉴权失败（401），请检查 auth_token"
    elif status == 403:
        prefix = "访问被拒绝（403），请检查密钥权限或上游账户状态"
    elif status == 404:
        prefix = "接口不存在（404），请检查接口地址和兼容路径"
    elif status == 429:
        prefix = "请求受限（429），请稍后重试或检查上游额度"
    elif code == "moderation_blocked" or categories:
        prefix = "请求被内容安全系统拦截"
    else:
        prefix = f"图像接口请求失败（HTTP {status}）"

    suffix = f"；类别：{', '.join(categories)}" if categories else ""
    return f"{prefix}：{_short_text(message, secrets=secrets)}{suffix}"


async def _read_limited_text(response: Any, limit: int) -> str:
    """读取有限大小的 UTF-8 响应，防止异常服务耗尽内存。"""
    if response.content_length is not None and response.content_length > limit:
        raise ImageAPIError(
            f"图像接口响应超过 {limit // (1024 * 1024)} MiB 安全限制"
        )

    data = bytearray()
    async for chunk in response.content.iter_chunked(1024 * 1024):
        data.extend(chunk)
        if len(data) > limit:
            raise ImageAPIError(
                f"图像接口响应超过 {limit // (1024 * 1024)} MiB 安全限制"
            )
    return bytes(data).decode("utf-8", errors="replace")


def _origin_tuple(url: str) -> tuple[str, str, int] | None:
    """解析 URL 的 (scheme, host, port)，无效时返回 None。"""
    parsed = urlsplit(url)
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"} or not parsed.hostname:
        return None
    try:
        port = parsed.port or (443 if scheme == "https" else 80)
    except ValueError:
        return None
    return scheme, parsed.hostname.lower().rstrip("."), port


async def request_json(
    *,
    api_base: str,
    auth_token: str,
    endpoint: str,
    json_payload: dict[str, Any] | None = None,
    form_fields: dict[str, Any] | None = None,
    files: list[UploadFile] | None = None,
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
    client_spoof: str = "自动",
    response_limit: int = MAX_API_RESPONSE_BYTES,
) -> dict[str, Any]:
    import aiohttp

    url = endpoint_url(api_base, endpoint)
    headers = {
        **authorization_headers(auth_token),
        **client_spoof_headers(api_base, client_spoof),
    }
    timeout = aiohttp.ClientTimeout(total=timeout_seconds, connect=30)
    limit = max(1, int(response_limit))

    def build_request_kwargs() -> dict[str, Any]:
        # 表单每次发送都会被消费，重定向重发时必须重建。
        kwargs: dict[str, Any] = {"allow_redirects": False}
        if json_payload is not None:
            kwargs["json"] = json_payload
        else:
            form = aiohttp.FormData(quote_fields=False)
            for key, value in (form_fields or {}).items():
                form.add_field(key, str(value).lower() if isinstance(value, bool) else str(value))
            for upload in files or []:
                form.add_field(
                    upload.field_name,
                    upload.data,
                    filename=upload.filename,
                    content_type=upload.content_type,
                )
            kwargs["data"] = form
        return kwargs

    current_url = url
    current_headers = dict(headers)
    try:
        async with aiohttp.ClientSession(timeout=timeout) as session:
            for redirect_count in range(MAX_API_REDIRECTS + 1):
                async with session.post(
                    current_url,
                    headers=current_headers,
                    **build_request_kwargs(),
                ) as response:
                    text = await _read_limited_text(response, limit)
                    if 300 <= response.status < 400:
                        if response.status not in (307, 308):
                            raise ImageAPIError(
                                f"图像接口返回了重定向（HTTP {response.status}），"
                                "仅自动跟随 307/308，请直接填写最终接口地址",
                                status=response.status,
                            )
                        location = response.headers.get("Location")
                        if not location:
                            raise ImageAPIError(
                                f"图像接口返回了重定向（HTTP {response.status}）但缺少目标地址",
                                status=response.status,
                            )
                        if redirect_count >= MAX_API_REDIRECTS:
                            raise ImageAPIError(
                                "图像接口重定向次数过多，请直接填写最终接口地址",
                                status=response.status,
                            )
                        next_url = urljoin(current_url, location)
                        if _origin_tuple(next_url) != _origin_tuple(current_url):
                            # 跨源跳转绝不携带鉴权头，防止密钥泄漏到第三方。
                            current_headers = {
                                key: value
                                for key, value in current_headers.items()
                                if key.lower() != "authorization"
                            }
                        current_url = next_url
                        continue
                    if response.status >= 400:
                        raise ImageAPIError(
                            api_error_message(
                                response.status,
                                text,
                                secrets=(auth_token,),
                            ),
                            status=response.status,
                            retryable=response.status in RETRYABLE_STATUSES,
                        )
                    payload = _json_or_none(text)
                    if not isinstance(payload, dict):
                        raise ImageAPIError("图像接口返回了无法解析的 JSON")
                    return payload
        raise ImageAPIError("图像接口重定向次数过多，请直接填写最终接口地址")
    except ImageAPIError:
        raise
    except (TimeoutError, asyncio.TimeoutError) as exc:
        raise ImageAPIError(
            f"图像接口请求超时（最长等待 {timeout_seconds} 秒）"
        ) from exc
    except aiohttp.ClientError as exc:
        retryable = isinstance(
            exc,
            (
                aiohttp.ClientConnectorError,
                aiohttp.ServerDisconnectedError,
                aiohttp.ClientOSError,
            ),
        )
        raise ImageAPIError(
            f"无法连接图像接口：{_short_text(exc, secrets=(auth_token,))}",
            retryable=retryable,
        ) from exc
    except ConnectionError as exc:
        raise ImageAPIError(
            f"无法连接图像接口：{_short_text(exc, secrets=(auth_token,))}",
            retryable=True,
        ) from exc
    except (ValueError, TypeError, UnicodeError) as exc:
        raise ImageAPIError(
            f"图像接口请求构造失败：{_short_text(exc, secrets=(auth_token,))}"
        ) from exc


async def request_image_batch(
    *,
    api_base: str,
    auth_token: str,
    endpoint: str,
    desired_count: int,
    json_payload: dict[str, Any] | None = None,
    form_fields: dict[str, Any] | None = None,
    files: list[UploadFile] | None = None,
    client_spoof: str = "自动",
) -> dict[str, Any]:
    """Request exactly desired_count images, filling in when a proxy ignores n."""
    if not 1 <= desired_count <= 8:
        raise ValueError(f"图片数量必须在 1 到 8 之间，当前为 {desired_count}")

    collected: list[Any] = []
    merged_payload: dict[str, Any] | None = None
    attempts = 0
    deadline = time.monotonic() + BATCH_DEADLINE_SECONDS

    def failure(message: str) -> ImageAPIError:
        if collected:
            message = (
                f"{message}；已成功获取 {len(collected)} 张图片，"
                "但节点无法部分输出，已生成图片已丢弃"
            )
        return ImageAPIError(message)

    while len(collected) < desired_count:
        request_count = desired_count if attempts == 0 else 1
        current_json = dict(json_payload) if json_payload is not None else None
        current_form = dict(form_fields) if form_fields is not None else None
        if current_json is not None:
            current_json["n"] = request_count
        if current_form is not None:
            current_form["n"] = request_count

        payload: dict[str, Any] | None = None
        retries = 0
        while payload is None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise failure(
                    f"获取 {desired_count} 张图片已超过总时限 "
                    f"{BATCH_DEADLINE_SECONDS // 60} 分钟"
                )
            try:
                payload = await request_json(
                    api_base=api_base,
                    auth_token=auth_token,
                    endpoint=endpoint,
                    json_payload=current_json,
                    form_fields=current_form,
                    files=files,
                    client_spoof=client_spoof,
                    timeout_seconds=max(1, min(DEFAULT_TIMEOUT_SECONDS, int(remaining))),
                    response_limit=max(
                        MAX_API_RESPONSE_BYTES,
                        PER_IMAGE_RESPONSE_BYTES * request_count,
                    ),
                )
            except ImageAPIError as exc:
                if exc.retryable and retries < MAX_REQUEST_RETRIES:
                    backoff = RETRY_BACKOFF_SECONDS[
                        min(retries, len(RETRY_BACKOFF_SECONDS) - 1)
                    ]
                    retries += 1
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise failure(
                            f"获取 {desired_count} 张图片已超过总时限 "
                            f"{BATCH_DEADLINE_SECONDS // 60} 分钟"
                        ) from exc
                    await asyncio.sleep(min(backoff, remaining))
                    continue
                raise failure(str(exc)) from exc

        data = payload.get("data")
        if not isinstance(data, list) or not data:
            raise failure("接口没有返回任何图片，无法补齐指定数量")

        if merged_payload is None:
            merged_payload = dict(payload)
        collected.extend(data)
        attempts += 1
        if attempts >= desired_count and len(collected) < desired_count:
            raise failure(
                f"接口只返回了 {len(collected)} 张图片，未达到指定的 {desired_count} 张"
            )

    assert merged_payload is not None
    merged_payload["data"] = collected[:desired_count]
    return merged_payload


def _url_origin(url: str) -> tuple[str, str, int]:
    parsed = urlsplit(url)
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"} or not parsed.hostname:
        raise ImageAPIError("接口返回了无效的图片 URL")
    if parsed.username or parsed.password:
        raise ImageAPIError("图片 URL 中不能包含用户名或密码")
    try:
        port = parsed.port or (443 if scheme == "https" else 80)
    except ValueError as exc:
        raise ImageAPIError("图片 URL 端口无效") from exc
    return scheme, parsed.hostname.lower().rstrip("."), port


def _is_public_address(address: str) -> bool:
    try:
        return ipaddress.ip_address(address).is_global
    except ValueError:
        return False


async def _validate_download_target(
    url: str,
    trusted_origin: tuple[str, str, int] | None,
) -> None:
    """仅允许可信 API 同源地址或解析到公网的图片地址。"""
    origin = _url_origin(url)
    if trusted_origin is not None and origin == trusted_origin:
        return

    _, host, port = origin
    try:
        literal_address = ipaddress.ip_address(host)
    except ValueError:
        literal_address = None
    if literal_address is not None:
        if not literal_address.is_global:
            raise ImageAPIError("已拒绝访问非接口同源的内网图片地址")
        return

    try:
        addresses = await asyncio.get_running_loop().getaddrinfo(
            host,
            port,
            type=socket.SOCK_STREAM,
        )
    except OSError as exc:
        raise ImageAPIError("无法解析返回图片的服务器地址") from exc
    if not addresses or any(not _is_public_address(item[4][0]) for item in addresses):
        raise ImageAPIError("已拒绝访问解析到内网的图片地址")


def _download_headers(
    url: str,
    trusted_origin: tuple[str, str, int] | None,
    auth_token: str,
    client_spoof: str,
) -> dict[str, str]:
    """下载请求头：仅当目标与可信 API 同源时才携带鉴权头，跨域绝不发送。"""
    headers = client_spoof_headers(url, client_spoof)
    if auth_token and trusted_origin is not None:
        try:
            origin = _url_origin(url)
        except ImageAPIError:
            origin = None
        if origin == trusted_origin:
            headers.update(authorization_headers(auth_token))
    return headers


async def download_image(
    url: str,
    *,
    trusted_api_base: str | None = None,
    auth_token: str = "",
    timeout_seconds: int = 120,
    client_spoof: str = "自动",
) -> bytes:
    import aiohttp

    current_url = (url or "").strip()
    trusted_origin = _url_origin(normalize_api_base(trusted_api_base)) if trusted_api_base else None

    timeout = aiohttp.ClientTimeout(total=timeout_seconds, connect=30)
    try:
        async with aiohttp.ClientSession(timeout=timeout) as session:
            for redirect_count in range(MAX_IMAGE_REDIRECTS + 1):
                await _validate_download_target(current_url, trusted_origin)
                extra_headers = _download_headers(
                    current_url, trusted_origin, auth_token, client_spoof
                )
                async with session.get(
                    current_url, headers=extra_headers, allow_redirects=False
                ) as response:
                    if 300 <= response.status < 400:
                        location = response.headers.get("Location")
                        if not location:
                            raise ImageAPIError("图片下载重定向缺少目标地址")
                        if redirect_count >= MAX_IMAGE_REDIRECTS:
                            raise ImageAPIError("图片下载重定向次数过多")
                        current_url = urljoin(current_url, location)
                        continue
                    if response.status >= 400:
                        raise ImageAPIError(
                            f"下载生成图片失败（HTTP {response.status}）"
                        )
                    if (
                        response.content_length is not None
                        and response.content_length > MAX_IMAGE_DOWNLOAD_BYTES
                    ):
                        raise ImageAPIError("生成图片超过 64 MiB 安全限制")
                    data = bytearray()
                    async for chunk in response.content.iter_chunked(1024 * 1024):
                        data.extend(chunk)
                        if len(data) > MAX_IMAGE_DOWNLOAD_BYTES:
                            raise ImageAPIError("生成图片超过 64 MiB 安全限制")
                    return bytes(data)
        raise ImageAPIError("图片下载重定向次数过多")
    except ImageAPIError:
        raise
    except (TimeoutError, asyncio.TimeoutError) as exc:
        raise ImageAPIError("下载生成图片超时") from exc
    except aiohttp.ClientError as exc:
        raise ImageAPIError(
            f"下载生成图片失败：{_short_text(exc, secrets=(auth_token,))}"
        ) from exc


async def probe_models(
    api_base: str,
    auth_token: str,
    timeout_seconds: int = 15,
    client_spoof: str = "自动",
) -> list[dict[str, Any]]:
    import aiohttp

    url = endpoint_url(api_base, "/models")
    timeout = aiohttp.ClientTimeout(total=timeout_seconds, connect=5)
    headers = {
        **authorization_headers(auth_token),
        **client_spoof_headers(api_base, client_spoof),
    }
    try:
        async with aiohttp.ClientSession(
            headers=headers, timeout=timeout
        ) as session:
            async with session.get(url, allow_redirects=False) as response:
                text = await _read_limited_text(response, MAX_MODEL_RESPONSE_BYTES)
                if 300 <= response.status < 400:
                    raise ImageAPIError(
                        f"模型列表接口返回了重定向（HTTP {response.status}）"
                    )
                if response.status >= 400:
                    raise ImageAPIError(
                        api_error_message(
                            response.status,
                            text,
                            secrets=(auth_token,),
                        )
                    )
                payload = _json_or_none(text)
                if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
                    raise ImageAPIError("模型列表响应格式不正确")
                return payload["data"]
    except ImageAPIError:
        raise
    except (TimeoutError, asyncio.TimeoutError) as exc:
        raise ImageAPIError("图像接口连通性测试超时") from exc
    except aiohttp.ClientError as exc:
        raise ImageAPIError(
            f"无法连接图像接口：{_short_text(exc, secrets=(auth_token,))}"
        ) from exc
    except (ValueError, TypeError, UnicodeError) as exc:
        raise ImageAPIError(
            f"图像接口请求构造失败：{_short_text(exc, secrets=(auth_token,))}"
        ) from exc
