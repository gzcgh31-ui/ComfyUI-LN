import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aiohttp import web

import api_client
from api_client import (
    ImageAPIError,
    UploadFile,
    _download_headers,
    _url_origin,
    download_image,
    normalize_api_base,
    request_image_batch,
    request_json,
)


class RequestJsonTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.requests = []
        self.flaky_calls = 0
        self.partial_calls = 0
        self.image_authorization = None
        app = web.Application()
        app.router.add_post("/v1/images/generations", self.handle_generation)
        app.router.add_post("/v1/images/edits", self.handle_edit)
        app.router.add_post("/v1/error", self.handle_error)
        app.router.add_post("/v1/redirect307", self.handle_redirect307)
        app.router.add_post("/v1/redirect302", self.handle_redirect302)
        app.router.add_post("/v1/flaky", self.handle_flaky)
        app.router.add_post("/v1/partial", self.handle_partial)
        app.router.add_get("/image", self.handle_image)
        app.router.add_get("/redirect", self.handle_redirect)
        self.runner = web.AppRunner(app)
        await self.runner.setup()
        self.site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await self.site.start()
        port = self.site._server.sockets[0].getsockname()[1]
        self.api_base = f"http://127.0.0.1:{port}"

    async def asyncTearDown(self):
        await self.runner.cleanup()

    async def handle_generation(self, request):
        self.requests.append(
            {
                "kind": "generation",
                "authorization": request.headers.get("Authorization"),
                "user_agent": request.headers.get("User-Agent"),
                "stainless_lang": request.headers.get("X-Stainless-Lang"),
                "json": await request.json(),
            }
        )
        return web.json_response({"data": [{"b64_json": "AA=="}]})

    async def handle_edit(self, request):
        fields = []
        reader = await request.multipart()
        while True:
            part = await reader.next()
            if part is None:
                break
            fields.append(
                {
                    "name": part.name,
                    "filename": part.filename,
                    "value": await part.read(),
                }
            )
        self.requests.append({"kind": "edit", "fields": fields})
        return web.json_response({"data": [{"b64_json": "AA=="}]})

    async def handle_error(self, request):
        return web.json_response(
            {"error": {"message": f"bad key {request.headers.get('Authorization')}"}},
            status=401,
        )

    async def handle_image(self, request):
        self.image_authorization = request.headers.get("Authorization")
        return web.Response(body=b"fake-image", content_type="image/png")

    async def handle_redirect307(self, request):
        return web.Response(
            status=307, headers={"Location": "/v1/images/generations"}
        )

    async def handle_redirect302(self, request):
        return web.Response(
            status=302, headers={"Location": "/v1/images/generations"}
        )

    async def handle_flaky(self, request):
        self.flaky_calls += 1
        if self.flaky_calls <= 2:
            return web.json_response(
                {"error": {"message": "upstream busy"}}, status=503
            )
        return web.json_response({"data": [{"b64_json": "AA=="}]})

    async def handle_partial(self, request):
        self.partial_calls += 1
        if self.partial_calls == 1:
            return web.json_response({"data": [{"b64_json": "AA=="}]})
        return web.json_response(
            {"error": {"message": "quota exceeded"}}, status=400
        )

    async def handle_redirect(self, request):
        raise web.HTTPFound("/image")

    async def test_generation_json_and_bearer(self):
        result = await request_json(
            api_base=self.api_base,
            auth_token="sk-test",
            endpoint="/images/generations",
            json_payload={"model": "gpt-image-2", "n": 1},
        )
        self.assertIn("data", result)
        captured = self.requests[0]
        self.assertEqual(captured["authorization"], "Bearer sk-test")
        self.assertEqual(captured["json"]["model"], "gpt-image-2")

    async def test_edit_multipart_preserves_repeated_image_fields(self):
        await request_json(
            api_base=self.api_base,
            auth_token="",
            endpoint="/images/edits",
            form_fields={"model": "gpt-image-2", "n": 1},
            files=[
                UploadFile("image[]", "image_0.png", b"first"),
                UploadFile("image[]", "image_1.png", b"second"),
                UploadFile("mask", "mask.png", b"mask"),
            ],
        )
        fields = self.requests[0]["fields"]
        self.assertEqual([field["name"] for field in fields].count("image[]"), 2)
        self.assertEqual([field["name"] for field in fields].count("mask"), 1)
        self.assertEqual(next(field for field in fields if field["name"] == "mask")["value"], b"mask")

    async def test_batch_fills_when_proxy_ignores_n(self):
        result = await request_image_batch(
            api_base=self.api_base,
            auth_token="",
            endpoint="/images/generations",
            desired_count=3,
            json_payload={"model": "gpt-image-2", "n": 3},
        )
        self.assertEqual(len(result["data"]), 3)
        self.assertEqual([item["json"]["n"] for item in self.requests], [3, 1, 1])

    async def test_401_error_is_user_facing(self):
        with self.assertRaisesRegex(ImageAPIError, "鉴权失败") as context:
            await request_json(
                api_base=self.api_base,
                auth_token="secret-that-must-not-appear",
                endpoint="/error",
                json_payload={},
            )
        self.assertNotIn("secret-that-must-not-appear", str(context.exception))

    async def test_download_image_allows_trusted_same_origin_and_redirect(self):
        data = await download_image(
            f"{self.api_base}/redirect",
            trusted_api_base=self.api_base,
        )
        self.assertEqual(data, b"fake-image")

    async def test_download_image_rejects_other_private_origin(self):
        with self.assertRaisesRegex(ImageAPIError, "内网"):
            await download_image(
                "http://127.0.0.1:1/image.png",
                trusted_api_base=self.api_base,
            )

    async def test_client_spoof_forced_sends_headers(self):
        await request_json(
            api_base=self.api_base,
            auth_token="sk-test",
            endpoint="/images/generations",
            json_payload={"model": "gpt-image-2", "n": 1},
            client_spoof="强制",
        )
        captured = self.requests[0]
        self.assertEqual(captured["user_agent"], "RooCode/3.53.0")
        self.assertEqual(captured["stainless_lang"], "js")

    async def test_client_spoof_auto_skips_local_addresses(self):
        await request_json(
            api_base=self.api_base,
            auth_token="sk-test",
            endpoint="/images/generations",
            json_payload={"model": "gpt-image-2", "n": 1},
            client_spoof="自动",
        )
        captured = self.requests[0]
        self.assertIsNone(captured["stainless_lang"])
        self.assertNotEqual(captured["user_agent"], "RooCode/3.53.0")

    async def test_client_spoof_disabled_skips_headers(self):
        await request_json(
            api_base=self.api_base,
            auth_token="sk-test",
            endpoint="/images/generations",
            json_payload={"model": "gpt-image-2", "n": 1},
            client_spoof="关闭",
        )
        captured = self.requests[0]
        self.assertIsNone(captured["stainless_lang"])

    async def test_redirect307_is_followed(self):
        result = await request_json(
            api_base=self.api_base,
            auth_token="sk-test",
            endpoint="/redirect307",
            json_payload={"model": "gpt-image-2", "n": 1},
        )
        self.assertIn("data", result)
        self.assertEqual(self.requests[0]["authorization"], "Bearer sk-test")

    async def test_redirect302_is_rejected(self):
        with self.assertRaisesRegex(ImageAPIError, "重定向"):
            await request_json(
                api_base=self.api_base,
                auth_token="",
                endpoint="/redirect302",
                json_payload={},
            )

    async def test_response_limit_is_enforced(self):
        with self.assertRaisesRegex(ImageAPIError, "超过"):
            await request_json(
                api_base=self.api_base,
                auth_token="",
                endpoint="/images/generations",
                json_payload={},
                response_limit=8,
            )

    async def test_batch_retries_retryable_errors(self):
        original = api_client.RETRY_BACKOFF_SECONDS
        api_client.RETRY_BACKOFF_SECONDS = (0.0, 0.0)
        try:
            result = await request_image_batch(
                api_base=self.api_base,
                auth_token="",
                endpoint="/flaky",
                desired_count=1,
                json_payload={"model": "gpt-image-2", "n": 1},
            )
        finally:
            api_client.RETRY_BACKOFF_SECONDS = original
        self.assertEqual(len(result["data"]), 1)
        self.assertEqual(self.flaky_calls, 3)

    async def test_batch_failure_reports_discarded_images(self):
        with self.assertRaises(ImageAPIError) as context:
            await request_image_batch(
                api_base=self.api_base,
                auth_token="",
                endpoint="/partial",
                desired_count=2,
                json_payload={"model": "gpt-image-2", "n": 2},
            )
        message = str(context.exception)
        self.assertIn("已成功获取 1 张", message)
        self.assertIn("已丢弃", message)

    async def test_download_sends_auth_only_to_trusted_origin(self):
        data = await download_image(
            f"{self.api_base}/image",
            trusted_api_base=self.api_base,
            auth_token="sk-test",
        )
        self.assertEqual(data, b"fake-image")
        self.assertEqual(self.image_authorization, "Bearer sk-test")

    def test_download_headers_never_send_auth_cross_origin(self):
        trusted = _url_origin(normalize_api_base(self.api_base))
        same = _download_headers(
            f"{self.api_base}/image.png", trusted, "sk-test", "关闭"
        )
        self.assertEqual(same.get("Authorization"), "Bearer sk-test")
        cross = _download_headers(
            "https://cdn.example.com/image.png", trusted, "sk-test", "关闭"
        )
        self.assertNotIn("Authorization", cross)


if __name__ == "__main__":
    unittest.main()
