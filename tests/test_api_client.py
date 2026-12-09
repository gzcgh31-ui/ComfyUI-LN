import unittest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from api_client import (
    CLIENT_SPOOF_HEADERS,
    ImageAPIError,
    api_error_message,
    authorization_headers,
    client_spoof_headers,
    endpoint_url,
    normalize_api_base,
)


class ApiClientTests(unittest.TestCase):
    def test_normalize_default_port(self):
        self.assertEqual(normalize_api_base("http://127.0.0.1:8317"), "http://127.0.0.1:8317/v1")

    def test_preserve_v1_and_custom_prefix(self):
        self.assertEqual(normalize_api_base("https://example.com/v1/"), "https://example.com/v1")
        self.assertEqual(normalize_api_base("https://example.com/openai"), "https://example.com/openai/v1")

    def test_reject_invalid_url(self):
        with self.assertRaises(ValueError):
            normalize_api_base("127.0.0.1:8317")

    def test_authorization_header(self):
        self.assertEqual(authorization_headers(""), {})
        self.assertEqual(authorization_headers("sk-test"), {"Authorization": "Bearer sk-test"})
        self.assertEqual(authorization_headers("Bearer sk-test"), {"Authorization": "Bearer sk-test"})

    def test_endpoint(self):
        self.assertEqual(
            endpoint_url("http://127.0.0.1:8317", "/images/generations"),
            "http://127.0.0.1:8317/v1/images/generations",
        )

    def test_error_parsing(self):
        text = '{"error":{"message":"blocked","code":"moderation_blocked","moderation_details":{"categories":["sexual"]}}}'
        message = api_error_message(400, text)
        self.assertIn("内容安全", message)
        self.assertIn("sexual", message)

    def test_error_message_redacts_secret(self):
        message = api_error_message(
            401,
            '{"error":{"message":"bad key sk-private"}}',
            secrets=("sk-private",),
        )
        self.assertNotIn("sk-private", message)
        self.assertIn("[已隐藏]", message)

    def test_client_spoof_auto_matches_known_host(self):
        headers = client_spoof_headers("https://agentrouter.org/v1", "自动")
        self.assertEqual(headers, CLIENT_SPOOF_HEADERS)

    def test_client_spoof_auto_ignores_other_hosts(self):
        self.assertEqual(client_spoof_headers("http://127.0.0.1:8317/v1", "自动"), {})
        self.assertEqual(client_spoof_headers("https://example.com/v1", "自动"), {})
        self.assertEqual(client_spoof_headers("https://sub.example.com/v1", "自动"), {})

    def test_client_spoof_forced_always_returns_headers(self):
        self.assertEqual(client_spoof_headers("http://127.0.0.1:8317/v1", "强制"), CLIENT_SPOOF_HEADERS)

    def test_client_spoof_disabled_never_returns_headers(self):
        self.assertEqual(client_spoof_headers("https://agentrouter.org/v1", "关闭"), {})

    def test_client_spoof_accepts_full_download_url(self):
        headers = client_spoof_headers("https://agentrouter.org/files/abc.png", "自动")
        self.assertEqual(headers, CLIENT_SPOOF_HEADERS)
        self.assertEqual(client_spoof_headers("https://cdn.example.com/abc.png", "自动"), {})

    def test_client_spoof_handles_empty_or_invalid_target(self):
        self.assertEqual(client_spoof_headers("", "自动"), {})
        self.assertEqual(client_spoof_headers(None, "自动"), {})

    def test_normalize_uppercase_v1(self):
        self.assertEqual(normalize_api_base("https://example.com/V1"), "https://example.com/v1")
        self.assertEqual(
            normalize_api_base("https://example.com/OpenAI/V1/"),
            "https://example.com/OpenAI/v1",
        )

    def test_normalize_strips_full_endpoint(self):
        self.assertEqual(
            normalize_api_base("https://example.com/v1/images/generations"),
            "https://example.com/v1",
        )
        self.assertEqual(
            normalize_api_base("https://example.com/v1/images/edits"),
            "https://example.com/v1",
        )
        self.assertEqual(
            endpoint_url("https://example.com/v1/images/generations", "/images/generations"),
            "https://example.com/v1/images/generations",
        )

    def test_client_spoof_auto_matches_subdomain(self):
        headers = client_spoof_headers("https://api.agentrouter.org/v1", "自动")
        self.assertEqual(headers, CLIENT_SPOOF_HEADERS)
        self.assertEqual(
            client_spoof_headers("https://notagentrouter.org/v1", "自动"), {}
        )

    def test_client_spoof_rejects_unknown_mode(self):
        with self.assertRaises(ValueError):
            client_spoof_headers("https://agentrouter.org/v1", "force")

    def test_authorization_header_rejects_non_ascii_token(self):
        with self.assertRaises(ImageAPIError):
            authorization_headers("sk-密钥")
        with self.assertRaises(ImageAPIError):
            authorization_headers("sk-test\ninjected")


if __name__ == "__main__":
    unittest.main()
