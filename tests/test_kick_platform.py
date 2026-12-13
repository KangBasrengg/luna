import unittest
from unittest.mock import patch

from fastapi import HTTPException

import luna.app as app_module
from luna.app import ProcessRequest, _enforce_ai_clip_platform_policy, detect_platform


class KickPlatformTests(unittest.TestCase):
    def test_kick_host_is_detected(self):
        self.assertEqual(detect_platform("https://kick.com/xqc/videos/abc"), "kick")
        self.assertEqual(detect_platform("https://www.kick.com/video/123"), "kick")

    def test_lookalike_hosts_stay_unknown(self):
        self.assertEqual(detect_platform("https://notkick.com/x"), "unknown")
        self.assertEqual(detect_platform("https://evil.example/?kick.com"), "unknown")

    def test_ai_clipper_accepts_kick(self):
        _enforce_ai_clip_platform_policy(ProcessRequest(url="https://kick.com/xqc/videos/abc", action="type_yt_ai_clip"))

    def test_ai_clipper_still_rejects_tiktok(self):
        with self.assertRaises(HTTPException):
            _enforce_ai_clip_platform_policy(ProcessRequest(url="https://www.tiktok.com/@a/video/1", action="type_yt_ai_clip"))

    def test_external_url_check_allows_kick(self):
        with patch.object(app_module.socket, "getaddrinfo", return_value=[(2, 1, 6, "", ("104.16.0.1", 443))]):
            self.assertIsNone(app_module.external_url_problem("https://kick.com/xqc/videos/abc"))


if __name__ == "__main__":
    unittest.main()
