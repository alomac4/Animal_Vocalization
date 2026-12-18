"""Static desktop UI contract tests; no model, media tool, or serving process."""
import tempfile
import time
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app import create_app
from backend.settings import Settings


def render(job, update):
    update(job, status="rendering", progress=.5, frames=20,
           performance={"total_seconds": 2.5, "video_seconds": 2, "frames": 20})
    (job.directory / "result.mp4").write_bytes(b"synthetic video")


class DesktopUITests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.settings = Settings(token="t" * 48, runtime=root / "jobs",
                                 weights=root / "weights.pt", inference_python=Path("unused"))
        self.client = TestClient(create_app(self.settings, render))
        self.client.__enter__()

    def tearDown(self):
        self.client.__exit__(None, None, None)
        self.temp.cleanup()

    def test_ui_assets_are_public_local_shell_with_strict_headers(self):
        page = self.client.get("/ui")
        self.assertEqual(page.status_code, 200)
        self.assertIn("BARK! Desktop Inference", page.text)
        self.assertIn('type="password"', page.text)
        for element_id in ("serverReadiness", "sourceInspector", "cancelJobButton",
                           "downloadReportButton", "runChecklist", "sessionHistorySection"):
            self.assertIn(f'id="{element_id}"', page.text)
        self.assertNotIn(self.settings.token, page.text)
        self.assertEqual(page.headers["cache-control"], "no-store")
        self.assertIn("default-src 'self'", page.headers["content-security-policy"])
        self.assertIn("frame-ancestors 'none'", page.headers["content-security-policy"])
        self.assertEqual(page.headers["referrer-policy"], "no-referrer")
        self.assertEqual(page.headers["x-frame-options"], "DENY")
        for path, content_type in (("/ui/styles.css", "text/css"), ("/ui/app.js", "text/javascript")):
            response = self.client.get(path)
            self.assertEqual(response.status_code, 200)
            self.assertTrue(response.headers["content-type"].startswith(content_type))

    def test_script_keeps_token_out_of_urls_and_supports_report_interactions(self):
        script = self.client.get("/ui/app.js").text
        self.assertIn("window.sessionStorage", script)
        self.assertNotIn("localStorage", script)
        self.assertIn('headers.set("Authorization"', script)
        self.assertNotIn("console.log", script)
        self.assertNotIn("innerHTML", script)
        self.assertIn("URL.createObjectURL", script)
        self.assertIn("new AbortController", script)
        self.assertIn('method: "DELETE"', script)
        self.assertIn("desktop_inference_workbench_v1", script)
        self.assertIn("downloadAuthenticatedExport", script)
        self.assertIn("state.runs", script)
        self.assertIn("video.currentTime = event.seek_seconds", script)
        self.assertIn("Per source minute", script)
        self.assertIn("Audio breed / family", script)
        self.assertIn("Uncertainty and abstentions", self.client.get("/ui").text)

    def test_health_exposes_nonsecret_workbench_readiness_flags(self):
        response = self.client.get("/health", headers={"Authorization": f"Bearer {self.settings.token}"})
        self.assertEqual(response.status_code, 200)
        health = response.json()
        self.assertFalse(health["audio_visual_enabled"])
        self.assertFalse(health["bark_attribution_enabled"])
        self.assertFalse(health["distance_enabled"])
        self.assertNotIn("token", health)

    def test_complete_job_reports_full_server_processing_time(self):
        headers = {"Authorization": f"Bearer {self.settings.token}",
                   "Content-Type": "application/octet-stream"}
        response = self.client.post("/jobs", content=b"video", headers=headers)
        self.assertEqual(response.status_code, 202)
        job_id = response.json()["id"]
        for _ in range(100):
            payload = self.client.get(f"/jobs/{job_id}", headers=headers).json()
            if payload["status"] == "ready":
                break
            time.sleep(.01)
        self.assertEqual(payload["status"], "ready")
        self.assertIsInstance(payload["processing_seconds"], float)
        self.assertGreaterEqual(payload["processing_seconds"], 0)


if __name__ == "__main__":
    unittest.main()
