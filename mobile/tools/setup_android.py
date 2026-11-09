"""Install workspace-independent Android SDK tools from Google's signed archive metadata."""
import hashlib
import os
import shutil
import subprocess
import tempfile
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path


def main():
    sdk = Path(os.environ["LOCALAPPDATA"]) / "Android" / "Sdk"
    sdk.mkdir(parents=True, exist_ok=True)
    tools = sdk / "cmdline-tools" / "latest"
    if not (tools / "bin" / "sdkmanager.bat").exists():
        metadata = ET.fromstring(urllib.request.urlopen("https://dl.google.com/android/repository/repository2-1.xml", timeout=60).read())
        package = next(p for p in metadata.findall("remotePackage") if p.attrib["path"] == "cmdline-tools;latest")
        archive = next(a for a in package.findall("archives/archive") if a.findtext("host-os") == "windows")
        url = "https://dl.google.com/android/repository/" + archive.findtext("complete/url")
        with tempfile.TemporaryDirectory() as temp:
            download = Path(temp) / "tools.zip"
            print("Downloading Android command-line tools from Google…", flush=True)
            urllib.request.urlretrieve(url, download)
            if hashlib.sha1(download.read_bytes()).hexdigest() != archive.findtext("complete/checksum"):
                raise RuntimeError("Google SDK archive checksum mismatch")
            with zipfile.ZipFile(download) as zipped:
                zipped.extractall(temp)
            tools.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(Path(temp) / "cmdline-tools"), str(tools))
    env = dict(os.environ, JAVA_HOME=r"C:\Program Files\Java\jdk-23", ANDROID_HOME=str(sdk))
    manager = str(tools / "bin" / "android.exe")
    print("Installing Android API 36, build tools, NDK and platform tools…", flush=True)
    subprocess.run([manager, "--no-metrics", f"--sdk={sdk}", "sdk", "install", "platform-tools", "platforms/android-36",
                    "build-tools/36.0.0", "ndk/27.1.12297006", "cmake/3.22.1"],
                   input="y\n" * 100, text=True, env=env, check=True)
    required = [sdk / "platforms/android-36/android.jar", sdk / "build-tools/36.0.0/aapt2.exe",
                sdk / "ndk/27.1.12297006/source.properties", sdk / "cmake/3.22.1/bin/cmake.exe"]
    if not all(item.exists() for item in required):
        raise RuntimeError("SDK command finished without installing all requested components")
    android = Path(__file__).resolve().parents[1] / "android"
    (android / "local.properties").write_text(f"sdk.dir={sdk.as_posix()}\n", encoding="utf-8")
    print(f"Android SDK ready: {sdk}", flush=True)


if __name__ == "__main__":
    main()