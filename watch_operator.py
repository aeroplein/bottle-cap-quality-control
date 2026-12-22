"""Run the local operator panel and restart its processes when source files change."""

import argparse
import subprocess
import sys
from pathlib import Path
from time import sleep

PROJECT = Path(__file__).resolve().parent
CHECK_INTERVAL = 0.5


class WatchedProcess:
    def __init__(self, name, arguments, files):
        self.name = name
        self.arguments = arguments
        self.files = files
        self.process = None
        self.last_files = self.file_versions()
        self.exit_reported = False

    def file_versions(self):
        versions = []
        for filename in self.files:
            try:
                version = (PROJECT / filename).stat()
                versions.append((version.st_mtime_ns, version.st_size))
            except FileNotFoundError:
                versions.append(None)
        return tuple(versions)

    def start(self):
        print(f"[{self.name}] Başlatılıyor.", flush=True)
        self.process = subprocess.Popen([sys.executable, *self.arguments], cwd=PROJECT)
        self.exit_reported = False

    def stop(self):
        if self.process is None or self.process.poll() is not None:
            return
        try:
            self.process.terminate()
        except ProcessLookupError:
            pass
        self.process.wait()

    def check(self):
        versions = self.file_versions()
        if versions != self.last_files:
            self.last_files = versions
            print(f"[{self.name}] Dosya değişti, yeniden başlatılıyor.", flush=True)
            self.stop()
            self.start()
        elif not self.exit_reported and (code := self.process.poll()) is not None:
            print(f"[{self.name}] Durdu (çıkış kodu {code}). "
                  "Dosya değişince yeniden başlatılacak.", flush=True)
            self.exit_reported = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True, help="Arduino seri portu")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV kamera indeksi")
    parser.add_argument("--ok-command", choices=("0", "1"), default="1")
    args = parser.parse_args()

    shared_files = ("inspection.py", "prototype.py", "config.json")
    processes = (
        WatchedProcess(
            "Canlı denetim",
            ["-u", "live_inspection.py", "--port", args.port, "--camera", str(args.camera),
             "--ok-command", args.ok_command],
            ("live_inspection.py", "outputs/live_restart.request", *shared_files),
        ),
        WatchedProcess(
            "Operatör ekranı",
            ["-m", "streamlit", "run", "app.py", "--server.fileWatcherType", "none"],
            ("app.py", "dashboard.css", "model_evaluation.py", "defect_types.py",
             "supersimplenet_types.py", *shared_files),
        ),
    )
    try:
        for process in processes:
            process.start()
        while True:
            sleep(CHECK_INTERVAL)
            for process in processes:
                process.check()
    except KeyboardInterrupt:
        print("\nİzleyici durduruluyor.", flush=True)
    finally:
        for process in processes:
            process.stop()


if __name__ == "__main__":
    main()
