import os
import sys
import queue
import threading
import subprocess
from pathlib import Path
from tkinter import Tk, StringVar, ttk, messagebox
from tkinter.scrolledtext import ScrolledText

try:
    import yt_dlp
except ImportError:
    yt_dlp = None


APP_DIR = Path(__file__).resolve().parent
DOWNLOAD_DIR = APP_DIR / "downloads"
DOWNLOAD_DIR.mkdir(exist_ok=True)


class YouTubeMP3App:
    def __init__(self, root):
        self.root = root
        self.root.title("Conversor YouTube para MP3")
        self.root.geometry("650x490")
        self.root.minsize(570, 440)

        self.events = queue.Queue()
        self.worker = None
        self.url_var = StringVar()
        self.quality_var = StringVar(value="192")
        self.status_var = StringVar(value="Pronto para converter.")
        self.progress_var = __import__("tkinter").DoubleVar(value=0)

        self._build_ui()
        self.root.after(100, self._process_events)

    def _build_ui(self):
        style = ttk.Style()
        try:
            style.theme_use("vista" if sys.platform == "win32" else "clam")
        except Exception:
            pass

        main = ttk.Frame(self.root, padding=22)
        main.pack(fill="both", expand=True)

        ttk.Label(
            main, text="Conversor YouTube para MP3",
            font=("Segoe UI", 19, "bold")
        ).pack(anchor="w")

        ttk.Label(
            main,
            text="Cole um link de vídeo que você tenha autorização para baixar.",
            font=("Segoe UI", 9)
        ).pack(anchor="w", pady=(5, 18))

        ttk.Label(main, text="Link do YouTube").pack(anchor="w")
        self.url_entry = ttk.Entry(main, textvariable=self.url_var, font=("Segoe UI", 10))
        self.url_entry.pack(fill="x", pady=(5, 14))
        self.url_entry.focus_set()

        options = ttk.Frame(main)
        options.pack(fill="x", pady=(0, 16))
        ttk.Label(options, text="Qualidade do MP3:").pack(side="left")
        self.quality_box = ttk.Combobox(
            options, textvariable=self.quality_var,
            values=("128", "192", "256", "320"),
            state="readonly", width=9
        )
        self.quality_box.pack(side="left", padx=(10, 0))
        ttk.Label(options, text="kbps").pack(side="left", padx=(5, 0))

        self.convert_button = ttk.Button(
            main, text="Converter para MP3", command=self.start_conversion
        )
        self.convert_button.pack(fill="x", ipady=7)

        ttk.Label(main, text="Progresso").pack(anchor="w", pady=(20, 6))
        self.progress = ttk.Progressbar(
            main, variable=self.progress_var, maximum=100, mode="determinate"
        )
        self.progress.pack(fill="x")

        self.status_label = ttk.Label(
            main, textvariable=self.status_var, wraplength=590
        )
        self.status_label.pack(anchor="w", pady=(8, 12))

        ttk.Label(main, text="Detalhes").pack(anchor="w")
        self.log = ScrolledText(main, height=8, state="disabled", font=("Consolas", 9))
        self.log.pack(fill="both", expand=True, pady=(5, 12))

        bottom = ttk.Frame(main)
        bottom.pack(fill="x")
        self.open_button = ttk.Button(
            bottom, text="Abrir pasta de MP3", command=self.open_download_folder
        )
        self.open_button.pack(side="left")
        ttk.Button(bottom, text="Limpar", command=self.clear_log).pack(side="right")

    def add_log(self, message):
        self.log.configure(state="normal")
        self.log.insert("end", message + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def clear_log(self):
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")

    def open_download_folder(self):
        DOWNLOAD_DIR.mkdir(exist_ok=True)
        try:
            if sys.platform == "win32":
                os.startfile(str(DOWNLOAD_DIR))
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(DOWNLOAD_DIR)])
            else:
                subprocess.Popen(["xdg-open", str(DOWNLOAD_DIR)])
        except Exception as exc:
            messagebox.showerror("Erro", f"Não foi possível abrir a pasta:\n{exc}")

    def start_conversion(self):
        url = self.url_var.get().strip()
        if not url:
            messagebox.showwarning("Link necessário", "Cole o link do vídeo do YouTube.")
            return
        if not url.startswith(("https://", "http://")):
            messagebox.showwarning("Link inválido", "Informe um endereço iniciado por http:// ou https://.")
            return
        if yt_dlp is None:
            messagebox.showerror(
                "Dependência ausente",
                "O yt-dlp não está instalado.\n\nExecute o arquivo instalar.bat nesta pasta."
            )
            return
        if self.worker and self.worker.is_alive():
            return

        self.progress_var.set(0)
        self.status_var.set("Preparando download...")
        self.convert_button.configure(state="disabled")
        self.quality_box.configure(state="disabled")
        self.add_log("Iniciando: " + url)
        self.worker = threading.Thread(
            target=self._download_worker,
            args=(url, self.quality_var.get()),
            daemon=True
        )
        self.worker.start()

    def _download_worker(self, url, quality):
        def progress_hook(data):
            status = data.get("status")
            if status == "downloading":
                total = data.get("total_bytes") or data.get("total_bytes_estimate")
                downloaded = data.get("downloaded_bytes", 0)
                percent = (downloaded / total * 100) if total else 0
                speed = data.get("_speed_str", "")
                eta = data.get("_eta_str", "")
                self.events.put(("progress", percent, f"Baixando áudio... {percent:.1f}% | {speed} | restante: {eta}"))
            elif status == "finished":
                self.events.put(("progress", 100, "Download concluído. Convertendo para MP3..."))

        options = {
            "format": "bestaudio/best",
            "outtmpl": str(DOWNLOAD_DIR / "%(title).180B [%(id)s].%(ext)s"),
            "noplaylist": True,
            "quiet": True,
            "no_warnings": False,
            "progress_hooks": [progress_hook],
            "postprocessors": [{
                "key": "FFmpegExtractAudio",
                "preferredcodec": "mp3",
                "preferredquality": quality,
            }],
            "postprocessor_hooks": [
                lambda data: self.events.put(("log", f"Etapa de pós-processamento: {data.get('status', 'em andamento')}"))
            ],
        }

        try:
            DOWNLOAD_DIR.mkdir(exist_ok=True)
            with yt_dlp.YoutubeDL(options) as ydl:
                ydl.download([url])
            self.events.put(("done", True, f"Concluído! O MP3 foi salvo em:\n{DOWNLOAD_DIR}"))
        except Exception as exc:
            self.events.put(("done", False, str(exc)))

    def _process_events(self):
        try:
            while True:
                event = self.events.get_nowait()
                kind = event[0]
                if kind == "progress":
                    _, value, status = event
                    self.progress_var.set(max(0, min(100, value)))
                    self.status_var.set(status)
                elif kind == "log":
                    self.add_log(event[1])
                elif kind == "done":
                    _, success, detail = event
                    self.convert_button.configure(state="normal")
                    self.quality_box.configure(state="readonly")
                    if success:
                        self.progress_var.set(100)
                        self.status_var.set("Conversão finalizada com sucesso.")
                        self.add_log(detail)
                        messagebox.showinfo("Finalizado", detail)
                    else:
                        self.status_var.set("Não foi possível concluir a conversão.")
                        self.add_log("ERRO: " + detail)
                        messagebox.showerror("Falha na conversão", detail)
        except queue.Empty:
            pass
        self.root.after(100, self._process_events)


def main():
    root = Tk()
    YouTubeMP3App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
