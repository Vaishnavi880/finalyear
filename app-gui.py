from Detector import main_app
from create_classifier import train_classifer
from create_dataset import start_capture
from voice_dataset import record_voice_samples, NUM_CLIPS
from voice_classifier import train_voice_classifier
from voice_detector import recognize_voice, voice_profile_exists
import tkinter as tk
from tkinter import font as tkfont
from tkinter import messagebox, PhotoImage
import threading

names = set()

# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────

def _load_names():
    global names
    try:
        with open("nameslist.txt", "r") as f:
            for word in f.read().split():
                if word:
                    names.add(word)
    except FileNotFoundError:
        open("nameslist.txt", "w").close()


def _save_names():
    with open("nameslist.txt", "w") as f:
        f.write(" ".join(names))


# ─────────────────────────────────────────────
# Main App
# ─────────────────────────────────────────────

class MainUI(tk.Tk):

    def __init__(self, *args, **kwargs):
        tk.Tk.__init__(self, *args, **kwargs)
        _load_names()
        self.title_font = tkfont.Font(family='Helvetica', size=16, weight="bold")
        self.title("Face & Voice Recognizer")
        self.resizable(False, False)
        self.geometry("560x300")
        self.protocol("WM_DELETE_WINDOW", self.on_closing)
        self.active_name = None
        self.num_of_images = 0

        container = tk.Frame(self)
        container.grid(sticky="nsew")
        container.grid_rowconfigure(0, weight=1)
        container.grid_columnconfigure(0, weight=1)

        self.frames = {}
        for F in (StartPage, PageOne, PageTwo,
                  PageThree, PageFour,
                  VoiceCapturePage, VoiceCheckPage):
            page_name = F.__name__
            frame = F(parent=container, controller=self)
            self.frames[page_name] = frame
            frame.grid(row=0, column=0, sticky="nsew")

        self.show_frame("StartPage")

    def show_frame(self, page_name):
        self.frames[page_name].tkraise()

    def on_closing(self):
        if messagebox.askokcancel("Quit", "Are you sure?"):
            _save_names()
            self.destroy()


# ─────────────────────────────────────────────
# Start Page
# ─────────────────────────────────────────────

class StartPage(tk.Frame):

    def __init__(self, parent, controller):
        tk.Frame.__init__(self, parent)
        self.controller = controller

        render = PhotoImage(file='homepagepic.png')
        img = tk.Label(self, image=render)
        img.image = render
        img.grid(row=0, column=1, rowspan=5, sticky="nsew", padx=10)

        tk.Label(self, text="  Home Page  ",
                 font=controller.title_font, fg="#263942").grid(row=0, column=0, pady=(20, 10))

        btn_cfg = dict(fg="#ffffff", bg="#263942", width=20, ipady=4)
        tk.Button(self, text="Sign Up",
                  command=lambda: controller.show_frame("PageOne"),
                  **btn_cfg).grid(row=1, column=0, pady=5)

        tk.Button(self, text="Check In — Face",
                  command=lambda: controller.show_frame("PageTwo"),
                  **btn_cfg).grid(row=2, column=0, pady=5)

        tk.Button(self, text="Check In — Voice",
                  command=self._go_voice_check,
                  **btn_cfg).grid(row=3, column=0, pady=5)

        tk.Button(self, text="Quit", fg="#263942", bg="#ffffff", width=20, ipady=4,
                  command=self._quit).grid(row=4, column=0, pady=5)

    def _go_voice_check(self):
        self.controller.frames["PageTwo"].set_mode("voice")
        self.controller.show_frame("PageTwo")

    def _quit(self):
        if messagebox.askokcancel("Quit", "Are you sure?"):
            _save_names()
            self.controller.destroy()


# ─────────────────────────────────────────────
# Page One — Sign Up (enter name)
# ─────────────────────────────────────────────

class PageOne(tk.Frame):

    def __init__(self, parent, controller):
        tk.Frame.__init__(self, parent)
        self.controller = controller

        tk.Label(self, text="Enter your name",
                 fg="#263942", font='Helvetica 12 bold').grid(row=0, column=0, pady=15, padx=10)

        self.user_name = tk.Entry(self, borderwidth=3, bg="lightgrey",
                                  font='Helvetica 11', width=22)
        self.user_name.grid(row=0, column=1, pady=15, padx=10)

        btn_cfg = dict(fg="#ffffff", bg="#263942", ipady=4, ipadx=10, pady=8)
        tk.Button(self, text="Cancel",
                  command=lambda: controller.show_frame("StartPage"),
                  fg="#263942", bg="#ffffff", ipady=4, ipadx=10, pady=8).grid(row=1, column=0)
        tk.Button(self, text="Next", command=self._next, **btn_cfg).grid(row=1, column=1)
        tk.Button(self, text="Clear", command=self._clear, **btn_cfg).grid(row=1, column=2)

    def _next(self):
        name = self.user_name.get().strip()
        if not name:
            messagebox.showerror("Error", "Name cannot be empty!")
            return
        if name.lower() == "none":
            messagebox.showerror("Error", "Name cannot be 'None'")
            return
        if name in names:
            messagebox.showerror("Error", "User already exists!")
            return
        names.add(name)
        self.controller.active_name = name
        self.controller.frames["PageTwo"].refresh_names()
        self.controller.show_frame("PageThree")

    def _clear(self):
        self.user_name.delete(0, 'end')


# ─────────────────────────────────────────────
# Page Two — Select user (face or voice check)
# ─────────────────────────────────────────────

class PageTwo(tk.Frame):

    def __init__(self, parent, controller):
        tk.Frame.__init__(self, parent)
        self.controller = controller
        self._mode = "face"   # "face" or "voice"

        tk.Label(self, text="Select your username",
                 fg="#263942", font='Helvetica 12 bold').grid(
            row=0, column=0, columnspan=2, padx=10, pady=15)

        self.menuvar = tk.StringVar(self)
        self.dropdown = tk.OptionMenu(self, self.menuvar, *names if names else [""])
        self.dropdown.config(bg="lightgrey", width=18)
        self.dropdown["menu"].config(bg="lightgrey")
        self.dropdown.grid(row=1, column=0, columnspan=2, ipadx=8, padx=10, pady=10)

        btn_cfg = dict(fg="#ffffff", bg="#263942", ipady=4, ipadx=10, pady=8)
        tk.Button(self, text="Cancel",
                  command=lambda: controller.show_frame("StartPage"),
                  fg="#263942", bg="#ffffff", ipady=4, ipadx=10, pady=8).grid(row=2, column=0, padx=8)
        tk.Button(self, text="Next", command=self._next, **btn_cfg).grid(row=2, column=1, padx=8)

    def set_mode(self, mode):
        self._mode = mode

    def _next(self):
        selected = self.menuvar.get()
        if not selected or selected == "None":
            messagebox.showerror("Error", "Please select a user!")
            return
        self.controller.active_name = selected
        if self._mode == "voice":
            self.controller.show_frame("VoiceCheckPage")
        else:
            self.controller.show_frame("PageFour")

    def refresh_names(self):
        self.menuvar.set('')
        menu = self.dropdown["menu"]
        menu.delete(0, 'end')
        for name in sorted(names):
            menu.add_command(label=name,
                             command=tk._setit(self.menuvar, name))


# ─────────────────────────────────────────────
# Page Three — Face dataset capture + training
# ─────────────────────────────────────────────

class PageThree(tk.Frame):

    def __init__(self, parent, controller):
        tk.Frame.__init__(self, parent)
        self.controller = controller

        tk.Label(self, text="Step 1 of 2 — Face Setup",
                 font='Helvetica 13 bold', fg="#263942").grid(
            row=0, column=0, columnspan=2, sticky="ew", pady=(15, 5))

        self.status_label = tk.Label(self,
                                     text="Capture 300 photos of your face, then train.",
                                     font='Helvetica 10', fg="#555555")
        self.status_label.grid(row=1, column=0, columnspan=2, pady=5)

        btn_cfg = dict(fg="#ffffff", bg="#263942", ipadx=8, ipady=5, padx=10, pady=10)
        tk.Button(self, text="Capture Face Dataset",
                  command=self._capture, **btn_cfg).grid(row=2, column=0)
        tk.Button(self, text="Train Face Model",
                  command=self._train, **btn_cfg).grid(row=2, column=1)

        tk.Button(self, text="Next: Voice Setup →",
                  command=self._go_voice,
                  fg="#ffffff", bg="#1a7a4a", ipadx=8, ipady=5, padx=10, pady=10).grid(
            row=3, column=0, columnspan=2)

    def _capture(self):
        self.status_label.config(text="Camera opening… look straight at it.")
        self.update()
        x = start_capture(self.controller.active_name)
        self.controller.num_of_images = x
        self.status_label.config(text=f"Captured {x} images.")

    def _train(self):
        if self.controller.num_of_images < 300:
            messagebox.showerror("Error", "Capture at least 300 face images first!")
            return
        self.status_label.config(text="Training face model… please wait.")
        self.update()
        train_classifer(self.controller.active_name)
        self.status_label.config(text="Face model trained successfully!")
        messagebox.showinfo("Done", "Face model trained! Now set up your voice.")

    def _go_voice(self):
        self.controller.show_frame("VoiceCapturePage")


# ─────────────────────────────────────────────
# Voice Capture Page — record voice samples
# ─────────────────────────────────────────────

class VoiceCapturePage(tk.Frame):

    def __init__(self, parent, controller):
        tk.Frame.__init__(self, parent)
        self.controller = controller
        self._recording = False

        tk.Label(self, text="Step 2 of 2 — Voice Setup",
                 font='Helvetica 13 bold', fg="#263942").grid(
            row=0, column=0, columnspan=2, pady=(15, 5))

        tk.Label(self,
                 text=f"We will record {NUM_CLIPS} short voice clips (3 sec each).\n"
                      "Say your name or count aloud during each recording.",
                 font='Helvetica 10', fg="#555555", justify="center").grid(
            row=1, column=0, columnspan=2, pady=5)

        self.progress_label = tk.Label(self, text="Ready to record.",
                                       font='Helvetica 11 bold', fg="#263942")
        self.progress_label.grid(row=2, column=0, columnspan=2, pady=8)

        self.progress_bar = tk.Canvas(self, width=340, height=18,
                                      bg="#dddddd", highlightthickness=0)
        self.progress_bar.grid(row=3, column=0, columnspan=2, pady=5)
        self._bar_fill = self.progress_bar.create_rectangle(0, 0, 0, 18,
                                                             fill="#263942", width=0)

        btn_cfg = dict(fg="#ffffff", bg="#263942", ipadx=10, ipady=5, padx=8, pady=10)
        self.record_btn = tk.Button(self, text="Start Voice Recording",
                                    command=self._start_recording, **btn_cfg)
        self.record_btn.grid(row=4, column=0)

        tk.Button(self, text="Skip (no voice)",
                  command=self._skip,
                  fg="#888888", bg="#f0f0f0", ipadx=10, ipady=5, padx=8, pady=10).grid(row=4, column=1)

        self.train_btn = tk.Button(self, text="Train Voice Model",
                                   command=self._train,
                                   fg="#ffffff", bg="#1a7a4a",
                                   ipadx=10, ipady=5, pady=10, state=tk.DISABLED)
        self.train_btn.grid(row=5, column=0, columnspan=2)

    def _update_progress(self, i, total):
        self.progress_label.config(text=f"Recording clip {i + 1} of {total}… speak now!")
        fill_width = int(340 * (i / total))
        self.progress_bar.coords(self._bar_fill, 0, 0, fill_width, 18)
        self.update()

    def _start_recording(self):
        if self._recording:
            return
        self._recording = True
        self.record_btn.config(state=tk.DISABLED, text="Recording…")
        self.update()

        def run():
            record_voice_samples(self.controller.active_name, self._update_progress)
            self.after(0, self._recording_done)

        threading.Thread(target=run, daemon=True).start()

    def _recording_done(self):
        self._recording = False
        self.progress_label.config(text=f"All {NUM_CLIPS} clips recorded!")
        self.progress_bar.coords(self._bar_fill, 0, 0, 340, 18)
        self.record_btn.config(state=tk.NORMAL, text="Re-record")
        self.train_btn.config(state=tk.NORMAL)

    def _train(self):
        self.progress_label.config(text="Building voice model… please wait.")
        self.update()
        try:
            train_voice_classifier(self.controller.active_name)
            messagebox.showinfo("Done", "Voice model trained! You're all set.")
            _save_names()
            self.controller.show_frame("StartPage")
        except Exception as e:
            messagebox.showerror("Error", f"Voice training failed:\n{e}")
            self.progress_label.config(text="Training failed. Please re-record.")

    def _skip(self):
        _save_names()
        self.controller.show_frame("StartPage")


# ─────────────────────────────────────────────
# Page Four — Face Recognition
# ─────────────────────────────────────────────

class PageFour(tk.Frame):

    def __init__(self, parent, controller):
        tk.Frame.__init__(self, parent)
        self.controller = controller

        tk.Label(self, text="Face Recognition",
                 font='Helvetica 16 bold', fg="#263942").grid(
            row=0, column=0, columnspan=2, pady=(20, 10))

        tk.Label(self,
                 text="Your webcam will open for 5 seconds.\nLook straight at the camera.",
                 font='Helvetica 10', fg="#555555", justify="center").grid(
            row=1, column=0, columnspan=2, pady=5)

        btn_cfg = dict(fg="#ffffff", bg="#263942", ipadx=10, ipady=6, padx=10, pady=10)
        tk.Button(self, text="Start Face Recognition",
                  command=self._run_face, **btn_cfg).grid(row=2, column=0)

        tk.Button(self, text="Home",
                  command=lambda: controller.show_frame("StartPage"),
                  fg="#263942", bg="#f0f0f0", ipadx=10, ipady=6, padx=10, pady=10).grid(row=2, column=1)

    def _run_face(self):
        main_app(self.controller.active_name)


# ─────────────────────────────────────────────
# Voice Check Page — live voice recognition
# ─────────────────────────────────────────────

class VoiceCheckPage(tk.Frame):

    def __init__(self, parent, controller):
        tk.Frame.__init__(self, parent)
        self.controller = controller
        self._running = False

        tk.Label(self, text="Voice Recognition",
                 font='Helvetica 16 bold', fg="#263942").grid(
            row=0, column=0, columnspan=2, pady=(20, 8))

        tk.Label(self,
                 text="Press the button, then speak for 4 seconds\n"
                      "(say your name or count aloud).",
                 font='Helvetica 10', fg="#555555", justify="center").grid(
            row=1, column=0, columnspan=2, pady=5)

        self.status_label = tk.Label(self, text="",
                                     font='Helvetica 12 bold', fg="#263942")
        self.status_label.grid(row=2, column=0, columnspan=2, pady=8)

        self.listen_btn = tk.Button(self, text="Start Listening",
                                    command=self._run_voice,
                                    fg="#ffffff", bg="#263942",
                                    ipadx=14, ipady=7, padx=10, pady=10)
        self.listen_btn.grid(row=3, column=0)

        tk.Button(self, text="Home",
                  command=lambda: controller.show_frame("StartPage"),
                  fg="#263942", bg="#f0f0f0",
                  ipadx=14, ipady=7, padx=10, pady=10).grid(row=3, column=1)

    def _run_voice(self):
        if self._running:
            return

        name = self.controller.active_name
        if not voice_profile_exists(name):
            messagebox.showerror(
                "No Voice Profile",
                f"No voice profile found for '{name}'.\n"
                "Please sign up and complete voice setup first.")
            return

        self._running = True
        self.listen_btn.config(state=tk.DISABLED, text="Listening…")
        self.status_label.config(text="Recording… speak now!", fg="#1a7a4a")
        self.update()

        def run():
            matched, confidence = recognize_voice(name)
            self.after(0, lambda: self._show_result(matched, confidence))

        threading.Thread(target=run, daemon=True).start()

    def _show_result(self, matched, confidence):
        self._running = False
        self.listen_btn.config(state=tk.NORMAL, text="Start Listening")
        if matched:
            self.status_label.config(
                text=f"Recognised: {self.controller.active_name.upper()}  ({confidence}%)",
                fg="#1a7a4a")
            messagebox.showinfo("Check-In Successful",
                                f"Welcome, {self.controller.active_name}!\n"
                                f"Voice confidence: {confidence}%")
        else:
            self.status_label.config(
                text=f"Voice not recognised.  ({confidence}%)",
                fg="#cc0000")
            messagebox.showerror("Access Denied",
                                 f"Voice did not match profile for '{self.controller.active_name}'.\n"
                                 f"Confidence: {confidence}%\nPlease try again.")


# ─────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────

app = MainUI()
try:
    app.iconphoto(True, tk.PhotoImage(file='icon.ico'))
except Exception:
    pass  # icon is optional
app.mainloop()
