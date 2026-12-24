"""Passive Hearthstone advice from Power.log and a local decision backend."""

import ctypes
import json
import queue
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog

if __package__:
    from .decision_client import DecisionClient, extract_winrate
    from .hs_config import ensure_log_config, find_latest_power_log, find_latest_session_dir, find_logs_root
    from .menu_tracker import MenuLogTracker
    from .power_log_parser import PowerLogTracker
    from .profiles import DEFAULT_GLOBAL_CONFIG, list_profiles, resolve_profile_config
else:
    from decision_client import DecisionClient, extract_winrate
    from hs_config import ensure_log_config, find_latest_power_log, find_latest_session_dir, find_logs_root
    from menu_tracker import MenuLogTracker
    from power_log_parser import PowerLogTracker
    from profiles import DEFAULT_GLOBAL_CONFIG, list_profiles, resolve_profile_config


APP_DIR = Path(__file__).resolve().parent
CONFIG_PATH = APP_DIR / "config.json"
EXAMPLE_CONFIG_PATH = APP_DIR / "config.example.json"
TRACE_LOG_PATH = APP_DIR / "advisor_trace.log"
_TRACE_LOCK = threading.Lock()
_TRACE_EVENTS = frozenset({
    "overlay_started", "overlay_closed", "log_config_ready", "log_config_error",
    "log_opened", "log_unavailable", "log_parse_error", "session_changed",
    "match_started", "match_ended", "model_ready", "model_missing", "model_error",
    "request_error", "winrate_error", "replay_error", "config_save_error", "hotkey_error",
})
_UI_CONFIG_KEYS = ("active_profile", "logs_root", "alpha", "x", "y")
UI_FONT = "PingFang SC" if sys.platform == "darwin" else "Microsoft YaHei UI"
ICON_FONT = "Helvetica Neue" if sys.platform == "darwin" else "Segoe UI"


def _trace(event):
    # Fixed event names only. Never write paths, log lines, payloads, or exception text.
    if event not in _TRACE_EVENTS:
        return
    try:
        with _TRACE_LOCK:
            if TRACE_LOG_PATH.exists() and TRACE_LOG_PATH.stat().st_size >= 64_000:
                TRACE_LOG_PATH.unlink()
            with TRACE_LOG_PATH.open("a", encoding="utf-8") as stream:
                stream.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {event}\n")
    except OSError:
        pass


def _read_config(path):
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def load_config():
    raw = _read_config(CONFIG_PATH)
    if raw is None:
        raw = _read_config(EXAMPLE_CONFIG_PATH) or {}
    cfg = {**DEFAULT_GLOBAL_CONFIG, **raw}
    if "active_profile" not in raw and not cfg.get("profiles"):
        cfg["active_profile"] = cfg.get("deck_name")
    cfg["active_profile"], _ = resolve_profile_config(cfg)
    return cfg


def load_card_names():
    return _read_config(APP_DIR / "card_names_zh.json") or {}


def save_config(cfg):
    """Keep external profile edits when persisting overlay settings."""
    disk = _read_config(CONFIG_PATH)
    if disk is None:
        disk = dict(cfg)
    disk.update({key: cfg[key] for key in _UI_CONFIG_KEYS if key in cfg})
    CONFIG_PATH.write_text(json.dumps(disk, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def enable_dpi_awareness():
    if sys.platform != "win32":
        return
    try:
        set_context = ctypes.windll.user32.SetProcessDpiAwarenessContext
        set_context.argtypes = (ctypes.c_void_p,)
        set_context.restype = ctypes.c_int
        if set_context(-4):  # Per-monitor DPI awareness v2
            return
    except (AttributeError, OSError):
        pass
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except (AttributeError, OSError):
        pass


def _macos_overlay():
    if __package__:
        from . import macos_overlay
    else:
        import macos_overlay
    return macos_overlay


def _deck_code(profile):
    return (profile.get("custom_deck_code") or profile.get("deck_code") or "").strip()



CLASS_NAMES_ZH = {
    "DEATHKNIGHT": "死亡骑士",
    "DEMONHUNTER": "恶魔猎手",
    "DRUID": "德鲁伊",
    "HUNTER": "猎人",
    "MAGE": "法师",
    "PALADIN": "圣骑士",
    "PRIEST": "牧师",
    "ROGUE": "潜行者",
    "SHAMAN": "萨满祭司",
    "WARLOCK": "术士",
    "WARRIOR": "战士",
}


class AdvisorOverlayApp:
    _PROFILE_DISMISS_TAG = "AdvisorProfileDismiss"

    def __init__(self):
        self.cfg = load_config()
        self.active_profile, self.profile = resolve_profile_config(self.cfg)
        self.names = load_card_names()
        self.ui_queue = queue.Queue()
        self.tracker_lock = threading.Lock()
        self.request_lock = threading.Lock()
        self.tracker = self._new_tracker(self.profile)
        self.menu_tracker = MenuLogTracker()
        self.boot_gen = 0
        self.daemon = None
        self.boot_error = None
        self.model_ready = False
        self.running = True
        self.visible = True
        self.click_through = False
        self.current_log_path = None
        self.last_winrate = None
        self.req_seq = 0
        self.last_scheduled_sig = None
        self.turn_eval_count = 0
        self.last_eval_turn = -1
        self.drag_offset = (0, 0)
        self._build_ui()
        self._start_background_threads()

    @staticmethod
    def _new_tracker(profile):
        return PowerLogTracker(
            deck_name=profile["deck_name"],
            own_deck_cards=profile.get("own_deck_cards", []),
            deck_code=_deck_code(profile),
        )

    def _active_cfg(self):
        return getattr(self, "profile", None) or getattr(self, "cfg", None) or {}

    def _save_settings(self):
        try:
            save_config(self.cfg)
        except OSError:
            _trace("config_save_error")
            self.footer_var.set("无法保存浮窗设置")

    def _cname(self, cid):
        if not cid:
            return ""
        return self.tracker.live_names.get(cid) or self.names.get(cid, cid)

    def _fmt_step(self, step):
        t = step.get("type", "")
        src = self._cname(step.get("source", ""))
        tgt = self._cname(step.get("target", ""))
        if t == "END_TURN":
            return "结束回合"
        if t == "PLAY_CARD":
            return f"打出【{src}】" + (f" → {tgt}" if tgt else "")
        if t == "PREPARE_CARD":
            return f"预备【{src}】"
        if t == "TRADE_CARD":
            return f"交易【{src}】"
        if t == "MINION_ATTACK":
            return f"【{src}】攻击 → {tgt}"
        if t == "HERO_ATTACK":
            return f"英雄攻击 → {tgt}"
        if t == "HERO_POWER":
            return "英雄技能" + (f" → {tgt}" if tgt else "")
        if t == "ACTIVATE_LOCATION":
            return f"激活地标【{src}】" + (f" → {tgt}" if tgt else "")
        if t == "ACTIVATE_OLD_GOD":
            ab = self._cname(step.get("ability", "")) if step.get("ability") else ""
            ab_txt = f" · {ab}" if ab else ""
            return f"激活古神【{src}】{ab_txt}" + (f" → {tgt}" if tgt else "")
        if t == "CHOOSE":
            return "发现 / 抉择（弹出选项后自动推荐）"
        return f"{t} {src}" + (f" → {tgt}" if tgt else "")

    def _build_ui(self):
        deck_label = self._active_cfg().get("deck_name", "防战")
        self.root = tk.Tk()
        self.root.title(f"{deck_label}助手")
        self.root.protocol("WM_DELETE_WINDOW", self._quit)
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        alpha = min(1.0, max(0.25, float(self.cfg["alpha"])))
        self.root.attributes("-alpha", alpha)
        self.root.configure(bg="#141722")
        self.root.geometry(f"400x440+{int(self.cfg.get('x', 20))}+{int(self.cfg.get('y', 60))}")

        # Outer border frame
        outer = tk.Frame(self.root, bg="#2c3550", padx=1, pady=1)
        outer.pack(fill=tk.BOTH, expand=True)
        body = tk.Frame(outer, bg="#141722", padx=10, pady=8)
        body.pack(fill=tk.BOTH, expand=True)

        # Draggable header bar
        hdr = tk.Frame(body, bg="#1b2030", padx=6, pady=5, cursor="fleur")
        hdr.pack(fill=tk.X)
        hdr.bind("<Button-1>", self._start_drag)
        hdr.bind("<B1-Motion>", self._do_drag)

        self.dot = tk.Label(hdr, text="●", fg="#f5b041", bg="#1b2030", font=(UI_FONT, 10, "bold"))
        self.dot.pack(side=tk.LEFT)
        self.dot.bind("<Button-1>", self._start_drag)
        self.dot.bind("<B1-Motion>", self._do_drag)
        close_btn = self._make_btn(hdr, "✕", self._quit, bg="#1b2030", fg="#9aa4bf",
                                   active_bg="#c0392b", padx=5, pady=1, font=(ICON_FONT, 9))
        close_btn.pack(side=tk.RIGHT)
        self.title_lbl = tk.Label(hdr, text=f" {deck_label} 助手", fg="#e8ecf5", bg="#1b2030",
                                  font=(UI_FONT, 9, "bold"))
        self.title_lbl.pack(side=tk.LEFT)
        self.title_lbl.bind("<Button-1>", self._start_drag)
        self.title_lbl.bind("<B1-Motion>", self._do_drag)

        # Control toolbar
        bar = tk.Frame(body, bg="#141722", pady=5)
        bar.pack(fill=tk.X)
        self.profile_menu = tk.Menu(
            self.root,
            tearoff=0,
            bg="#1b2030",
            fg="#e8ecf5",
            activebackground="#344061",
            activeforeground="#ffd166",
            font=(UI_FONT, 8),
        )
        if sys.platform == "darwin":
            self.profile_popup = None
            self.profile_btn = self._make_btn(
                bar,
                f"{self.active_profile} ▾",
                self._toggle_profile_popup,
                bg="#2b3654",
                fg="#ffd166",
                active_bg="#3a4870",
                padx=7,
                pady=3,
                font=(UI_FONT, 8, "bold"),
            )
        else:
            self.profile_btn = tk.Menubutton(
                bar,
                text=f"{self.active_profile} ▾",
                direction="below",
                bg="#2b3654",
                fg="#ffd166",
                activebackground="#3a4870",
                activeforeground="#ffd166",
                bd=0,
                padx=6,
                pady=3,
                font=(UI_FONT, 8, "bold"),
            )
            self.profile_btn.configure(menu=self.profile_menu)
        self._rebuild_profile_menu()
        self.profile_btn.pack(side=tk.LEFT, padx=(0, 4))

        self._make_btn(bar, "分析", self._manual_advise).pack(side=tk.LEFT, padx=(0, 4))
        self._make_btn(bar, "胜率", self._manual_winrate).pack(side=tk.LEFT, padx=(0, 4))
        self._make_btn(bar, "日志目录", self._pick_logs_dir).pack(side=tk.LEFT, padx=(0, 4))
        self._make_btn(bar, "回放", self._replay_file).pack(side=tk.LEFT, padx=(0, 4))
        self.lock_btn = self._make_btn(bar, "穿透:关", self.toggle_click_through)
        if sys.platform not in ("win32", "darwin"):
            self.lock_btn.configure(state=tk.DISABLED)
        self.lock_btn.pack(side=tk.RIGHT)

        # Opponent inference pill
        self.post_var = tk.StringVar(value="等待炉石对局")
        self.post_lbl = tk.Label(body, textvariable=self.post_var, fg="#8ecae6", bg="#1a2234",
                                 anchor="w", justify="left", padx=8, pady=4, wraplength=330,
                                 font=(UI_FONT, 9))
        self.post_lbl.pack(fill=tk.X, pady=(2, 2))

        self.winrate_var = tk.StringVar(value="预估胜率：--")
        self.winrate_lbl = tk.Label(body, textvariable=self.winrate_var, fg="#9fb3c8", bg="#14212e",
                                    anchor="w", padx=8, pady=3, font=(UI_FONT, 9))
        self.winrate_lbl.pack(fill=tk.X, pady=(0, 6))

        # Lethal / Warning banner (hidden unless needed)
        self.banner_var = tk.StringVar(value="")
        self.banner_lbl = tk.Label(body, textvariable=self.banner_var, fg="white", bg="#c0392b",
                                   anchor="w", justify="left", padx=8, pady=4, wraplength=330,
                                   font=(UI_FONT, 9, "bold"))

        # Main advice text box
        self.text = tk.Text(body, bg="#181d2b", fg="#f0f4ff", insertbackground="white",
                            bd=0, padx=8, pady=8, wrap=tk.WORD, state=tk.DISABLED,
                            font=(UI_FONT, 10))
        self.text.pack(fill=tk.BOTH, expand=True)
        self.text.tag_configure("heading", foreground="#ffd166", font=(UI_FONT, 10, "bold"))
        self.text.tag_configure("next_step", foreground="#06d6a0", font=(UI_FONT, 12, "bold"))
        self.text.tag_configure("meta", foreground="#8ecae6", font=(UI_FONT, 8))
        self.text.tag_configure("step", foreground="#f8fafc", font=(UI_FONT, 10, "bold"))
        self.text.tag_configure("alt", foreground="#9fb3c8", font=(UI_FONT, 9))
        self.text.tag_configure("badge", foreground="#06d6a0", font=(UI_FONT, 9, "bold"))
        self.text.tag_configure("warn", foreground="#ffb703", font=(UI_FONT, 8))

        footer = tk.Frame(body, bg="#141722")
        footer.pack(fill=tk.X, pady=(6, 0))
        alpha_scale = tk.Scale(footer, orient=tk.HORIZONTAL, from_=0.25, to=1.0, resolution=0.01,
                               length=65, sliderlength=12, showvalue=False, bd=0,
                               highlightthickness=0, bg="#141722", troughcolor="#2c3550")
        alpha_scale.set(alpha)
        alpha_scale.configure(command=self._set_alpha)
        alpha_scale.pack(side=tk.RIGHT)
        tk.Label(footer, text="透明度", fg="#9aa4bf", bg="#141722",
                 font=(UI_FONT, 8)).pack(side=tk.RIGHT, padx=3)
        self.footer_var = tk.StringVar(value="正在启动 AI 引擎…")
        tk.Label(footer, textvariable=self.footer_var, fg="#9fb3c8", bg="#141722",
                 anchor="w", font=(UI_FONT, 8)).pack(side=tk.LEFT, fill=tk.X, expand=True)

        self.root.after(80, self._poll_ui_queue)
        if sys.platform == "darwin":
            self.root.bind_class(self._PROFILE_DISMISS_TAG, "<ButtonPress>", self._dismiss_profile_popup_on_click)
            self.root.bind_class(self._PROFILE_DISMISS_TAG, "<Escape>", self._close_profile_popup)
            self._add_profile_dismiss_bindtag(self.root)
            self.root.after(120, self._configure_macos_window)
            self.root.after(600, self._configure_macos_window)

    def _make_btn(self, parent, text, command, *, bg="#232b40", fg="#dce3f2",
                  active_bg="#344061", padx=6, pady=3, font=None, width=None):
        f = font or (UI_FONT, 8)
        if sys.platform == "darwin":
            kwargs = dict(text=text, bg=bg, fg=fg, padx=padx, pady=pady, font=f, cursor="hand2")
            if width is not None:
                kwargs["width"] = width
            lbl = tk.Label(parent, **kwargs)
            lbl.bind("<Button-1>", lambda _e: command())
            return lbl
        kwargs = dict(text=text, command=command, bg=bg, fg=fg, bd=0, padx=padx, pady=pady,
                      activebackground=active_bg, activeforeground="white", font=f)
        if width is not None:
            kwargs["width"] = width
        return tk.Button(parent, **kwargs)

    def _toggle_profile_popup(self):
        if sys.platform != "darwin":
            return
        if self.profile_popup is not None:
            self._close_profile_popup()
            return
        self._popup_profile_menu()

    def _popup_profile_menu(self):
        bg = "#1b2030"
        popup = self.profile_popup = tk.Frame(
            self.root, name="profile_popup", bg=bg, highlightbackground="#3a4870",
            highlightcolor="#3a4870", highlightthickness=1,
        )
        canvas = tk.Canvas(popup, bg=bg, bd=0, highlightthickness=0)
        rows = tk.Frame(canvas, bg=bg)
        rows_window = canvas.create_window(0, 0, window=rows, anchor="nw")
        for name, label in self._profile_menu_entries():
            row_bg, row_fg = ("#2b3654", "#ffd166") if name == self.active_profile else (bg, "#e8ecf5")
            row = tk.Label(rows, text=label, bg=row_bg, fg=row_fg, anchor="w",
                           cursor="hand2", padx=8, pady=3, font=(UI_FONT, 9))
            row.pack(fill=tk.X)
            row.bind("<Enter>", lambda _e, w=row: w.configure(bg="#344061", fg="#ffd166"))
            row.bind("<Leave>", lambda _e, w=row, b=row_bg, f=row_fg: w.configure(bg=b, fg=f))
            row.bind("<Button-1>", lambda _e, n=name: self._select_profile_from_popup(n))

        self.root.update_idletasks()
        btn = self.profile_btn
        root_width, root_height = self.root.winfo_width(), self.root.winfo_height()
        y = btn.winfo_rooty() - self.root.winfo_rooty() + btn.winfo_height()
        y = max(0, min(y, root_height - 3))
        rows_height = rows.winfo_reqheight()
        height = min(rows_height + 2, root_height - y)
        scrollbar_width = 0
        if rows_height + 2 > height:
            scrollbar = tk.Scrollbar(popup, orient=tk.VERTICAL, command=canvas.yview)
            scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
            scrollbar_width = scrollbar.winfo_reqwidth()
            canvas.configure(yscrollcommand=scrollbar.set)

            def scroll_rows(event):
                if event.delta:
                    canvas.yview_scroll(-1 if event.delta > 0 else 1, "units")
                return "break"

            for widget in (popup, canvas, rows, scrollbar, *rows.winfo_children()):
                widget.bind("<MouseWheel>", scroll_rows)

        width = min(root_width, max(btn.winfo_width(), rows.winfo_reqwidth() + scrollbar_width + 2))
        x = max(0, min(btn.winfo_rootx() - self.root.winfo_rootx(), root_width - width))
        content_width = max(1, width - scrollbar_width - 2)
        canvas.itemconfigure(rows_window, width=content_width)
        canvas.configure(scrollregion=(0, 0, content_width, rows_height))
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self._add_profile_dismiss_bindtag(popup)
        popup.place(x=x, y=y, width=width, height=height)
        popup.lift()
        if self.root.focus_get() is None:
            self.root.focus_set()

    def _add_profile_dismiss_bindtag(self, widget):
        # Run before widget and class bindings, which can open a dialog or stop dispatch.
        widget.bindtags((self._PROFILE_DISMISS_TAG, *widget.bindtags()))
        for child in widget.winfo_children():
            self._add_profile_dismiss_bindtag(child)

    def _dismiss_profile_popup_on_click(self, event):
        popup = self.profile_popup
        if popup is None:
            return
        widget = event.widget
        while widget is not None and widget is not self.root:
            if widget is popup or widget is self.profile_btn:
                return
            widget = getattr(widget, "master", None)
        self._close_profile_popup()

    def _close_profile_popup(self, _event=None):
        popup = getattr(self, "profile_popup", None)
        if popup is not None:
            self.profile_popup = None
            popup.destroy()

    def _select_profile_from_popup(self, name):
        self._close_profile_popup()
        self.switch_profile(name)


    def toggle_visible(self):
        self.visible = not self.visible
        if self.visible:
            self.root.deiconify()
            self.root.attributes("-topmost", True)
            if sys.platform == "darwin":
                self.root.after(50, self._configure_macos_window)
        else:
            self._close_profile_popup()
            self.root.withdraw()

    def _profile_menu_entries(self):
        for name in list_profiles(self.cfg):
            _, pcfg = resolve_profile_config(self.cfg, name)
            has_model = bool((pcfg.get("model") or "").strip())
            prefix = "✓ " if name == self.active_profile else "   "
            suffix = "" if has_model else " (待配置模型)"
            yield name, f"{prefix}{name}{suffix}"

    def _rebuild_profile_menu(self):
        self._close_profile_popup()
        menu = getattr(self, "profile_menu", None)
        if menu is None:
            return
        menu.delete(0, tk.END)
        for name, label in self._profile_menu_entries():
            menu.add_command(
                label=label,
                command=lambda n=name: self.switch_profile(n),
            )

    def _configure_macos_window(self):
        if sys.platform == "darwin":
            helper = _macos_overlay()
            helper.configure_macos_overlay_window()
            if self.click_through:
                helper.set_macos_overlay_passthrough(True)

    def _set_alpha(self, value):
        self.cfg["alpha"] = float(value)
        self.root.attributes("-alpha", self.cfg["alpha"])

    def _start_drag(self, event):
        self._close_profile_popup()
        self.drag_offset = (event.x_root - self.root.winfo_x(), event.y_root - self.root.winfo_y())

    def _do_drag(self, event):
        x = event.x_root - self.drag_offset[0]
        y = event.y_root - self.drag_offset[1]
        self.root.geometry(f"+{x}+{y}")
        self.cfg["x"], self.cfg["y"] = x, y

    def toggle_click_through(self):
        enabled = not self.click_through
        if sys.platform == "win32":
            from ctypes import wintypes

            self.root.update_idletasks()
            user32 = ctypes.windll.user32
            user32.GetParent.argtypes = (wintypes.HWND,)
            user32.GetParent.restype = wintypes.HWND
            user32.GetWindowLongW.argtypes = (wintypes.HWND, ctypes.c_int)
            user32.GetWindowLongW.restype = ctypes.c_long
            user32.SetWindowLongW.argtypes = (wintypes.HWND, ctypes.c_int, ctypes.c_long)
            user32.SetWindowLongW.restype = ctypes.c_long
            window = self.root.winfo_id()
            hwnd = user32.GetParent(window) or window
            style = user32.GetWindowLongW(hwnd, -20)
            style = (style | 0x00080020) if enabled else (style & ~0x00000020)
            user32.SetWindowLongW(hwnd, -20, style)
        elif sys.platform == "darwin":
            if _macos_overlay().set_macos_overlay_passthrough(enabled) is False:
                self.footer_var.set("无法切换鼠标穿透")
                return
        else:
            return
        self.click_through = enabled
        self.lock_btn.configure(text="穿透:开" if enabled else "穿透:关",
                                bg="#0f766e" if enabled else "#232b40")

    def _hotkey_loop(self):
        try:
            if sys.platform == "win32":
                read_key = ctypes.windll.user32.GetAsyncKeyState
                read_key.argtypes = (ctypes.c_int,)
                read_key.restype = ctypes.c_short
                keys = {0x77: "F8", 0x78: "F9"}

                def is_down(code):
                    return bool(read_key(code) & 0x8000)
            elif sys.platform == "darwin":
                helper = _macos_overlay()
                keys = {helper.MAC_VK_F8: "F8", helper.MAC_VK_F9: "F9"}
                is_down = helper.macos_key_down
            else:
                return

            previous = {key: is_down(key) for key in keys}
            while self.running:
                for key, name in keys.items():
                    down = is_down(key)
                    if down and not previous[key]:
                        self.ui_queue.put(("hotkey", name))
                    previous[key] = down
                time.sleep(0.03)
        except (AttributeError, OSError, RuntimeError):
            _trace("hotkey_error")
            self.ui_queue.put(("footer", "无法读取浮窗快捷键"))

    def switch_profile(self, profile_name):
        self._close_profile_popup()
        if profile_name not in list_profiles(self.cfg):
            return False
        if profile_name == self.active_profile and not self.boot_error:
            return False

        self.cfg["active_profile"] = profile_name
        with self.tracker_lock:
            self.active_profile, self.profile = resolve_profile_config(self.cfg, profile_name)
            deck_name = self.profile["deck_name"]
            self.tracker.set_deck(deck_name, self.profile.get("own_deck_cards", []), _deck_code(self.profile))
            self._invalidate_advice()
        self._save_settings()
        self._clear_advice("正在切换模型…")
        self.title_lbl.configure(text=f" {deck_name} 助手")
        self.root.title(f"{deck_name}助手")
        self.profile_btn.configure(text=f"{profile_name} ▾")
        self._rebuild_profile_menu()
        self._start_model()
        return True

    def _start_background_threads(self):
        _trace("overlay_started")
        self._start_model()
        threading.Thread(target=self._hotkey_loop, daemon=True).start()
        threading.Thread(target=self._watch_power_log, daemon=True).start()

    def _start_model(self):
        with self.tracker_lock:
            self.boot_gen += 1
            generation = self.boot_gen
            old_daemon = self.daemon
            self.daemon = None
            self.model_ready = False
            self.boot_error = None
            profile = self.profile
        threading.Thread(target=self._boot_model, args=(generation, profile, old_daemon), daemon=True).start()

    def _boot_model(self, generation, profile, old_daemon=None):
        if old_daemon is not None:
            old_daemon.stop()
        daemon = None
        error = None
        color = "#06d6a0"
        message = f"模型已就绪：{profile['deck_name']}"
        event = "model_ready"
        if not (profile.get("model") or "").strip():
            color, error, event = "#f5b041", "当前配置尚未指定模型", "model_missing"
        else:
            try:
                daemon = DecisionClient(profile, APP_DIR)
                daemon.start()
            except Exception:
                if daemon is not None:
                    daemon.stop()
                    daemon = None
                color, error, event = "#e74c3c", "引擎启动失败", "model_error"

        with self.tracker_lock:
            current = self.running and generation == self.boot_gen
            if current:
                self.daemon = daemon
                self.model_ready = daemon is not None
                self.boot_error = error
                self.last_scheduled_sig = None
                self.ui_queue.put(("model_status", (generation, color, error or message)))
        if current:
            _trace(event)
        elif daemon is not None:
            daemon.stop()

    def _invalidate_advice(self):
        self.req_seq += 1
        self.last_scheduled_sig = None

    def _watch_power_log(self):
        try:
            _, changed = ensure_log_config()
            _trace("log_config_ready")
            if changed:
                self.ui_queue.put(("footer", "log.config 已更新，将在下次启动炉石时生效"))
        except (OSError, ValueError):
            _trace("log_config_error")
            self.ui_queue.put(("footer", "无法配置炉石日志"))

        active_file = active_session = stream = None
        next_scan = next_menu_poll = 0
        selected_root = None
        try:
            while self.running:
                now = time.monotonic()
                configured_root = self.cfg.get("logs_root") or None
                if now >= next_scan or selected_root != configured_root:
                    next_scan = now + (1.0 if stream is None else 2.0)
                    try:
                        logs_root = find_logs_root(configured_root)
                        session = find_latest_session_dir(logs_root)
                        latest = session / "Power.log" if session else find_latest_power_log(logs_root)
                        changed = (active_session != session or active_file != latest
                                   or selected_root != configured_root
                                   or (stream is not None and latest.stat().st_size < stream.tell()))
                        if changed:
                            if stream is not None:
                                stream.close()
                                stream = None
                            active_session, active_file, selected_root = session, latest, configured_root
                            with self.tracker_lock:
                                self.current_log_path = None
                                self.tracker.reset()
                                self.menu_tracker = MenuLogTracker()
                                self._invalidate_advice()
                                self.ui_queue.put(("session_changed", None))
                            next_menu_poll = 0
                            _trace("session_changed")
                        if stream is None and latest is not None and latest.is_file():
                            stream = latest.open("rb")
                            self.current_log_path = latest
                            self.ui_queue.put(("footer", "正在监听 Power.log"))
                            _trace("log_opened")
                    except OSError:
                        if stream is not None:
                            stream.close()
                            stream = None
                        active_file = None
                        self.current_log_path = None
                        _trace("log_unavailable")

                if active_session is not None and now >= next_menu_poll:
                    next_menu_poll = now + 0.25
                    try:
                        self._poll_menu(active_session)
                    except OSError:
                        _trace("log_unavailable")

                if stream is None:
                    time.sleep(0.20)
                    continue
                offset = stream.tell()
                try:
                    line = stream.readline()
                    if line.endswith(b"\n"):
                        self._feed_live_line(line.decode("utf-8", errors="replace"))
                        continue
                    if line:
                        stream.seek(offset)
                    else:
                        self._request_current_advice()
                except OSError:
                    stream.close()
                    stream = None
                    active_file = None
                    self.current_log_path = None
                    _trace("log_unavailable")
                time.sleep(0.12)
        finally:
            if stream is not None:
                stream.close()

    def _poll_menu(self, session):
        labels = {"LOGIN": "登录", "HUB": "主菜单", "TOURNAMENT": "对战菜单", "GAMEPLAY": "对局"}
        with self.tracker_lock:
            previous = self.menu_tracker.scene
            self.menu_tracker.poll(session)
            scene = self.menu_tracker.scene
            if scene != previous and scene in labels:
                self.ui_queue.put(("footer", f"炉石状态：{labels[scene]}"))
                if (self.menu_tracker.prev_scene == "GAMEPLAY"
                        and scene in ("LOGIN", "HUB", "TOURNAMENT")):
                    self.tracker.in_game = False
                    self._invalidate_advice()
                    self.ui_queue.put(("game_over", None))

    def _feed_live_line(self, line):
        with self.tracker_lock:
            try:
                event = self.tracker.feed_line(line)
            except (ValueError, TypeError, KeyError, IndexError):
                _trace("log_parse_error")
                return None
            if event and event[0] in ("game_start", "game_over"):
                self._invalidate_advice()
                self.ui_queue.put((event[0], None))
                if event[0] == "game_start":
                    self.menu_tracker.mark_gameplay()
                _trace("match_started" if event[0] == "game_start" else "match_ended")
            return event

    def _request_current_advice(self):
        # Evaluate settled snapshots at EOF so historical turns do not trigger requests.
        with self.tracker_lock:
            tracker = self.tracker
            if not self.model_ready or not tracker.in_game:
                return
            choice = tracker.pending_choice
            request = None
            if tracker.mulligan_offer or (choice and choice["type"] in ("GENERAL", "TARGET")):
                request = tracker.advisor_request()
                if request is None and choice and choice["type"] in ("GENERAL", "TARGET"):
                    return
            if request is not None and request["type"] in ("choose", "mulligan"):
                signature = (request["type"], tracker.match_generation,
                             tracker.advisor_choice_id(request), request)
            elif tracker.block_depth:
                return
            elif tracker.is_our_main_turn():
                state = tracker.state_signature()
                if state is None:
                    return
                signature = ("advise", tracker.match_generation, state)
            else:
                if self.last_scheduled_sig is not None:
                    self._invalidate_advice()
                return
            if signature != self.last_scheduled_sig:
                self.last_scheduled_sig = signature
                self._submit_advice(request or tracker.build_advise_request())

    @staticmethod
    def _advise_meta(request):
        if request.get("type") != "advise":
            return None
        hero = request["ownHero"]
        return {
            "turn": request["turn"],
            "mana_avail": hero["baseMana"] + hero["tempMana"] - hero["usedMana"],
            "mana_total": hero["baseMana"],
            "hand_count": len(request["ownHand"]),
        }

    def _submit_advice(self, request):
        self.req_seq += 1
        threading.Thread(
            target=self._run_request,
            args=(request, self.req_seq, self.daemon),
            daemon=True,
        ).start()

    def _manual_advise(self):
        with self.tracker_lock:
            if not self.tracker.in_game:
                self.footer_var.set("当前未检测到进行中的对局")
            elif not self.model_ready:
                self.footer_var.set(self.boot_error or "模型尚未就绪")
            else:
                request = self.tracker.advisor_request()
                self._submit_advice(request or self.tracker.build_advise_request())

    def _run_request(self, request, seq, daemon):
        try:
            with self.request_lock:
                if seq != self.req_seq or not self.running:
                    return
                self.ui_queue.put(("request_status", (seq, "#f5b041", "正在评估当前局面…")))
                response = dict(daemon.request(request))
            response["_req_seq"] = seq
            response["_meta"] = self._advise_meta(request)
            if request.get("choiceLayout") == "assemble":
                response["_assemble_meta"] = {
                    "body": request.get("assembleBodyCardId", ""),
                    "options": {opt["entityId"]: opt for opt in request["choiceOptions"]},
                }
            if request.get("type") == "mulligan":
                response["_mulligan_meta"] = {
                    "opponentClass": request.get("opponentClass", ""),
                    "hasCoin": bool(request.get("hasCoin")),
                }
            self.ui_queue.put(("response", response))
        except Exception:
            _trace("request_error")
            self.ui_queue.put(("request_status", (seq, "#e74c3c", "局面评估失败")))

    def _pick_logs_dir(self):
        directory = filedialog.askdirectory(title="选择炉石安装目录或 Logs 目录")
        if directory:
            self.cfg["logs_root"] = directory
            self.footer_var.set("已设置日志目录")
            self._save_settings()

    def _replay_file(self):
        path = filedialog.askopenfilename(title="选择 Power.log 离线回放",
                                          filetypes=[("Power.log", "*.log"), ("All files", "*.*")])
        if not path:
            return
        with self.tracker_lock:
            if not self.model_ready:
                self.footer_var.set(self.boot_error or "模型尚未就绪")
                return
            self.req_seq += 1
            seq, daemon, profile = self.req_seq, self.daemon, self.profile

        def worker():
            tracker = self._new_tracker(profile)
            request = last_signature = None
            try:
                with Path(path).open(encoding="utf-8", errors="replace") as stream:
                    for line in stream:
                        tracker.feed_line(line)
                        if tracker.block_depth == 0 and tracker.is_our_main_turn():
                            signature = tracker.state_signature()
                            if signature is not None and signature != last_signature:
                                last_signature = signature
                                request = tracker.build_advise_request()
                if request:
                    self._run_request(request, seq, daemon)
                else:
                    self.ui_queue.put(("request_status", (seq, "#f5b041", "日志中未解析到我方回合")))
            except Exception:
                _trace("replay_error")
                self.ui_queue.put(("request_status", (seq, "#e74c3c", "无法回放日志")))

        threading.Thread(target=worker, daemon=True).start()

    def _manual_winrate(self):
        with self.tracker_lock:
            if not self.tracker.in_game:
                self.ui_queue.put(("footer", "当前未检测到进行中的对局"))
                return
            if self.daemon is None:
                self.ui_queue.put(("footer", "模型尚未就绪"))
                return
            match = self.tracker.match_generation
            generation, daemon = self.boot_gen, self.daemon

        def worker():
            try:
                with self.tracker_lock:
                    if (generation != self.boot_gen or match != self.tracker.match_generation
                            or not self.tracker.in_game):
                        return
                    req = self.tracker.build_winrate_request()
                resp = daemon.predict_winrate(req) or {}
            except Exception:
                _trace("winrate_error")
                resp = {"ok": False}
            self.ui_queue.put(("winrate", {**resp, "_winrate_context": (generation, match)}))

        threading.Thread(target=worker, daemon=True).start()

    def _update_winrate_display(self, resp):
        self.last_winrate = extract_winrate(resp) if resp is not None else None
        resp = resp or {}
        wp = resp.get("winProb")
        nwp = resp.get("neuralWinProb")
        text, color = "预估胜率：--", "#9fb3c8"
        if isinstance(wp, (int, float)):
            text = f"预估胜率：{wp * 100:.1f}%"
            if isinstance(nwp, (int, float)) and (abs(nwp - wp) >= 0.0005 or resp.get("type") != "winrate"):
                text += f" (局面直评 {nwp * 100:.1f}%)"
            color = "#06d6a0" if wp >= 0.55 else "#ffd166" if wp >= 0.45 else "#ff6b6b"
        self.winrate_var.set(text)
        self.winrate_lbl.configure(fg=color)

    @staticmethod
    def _format_candidate_score(candidate, best, legacy_unit="分"):
        delta = candidate.get("delta", 0)
        wp = candidate.get("winProb")
        winrate_delta = candidate.get("winrateDelta")
        score = "最优" if best else f"{delta:+.1f}分"
        if best and isinstance(wp, (int, float)):
            return f"{score} · 胜率{wp * 100:.1f}%"
        if isinstance(winrate_delta, (int, float)):
            return f"{score} / 胜率{winrate_delta * 100:+.1f}%"
        if isinstance(wp, (int, float)):
            return f"{score} / 胜率{wp * 100:.1f}%"
        return "最优" if best else f"{delta:+.1f}{legacy_unit}"

    def _set_posterior_display(self, post):
        ptxt = " · ".join(f"{x['deck']} {int(round(x['prob']*100))}%" for x in (post or []))
        self.post_var.set("对手推断：" + (ptxt or "样本不足"))

    def _render_response(self, resp):
        if not resp.get("ok"):
            self.dot.configure(fg="#e74c3c")
            self.footer_var.set("评估失败")
            return

        self.dot.configure(fg="#06d6a0")
        if resp.get("type") == "mulligan":
            self.banner_lbl.pack_forget()
            mm = resp.get("_mulligan_meta") or {}
            opp_cls = CLASS_NAMES_ZH.get(str(mm.get("opponentClass", "")).upper(), mm.get("opponentClass", ""))
            order_txt = "后手" if mm.get("hasCoin") else "先手"
            if opp_cls:
                self.post_var.set(f"换牌阶段建议 · 对手：{opp_cls} · {order_txt}")
            else:
                self.post_var.set("换牌阶段建议")
            spans = [("heading", "建议保留：\n")]
            for c in resp.get("keep", []):
                cid = c.get("CardId") or c.get("cardId") or ""
                cost = c.get("Cost", c.get("cost", 0))
                spans.append(("step", f"  ✓ {self._cname(cid)} ({cost}费)\n"))
            if not resp.get("keep"):
                spans.append(("alt", "  （无）\n"))
            spans.append(("heading", "\n建议换掉：\n"))
            for c in resp.get("replace", []):
                cid = c.get("CardId") or c.get("cardId") or ""
                cost = c.get("Cost", c.get("cost", 0))
                spans.append(("alt", f"  ✕ {self._cname(cid)} ({cost}费)\n"))
            self._apply_spans(spans)
            self.footer_var.set("换牌建议已生成")
            return

        if resp.get("type") == "choose":
            self._update_winrate_display(resp)
            self.banner_lbl.pack_forget()
            assemble = resp.get("_assemble_meta")
            if assemble:
                body = self._cname(assemble["body"])
                self.post_var.set(f"组装建议{f'（本体：{body}）' if body else ''}")
            else:
                src_name = self._cname(resp.get("source", ""))
                self.post_var.set(f"发现 / 抉择建议{f'（来源：{src_name}）' if src_name else ''}")
            spans = [("heading", "推荐选择：\n")]
            for i, opt in enumerate(resp.get("options", []), start=1):
                nm = self._cname(opt["cardId"])
                if assemble:
                    metadata = assemble["options"].get(opt.get("entityId"), {})
                    side, slot = metadata.get("assembleSide"), metadata.get("assembleSlot")
                    if slot in ("first", "second"):
                        column = {"left": "左", "right": "右"}.get(side, "")
                        half = "上半" if slot == "first" else "下半"
                        nm = f"[{column}{half}] {nm}"
                cost = opt.get("cost", 0)
                tag = "step" if i == 1 else "alt"
                prefix = "  ★ 推荐选：" if i == 1 else f"  {i}. "
                score = self._format_candidate_score(opt, i == 1, legacy_unit="")
                suffix = f"  ({score})"
                if opt.get("lethal"):
                    has_winrate = any(isinstance(opt.get(key), (int, float)) for key in ("winProb", "winrateDelta"))
                    suffix = "  ⚡可斩杀！" + (suffix if has_winrate else "")
                spans.append((tag, f"{prefix}{nm} ({cost}费){suffix}\n"))
            self._apply_spans(spans)
            ms = resp.get("elapsedMs", 0)
            choice_name = "组装" if assemble else "发现"
            self.footer_var.set(f"{choice_name}推荐完成 · {ms/1000:.2f} 秒")
            return

        # Advise response
        self._update_winrate_display(resp)
        self._set_posterior_display(resp.get("posterior"))

        if resp.get("lethal"):
            self.banner_var.set("⚡ 发现本回合斩杀！")
            self.banner_lbl.pack(fill=tk.X, pady=(0, 6), before=self.text)
        else:
            self.banner_lbl.pack_forget()

        spans = []
        meta = resp.get("_meta")
        if meta:
            t_num = meta["turn"]
            if t_num != self.last_eval_turn:
                self.last_eval_turn = t_num
                self.turn_eval_count = 1
            else:
                self.turn_eval_count += 1
            ts = time.strftime("%H:%M:%S")
            spans.append((
                "meta",
                f"T{t_num} · 剩余 {meta['mana_avail']}/{meta['mana_total']} 费 · 手牌 {meta['hand_count']} 张 · 本回合第 {self.turn_eval_count} 次实时重算 ({ts})\n\n"
            ))

        if resp.get("rerankerChanged"):
            spans.append(("badge", "★ 已启用卡牌模型重排（修正了原版搜索首选）\n"))

        line = resp.get("line", [])
        if line:
            spans.append(("heading", "▶ 当前推荐下一步：\n"))
            spans.append(("next_step", f"  {self._fmt_step(line[0])}\n"))
            if len(line) > 1:
                spans.append(("heading", "\n本回合后续建议：\n"))
                for i, step in enumerate(line[1:], start=2):
                    spans.append(("alt", f"  {i}. {self._fmt_step(step)}\n"))

        cands = (resp.get("candidates") or [])[:3]
        if cands:
            spans.append(("heading", "\n本步候选（Top 3）：\n"))
            for index, c in enumerate(cands):
                dstr = self._format_candidate_score(c, index == 0)
                spans.append(("alt", f"  · {self._fmt_step(c['step'])}  ({dstr})\n"))

        warns = resp.get("warnings", [])
        if warns:
            spans.append(("warn", "\n⚠ " + "\n⚠ ".join(warns) + "\n"))

        self._apply_spans(spans)
        ms = resp.get("elapsedMs", 0)
        nodes = resp.get("nodes", 0)
        self.footer_var.set(f"评估完成 · {nodes} 节点 · {ms/1000:.2f} 秒 · {self._active_cfg().get('deck_name', '')}")

    def _apply_spans(self, spans):
        self.text.configure(state=tk.NORMAL)
        self.text.delete("1.0", tk.END)
        for tag, s in spans:
            self.text.insert(tk.END, s, tag)
        self.text.configure(state=tk.DISABLED)

    def _clear_advice(self, message):
        self.post_var.set(message)
        self._update_winrate_display(None)
        banner = getattr(self, "banner_lbl", None)
        if banner is not None:
            banner.pack_forget()
            self._apply_spans([])
        self.turn_eval_count = 0
        self.last_eval_turn = -1

    def _poll_ui_queue(self):
        for _ in range(100):
            try:
                kind, value = self.ui_queue.get_nowait()
            except queue.Empty:
                break
            if kind == "hotkey":
                if value == "F8":
                    self.toggle_visible()
                elif value == "F9":
                    self.toggle_click_through()
            elif kind == "footer":
                self.footer_var.set(value)
            elif kind == "model_status":
                generation, color, message = value
                if generation == self.boot_gen:
                    self.dot.configure(fg=color)
                    self.footer_var.set(message)
            elif kind == "request_status":
                seq, color, message = value
                if seq == self.req_seq:
                    self.dot.configure(fg=color)
                    self.footer_var.set(message)
            elif kind == "session_changed":
                self._clear_advice("等待炉石对局")
            elif kind == "game_start":
                self._clear_advice("对局开始，等待局面…")
            elif kind == "game_over":
                self._clear_advice("本局结束，等待下一局…")
            elif kind == "winrate":
                if (value["_winrate_context"] != (self.boot_gen, self.tracker.match_generation)
                        or not self.tracker.in_game):
                    continue
                if value.get("ok") is False:
                    self.footer_var.set("胜率评估失败")
                    continue
                self._update_winrate_display(value)
                if "posterior" in value:
                    self._set_posterior_display(value["posterior"])
                elapsed = (value.get("elapsedMs") or 0) / 1000
                source = (self.last_winrate or {}).get("source") or "winrate"
                self.footer_var.set(f"胜率评估完成 · {elapsed:.2f} 秒 · {source}")
            elif kind == "response" and value["_req_seq"] == self.req_seq:
                self._render_response(value)
        if self.running:
            self.root.after(80, self._poll_ui_queue)

    def _quit(self):
        with self.tracker_lock:
            self.running = False
            daemon = self.daemon
        self._save_settings()
        _trace("overlay_closed")
        try:
            if daemon is not None:
                daemon.stop()
        finally:
            self.root.destroy()

    def run(self):
        self.root.mainloop()


def main():
    enable_dpi_awareness()
    AdvisorOverlayApp().run()


if __name__ == "__main__":
    main()
