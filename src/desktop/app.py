import json
import queue
import threading
import tkinter as tk
from tkinter import ttk
from src.desktop.client import ApiClient, ApiError


class Window(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Солнечная карта • События NOAA")
        self.geometry("850x534")
        self.minsize(790, 500)
        self.configure(bg="white")
        self.client = ApiClient()
        self.results = queue.Queue()
        self.inputs = {}
        self.buttons = []
        tk.Label(self, text="Солнечный ресурс в месте события", font=("Segoe UI", 17, "bold"),
                 bg="white", fg="#174568").pack(anchor="w", padx=22, pady=(16, 3))
        tk.Label(self, text="Класс 1 означает GHI выше 4,395119. Класс 0 — на этом уровне или ниже.",
                 font=("Segoe UI", 10), bg="white").pack(anchor="w", padx=23)
        body = tk.Frame(self, bg="white")
        body.pack(fill="both", expand=True, padx=24, pady=14)
        body.columnconfigure(2, weight=1)
        fields = [("Широта, °", "latitude", "29.4"), ("Долгота, °", "longitude", "-95.43"),
                  ("Ветер на 100 м", "wind_speed_100m", "6.239376"),
                  ("Дата события", "date", "2021-01-06"), ("Тип события", "event_type", "hail"),
                  ("Описание", "text", "Severe hail (1 in.) was observed by a member of the public as a squall line moved through Brazoria County."),
                  ("Группа для сводки", "group", "hail")]
        for row, (title, key, value) in enumerate(fields):
            tk.Label(body, text=title, bg="white", font=("Segoe UI", 10)).grid(
                row=row, column=0, sticky="w", pady=7, padx=(0, 10))
            entry = ttk.Entry(body, width=26, font=("Segoe UI", 10))
            entry.insert(0, value)
            entry.grid(row=row, column=1, sticky="ew")
            self.inputs[key] = entry
        self.answer = tk.Text(body, width=39, height=14, font=("Consolas", 10), wrap="word",
                              bg="#edf4f8", fg="#12354e", bd=0, padx=12, pady=12)
        self.answer.grid(row=0, column=2, rowspan=7, sticky="nsew", padx=(22, 0))
        self.answer.insert("1.0", "Здесь появится ответ сервера.")
        self.answer.config(state="disabled")
        bar = tk.Frame(self, bg="white")
        bar.pack(fill="x", padx=22, pady=8)
        for i, label in enumerate(["Состояние", "Статистика группы", "Топ признаков", "Предсказание"]):
            button = ttk.Button(bar, text=label, command=lambda idx=i: self.send(idx))
            button.pack(side="left", expand=True, fill="x", ipady=6, padx=3)
            self.buttons.append(button)
        self.status = tk.Label(self, text="Готово", font=("Segoe UI", 10),
                               anchor="w", fg="#124970", bg="#edf4f8", padx=24, pady=10)
        self.status.pack(fill="x", pady=(8, 0))
        self.after(100, self.poll)

    def send(self, index):
        values = {key: entry.get() for key, entry in self.inputs.items()}
        group = values.pop("group")
        calls = [self.client.health, lambda: self.client.group_stats(group),
                 self.client.top_features, lambda: self.client.predict(values)]
        self.buttons[index].config(state="disabled")
        self.status.config(text="Запрос отправлен")
        threading.Thread(target=self.worker, args=(index, calls[index]), daemon=True).start()

    def worker(self, index, call):
        try:
            result = json.dumps(call(), ensure_ascii=False, indent=2)
            self.results.put((index, "Ответ получен", result))
        except ApiError as exc:
            self.results.put((index, "Ошибка запроса", str(exc)))

    def poll(self):
        while not self.results.empty():
            index, message, result = self.results.get()
            self.buttons[index].config(state="normal")
            self.status.config(text=message)
            self.answer.config(state="normal")
            self.answer.delete("1.0", "end")
            self.answer.insert("1.0", result)
            self.answer.config(state="disabled")
        self.after(100, self.poll)


if __name__ == "__main__":
    Window().mainloop()
