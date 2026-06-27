import tkinter as tk
import vlc
import time
from threading import Thread

#MEDIA = "/home/dmitriy/PycharmProjects/video_mvp/data/output/video_uk_llm.mp4"
MEDIA = "/home/dmitriy/PycharmProjects/video_mvp/data/output/video_uk_llm.mp4"

# Инициализация VLC
player = vlc.MediaPlayer(MEDIA)

def play_pause():
    if player.is_playing():
        player.pause()
    else:
        player.play()

def stop():
    player.stop()
    scale.set(0)
    lbl_time.config(text="00:00 / 00:00")

def forward():
    pos = player.get_time()
    player.set_time(pos + 10_000)  # +10 секунд

def backward():
    pos = player.get_time()
    player.set_time(max(0, pos - 10_000))  # -10 секунд

def set_pos(val):
    """Перемотка через ползунок"""
    length = player.get_length()
    new_time = int(int(val) / 100 * length)
    player.set_time(new_time)

def set_volume(val):
    player.audio_set_volume(int(val))

def update_ui():
    """Фоновое обновление ползунка и времени"""
    while True:
        if player.is_playing():
            length = player.get_length()
            current = player.get_time()

            if length > 0:
                pos = int(current / length * 100)
                scale.set(pos)

                cur_time = time.strftime("%M:%S", time.gmtime(current // 1000))
                total_time = time.strftime("%M:%S", time.gmtime(length // 1000))
                lbl_time.config(text=f"{cur_time} / {total_time}")
        time.sleep(1)

# === GUI ===
root = tk.Tk()
root.title("Mini VLC Player")

# кнопки управления
btn_play = tk.Button(root, text="Play / Pause", command=play_pause, width=15)
btn_play.pack(pady=5)

btn_stop = tk.Button(root, text="Stop", command=stop, width=15)
btn_stop.pack(pady=5)

btn_forward = tk.Button(root, text=">> 10 sec", command=forward, width=15)
btn_forward.pack(pady=5)

btn_backward = tk.Button(root, text="<< 10 sec", command=backward, width=15)
btn_backward.pack(pady=5)

# ползунок прогресса
scale = tk.Scale(root, from_=0, to=100, orient="horizontal", length=400, command=set_pos)
scale.pack(pady=5)

# время
lbl_time = tk.Label(root, text="00:00 / 00:00")
lbl_time.pack()

# громкость
volume = tk.Scale(root, from_=0, to=100, orient="horizontal", label="Volume", command=set_volume)
volume.set(70)
volume.pack()

# запуск фонового потока для обновления UI
thread = Thread(target=update_ui, daemon=True)
thread.start()

root.mainloop()
